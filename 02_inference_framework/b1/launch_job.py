"""Stage one VLM checkpoint and start four independent inference workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from run import MODELS, ROOT, WORK, existing



SHARDS = 4


def stage_checkpoint(model):
    source = MODELS[model]
    target = Path("/tmp/meddm-rebuttal-20261120") / model
    target.mkdir(parents=True, exist_ok=True)
    metadata = source / ".cache/huggingface/download"
    revision = set()

    def copy_and_verify(path):
        commit, digest, _ = (metadata / (path.name + ".metadata")).read_text().splitlines()
        destination = target / path.name
        current = destination.exists()
        size = path.stat().st_size
        is_lfs = len(digest) == 64
        hash_value = hashlib.sha256() if is_lfs else hashlib.sha1()
        if not is_lfs:
            hash_value.update(f"blob {size}\0".encode())
        temporary = destination.with_suffix(destination.suffix + ".copying")
        with ExitStack() as stack:
            reader = stack.enter_context((destination if current else path).open("rb"))
            writer = None if current else stack.enter_context(temporary.open("wb"))
            while block := reader.read(16 * 1024 * 1024):
                hash_value.update(block)
                if writer is not None:
                    writer.write(block)
        assert hash_value.hexdigest() == digest, path
        if not current:
            temporary.replace(destination)
        print("Verified", path.name, flush=True)
        return commit

    with (target / ".stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths = [path for path in sorted(source.iterdir()) if path.is_file()]
        with ThreadPoolExecutor(max_workers=4) as pool:
            revision.update(pool.map(copy_and_verify, paths))
        assert len(revision) == 1, revision
        print("Checkpoint revision", revision.pop(), flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    args = parser.parse_args()
    state_dir = WORK / "platform" / args.model
    state_path = state_dir / "runtime.json"
    with (state_dir / ".job.lock").open("a") as lock, ExitStack() as stack:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads((WORK / "code_manifest.json").read_text())
        for relative, digest in manifest.items():
            assert existing.sha(ROOT / relative) == digest, relative
        inventory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], text=True
        ).strip().splitlines()
        devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        devices = devices.split(",") if devices else [line.split(",")[0].strip() for line in inventory]
        assert len(devices) == SHARDS and len(set(devices)) == SHARDS, (devices, inventory)
        assert all("H20" in line for line in inventory), inventory
        state = {"model": args.model, "host": os.uname().nodename, "gpu_inventory": inventory, "devices": devices}
        existing.save(state_path, dict(state, state="staging"))
        checkpoint = stage_checkpoint(args.model)
        existing.save(state_path, dict(state, state="running"))
        workers = []
        try:
            for shard, device in enumerate(devices):
                log = stack.enter_context((state_dir / f"worker-{shard:02d}.log").open("a", buffering=1))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, TOKENIZERS_PARALLELISM="false",
                           OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1")
                command = [
                    sys.executable, "-u", str(WORK / "run.py"), "--model", args.model,
                    "--checkpoint", str(checkpoint), "--shard", str(shard), "--shards", str(SHARDS),
                ]
                workers.append(subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT))
            while any(worker.poll() is None for worker in workers):
                assert all(worker.returncode in (None, 0) for worker in workers), [w.returncode for w in workers]
                time.sleep(5)
            children = [worker.wait() for worker in workers]
            assert children == [0] * SHARDS, children
            existing.save(state_path, dict(state, state="complete", worker_exit_codes=children))
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()
            for worker in workers:
                if worker.poll() is None:
                    worker.wait()


if __name__ == "__main__":
    main()
