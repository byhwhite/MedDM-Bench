"""Fixed CheXpert-only model. Raw sigmoid, explicitly no XRV op_norm remapping."""
from traditional_baselines_common import *
import argparse,time
import torch
import torchxrayvision as xrv
from PIL import Image

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--threads',type=int,default=8);a=ap.parse_args()
    torch.set_num_threads(a.threads)
    out=WORK/'cxr';out.mkdir(exist_ok=True)
    rows=[r for r in load() if r['task'] in CXR];images=sorted({r['image'] for r in rows})
    if a.smoke:images=images[:8]
    assert WEIGHT.is_file()
    model=xrv.models.DenseNet(weights='densenet121-res224-chex',cache_dir=str(WEIGHT.parent)).eval()
    # XRV defaults to operating-point normalization, which is not probability calibration.
    # Use sigmoid logits directly for proper scoring and preserve original ranking.
    model.op_threshs=None;model.apply_sigmoid=True
    index={t:model.pathologies.index(label) for t,label in CXR.items()}
    crop=xrv.datasets.XRayCenterCrop();resize=xrv.datasets.XRayResizer(224)
    preds={};image_hashes={};start=time.time()
    with torch.inference_mode():
        for j in range(0,len(images),8):
            paths=images[j:j+8];xs=[]
            for p in paths:
                path=ROOT/p;g=np.asarray(Image.open(path).convert('L'),dtype=np.float32)
                xs.append(resize(crop(xrv.datasets.normalize(g,255)[None])))
                image_hashes[p]=sha(path)
            p=model(torch.from_numpy(np.stack(xs))).numpy()
            assert np.isfinite(p[:,list(index.values())]).all()
            for path,values in zip(paths,p):preds[path]={t:float(values[k]) for t,k in index.items()}
            if j%128==0:print(j+len(paths),len(images),round(time.time()-start,1),flush=True)
    metadata=dict(weight_sha256=sha(WEIGHT),weights='densenet121-res224-chex',torch=torch.__version__,xrv=xrv.__version__,threads=a.threads,seconds=time.time()-start,images=len(images),label_map=index,preprocessing='8-bit grayscale; XRV normalize [-1024,1024]; center square crop; XRV skimage resize224',output='sigmoid logits; op_threshs=None; no op_norm',image_manifest_sha256=anon(image_hashes))
    if a.smoke:
        dump(out/'smoke.json',metadata);print(metadata,flush=True);return
    results=[dict(item_id=r['item_id'],task=r['task'],model='DenseNet121-CheXpert',y=r['y'],p=preds[r['image']][r['task']]) for r in rows]
    dump(out/'predictions.restricted.json',results);dump(out/'image_hashes.restricted.json',image_hashes);dump(out/'completed.json',metadata)

if __name__=='__main__':main()
