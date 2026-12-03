import os
#!/usr/bin/env python3
"""用NIH训练的torchxrayvision DenseNet121（未用MIMIC训练）为1,699张原图提取1024维特征，供参考图检索。不调用模型API。"""
import json
from pathlib import Path

import numpy as np
import torch
import torchxrayvision as xrv
from PIL import Image
from skimage import transform

ROOT = Path(os.environ.get('MEDDM_WORK_DIR', './work'))
W = Path(os.environ.get('MEDDM_TXRV_WEIGHTS', './weights/torchxrayvision'))
TOOLS = ROOT / 'runs/agent-tools-20261019-v1'


def main():
    rows = [json.loads(l) for l in open(TOOLS / 'image_tools.restricted.jsonl')]
    model = xrv.models.DenseNet(weights='densenet121-res224-nih', cache_dir=str(W)).to('cuda').eval()
    keys, feats = [], []
    for r in rows:
        g = np.asarray(Image.open(ROOT / 'mimic-cxr-images' / r['image_rel']).convert('L'), dtype=np.float32)
        x = xrv.datasets.normalize(transform.resize(g, (224, 224), preserve_range=True, anti_aliasing=True), 255)
        with torch.no_grad():
            f = model.features2(torch.tensor(x[None, None], dtype=torch.float, device='cuda'))[0].cpu().numpy()
        keys.append(r['image_key'])
        feats.append(f / np.linalg.norm(f))
    np.savez(TOOLS / 'embeddings_nih_densenet.npz', keys=np.array(keys), feats=np.array(feats, dtype=np.float32))
    print(len(keys), np.array(feats).shape)


if __name__ == '__main__':
    main()
