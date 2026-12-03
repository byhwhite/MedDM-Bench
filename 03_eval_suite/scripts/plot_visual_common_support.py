#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, '/usr/local/conda/lib/python3.10/site-packages')
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'runs/visual-counterfactual-five-model-common-20261021-v1/common_metrics.json'
OUT = ROOT / 'reports/visual_evidence_common_support'
MODELS = ['JEV-1.14', 'GPT', 'Gemini', 'DeepSeek', 'GLM']
TASKS = ['cxr_atelectasis', 'cxr_cardiomegaly', 'cxr_consolidation', 'cxr_edema',
         'cxr_lung_opacity', 'cxr_pleural_effusion', 'cxr_pneumothorax', 'cxr_support_devices']
LABELS = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Lung opacity',
          'Pleural effusion', 'Pneumothorax', 'Support devices']
TITLES = ['E0: adding the original image', 'E1: replacing the image with gray',
          'E2: replacing with an opposite-label image', 'E3: adding an opposite-label report']


def main():
    rows = json.loads(DATA.read_text())
    keyed = {(r['model'], r['task'], r['experiment']): r for r in rows}
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), constrained_layout=True)
    for ax, condition, title in zip(axes.flat, ['E0', 'E1', 'E2', 'E3'], TITLES):
        a = np.array([[keyed[m, t, condition]['delta_auroc'] for t in TASKS] for m in MODELS])
        image = ax.imshow(a, vmin=-1, vmax=1, cmap='RdBu', aspect='auto')
        ax.set_xticks(range(8), LABELS, rotation=35, ha='right', fontsize=9)
        ax.set_yticks(range(5), MODELS)
        ax.set_title(title, fontsize=12)
        for i, m in enumerate(MODELS):
            for j, t in enumerate(TASKS):
                ci = keyed[m, t, condition]['intervals']['delta_auroc']
                marker = '' if ci['lower'] > 0 or ci['upper'] < 0 else '*'
                ax.text(j, i, f'{a[i,j]:+.2f}{marker}', ha='center', va='center',
                        color='white' if abs(a[i,j]) > .55 else 'black', fontsize=9)
    fig.colorbar(image, ax=axes, label='Change in AUROC against recipient labels', shrink=.8)
    fig.suptitle('Five models on identical support: 1,863 chest-finding items\n'
                 'E0 relative to text; E1–E3 relative to original text+image. *: pointwise 95% CI includes zero.\n'
                 'E2 uses opposite-label donors: a decrease can reflect following the replacement image. Fixed-donor uncertainty.', fontsize=12)
    fig.savefig(OUT.with_suffix('.png'), dpi=180)
    fig.savefig(OUT.with_suffix('.pdf'))
    plt.close(fig)
    print(OUT.with_suffix('.pdf'))


if __name__ == '__main__':
    main()
