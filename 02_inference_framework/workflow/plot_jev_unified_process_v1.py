#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, '/usr/local/conda/lib/python3.10/site-packages')
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/jev-unified-workflow-results-v1/process'
LABELS = {'cxr_atelectasis':'Atelectasis','cxr_cardiomegaly':'Cardiomegaly',
          'cxr_consolidation':'Consolidation','cxr_edema':'Edema','cxr_lung_opacity':'Lung opacity',
          'cxr_pleural_effusion':'Pleural effusion','cxr_pneumothorax':'Pneumothorax',
          'cxr_support_devices':'Support devices','ed_critical':'ED critical outcome',
          'ed_return_72h':'72h ED return','inp_death':'In-hospital death',
          'inp_icu_after_24h':'ICU after 24h','ed_disposition':'ED disposition','ed_acuity':'ESI acuity'}


def main():
    data=json.loads((OUT/'process_summary.json').read_text())['groups']
    tasks=list(LABELS); y=np.arange(len(tasks))
    review=[data[t]['review_executed']['mean']*100 for t in tasks]
    sufficient=[data[t]['evidence_sufficient']['at_least_half']/data[t]['evidence_sufficient']['n']*100 for t in tasks]
    fig,ax=plt.subplots(figsize=(10,8),constrained_layout=True)
    ax.barh(y-.18,review,height=.35,label='Review executed',color='#377eb8')
    ax.barh(y+.18,sufficient,height=.35,label='Evidence sufficient >= 0.5',color='#ff7f00')
    ax.set_yticks(y,[LABELS[t] for t in tasks]);ax.invert_yaxis();ax.set_xlim(0,110)
    for i,(a,b) in enumerate(zip(review,sufficient)):
        ax.text(a+.6,i-.18,f'{a:.1f}%',va='center',fontsize=8)
        ax.text(b+.6,i+.18,f'{b:.1f}%',va='center',fontsize=8)
    ax.set_xlabel('Fraction of workflow task records (%)')
    ax.set_title('Review is nearly universal; sufficiency depends strongly on task\nModel control outputs, not independently verified evidence correctness',fontsize=12)
    ax.legend(loc='lower right');ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    fig.savefig(OUT/'review_sufficiency.png',dpi=180)
    fig.savefig(OUT/'review_sufficiency.pdf')
    plt.close(fig)


if __name__=='__main__':
    main()
