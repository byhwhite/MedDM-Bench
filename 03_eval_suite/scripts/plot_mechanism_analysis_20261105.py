from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/mechanism_analysis_20261105'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
rows=list(csv.DictReader((OUT/'evidence_confidence_response.csv').open()))
models=['JEV-1.14','GPT','Gemini','DeepSeek','GLM'];colors=['#137f83','#4e82b5','#cf9954','#9b80b0','#7b9867']
fig,axes=plt.subplots(1,3,figsize=(14.5,5.1),gridspec_kw={'wspace':.34})
for ax,exp,title in zip(axes[:2],['E1','E3'],['A  Image replaced with gray','B  Opposite-label report added']):
 vals=[100*float(next(r for r in rows if r['experiment']==exp and r['model']==m)['delta_chosen_confidence']) for m in models]
 bars=ax.barh(models,vals,color=colors,height=.65);ax.invert_yaxis();ax.axvline(0,color='#777',lw=.8)
 for b,v in zip(bars,vals):ax.text(v+(.5 if v>=0 else -.5),b.get_y()+b.get_height()/2,f'{v:+.1f}',va='center',ha='left' if v>=0 else 'right',fontsize=10)
 ax.set_title(title,loc='left',fontweight='bold',fontsize=11);ax.set_xlabel('Change in max(p, 1-p) (percentage points)');ax.set_xlim((-31,16) if exp=='E1' else (-1,10));ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
r=list(csv.DictReader((OUT/'medqa_answer_space_contraction.csv').open()))
vals=[100*float(next(x for x in r if x['model']==m)['switch_fraction']) for m in models]
ax=axes[2];bars=ax.barh(models,vals,color=colors,height=.65);ax.invert_yaxis()
for b,v in zip(bars,vals):ax.text(v+.08,b.get_y()+b.get_height()/2,f'{v:.2f}%',va='center')
ax.set_xlim(0,4.2);ax.set_xlabel('Choice-switch rate (%)');ax.set_title('C  Five to four MedQA options',loc='left',fontweight='bold',fontsize=11);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('Different output behaviors hidden behind task-level scores',fontsize=15,fontweight='bold',y=1.01)
fig.subplots_adjust(bottom=.23)
fig.text(.02,.01,'A–B: record-weighted mean over 1,863 paired finding records; descriptive points, no pooled CI.\nC: original choice survives removal and both choices have a unique maximum; denominator is model-specific (JEV 1,216; GPT 1,250).',fontsize=9,color='#505050')
fig.savefig(OUT/'mechanism_signals.png',dpi=180,bbox_inches='tight');fig.savefig(OUT/'mechanism_signals.pdf',bbox_inches='tight');plt.close(fig)
