"""Shared image-only seven-finding operating points, fixed patient folds."""
from traditional_baselines_common import *
from score_traditional_baselines import weights,stats,interval
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
import warnings

def main():
    rows=load();pred=json.loads((WORK/'cxr/predictions.restricted.json').read_text());new={r['item_id']:r['p'] for r in pred}
    readers={k:json.loads((ROOT/f'runs/reader-alignment-20261010/{k}/readings.json').read_text()) for k in ['gpt','gemini','deepseek','glm']}
    result=[];audits=[];oof=[];contrasts=[]
    for task,label in CXR.items():
        rr=[r for r in rows if r['task']==task];y=np.array([r['y'] for r in rr]);fold=np.array([r['fold'] for r in rr]);w=weights([r['cluster_id'] for r in rr],'image-only-operating:'+task)
        values={'DenseNet121-CheXpert':np.array([new[r['item_id']] for r in rr])}
        label='Pleural Effusion' if label=='Effusion' else label
        for k,n in [('gpt','GPT-reader'),('gemini','Gemini-reader'),('deepseek','DeepSeek-reader'),('glm','GLM-reader')]:values[n]=np.array([readers[k][r['case_id']]['finding_probabilities'][label] for r in rr])
        cache={}
        for model,p in values.items():
            q=np.full(len(y),np.nan);d=np.zeros(len(y),bool)
            # Sole numerical endpoint clipping: finite logits required by Platt fit.
            pc=np.clip(p,1e-6,1-1e-6);x=(np.log(pc)-np.log1p(-pc))[:,None]
            for k in range(5):
                tr=fold!=k;te=fold==k;neg=np.sort(p[tr&(y==0)]);assert len(neg)>0
                threshold=float(np.nextafter(neg[int(np.ceil(.9*len(neg)))-1],np.inf));d[te]=p[te]>=threshold
                with warnings.catch_warnings():
                    warnings.simplefilter('error',ConvergenceWarning)
                    lr=LogisticRegression(C=1,max_iter=2000,tol=1e-10).fit(x[tr],y[tr])
                q[te]=lr.predict_proba(x[te])[:,1]
                audits.append(dict(task=task,model=model,fold=k,train_n=int(tr.sum()),test_n=int(te.sum()),threshold=threshold,train_specificity=float((p[tr&(y==0)]<threshold).mean()),platt_slope=float(lr.coef_[0,0]),platt_intercept=float(lr.intercept_[0])))
            for method,pp,dd in [('raw',p,p>=.5),('platt',q,q>=.5),('oof90',p,d)]:
                ss=stats(y,pp,w,decision=dd);cache[model,method]=ss
                for metric in ['sensitivity','specificity','brier','auroc']:
                    if method=='oof90' and metric in ['brier','auroc']:continue
                    result.append(dict(task=task,model=model,method=method,n=len(y),patients=len(set(r['cluster_id'] for r in rr)),positive=int(y.sum()),metric=metric,**interval(ss[metric])))
            oof += [dict(item_id=r['item_id'],task=task,model=model,fold=r['fold'],raw=float(p[j]),platt=float(q[j]),oof90_positive=bool(d[j]),y=int(y[j])) for j,r in enumerate(rr)]
        for right in values:
            if right=='DenseNet121-CheXpert':continue
            for method in ['raw','platt','oof90']:
                for metric in ['sensitivity','specificity']:
                    contrasts.append(dict(task=task,left='DenseNet121-CheXpert',right=right,method=method,metric=metric,n=len(y),**interval(cache['DenseNet121-CheXpert',method][metric]-cache[right,method][metric])))
    savecsv(WORK/'scores/cxr_operating.csv',result);savecsv(WORK/'scores/cxr_operating_paired.csv',contrasts);savecsv(WORK/'scores/cxr_operating_fold_audit.csv',audits)
    dump(WORK/'scores/cxr_operating_predictions.restricted.json',oof)
    print('operating points',len(result),flush=True)

if __name__=='__main__':main()
