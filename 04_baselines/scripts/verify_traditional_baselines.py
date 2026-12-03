"""Independent cohort, saved-model replay, reference-table and metric checks."""
from traditional_baselines_common import *
from score_traditional_baselines import cart,weights,stats,references
from run_traditional_tabular import Features
import ast,io,contextlib,joblib,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss

def main():
    rows=load();reg={r['item_id']:r for r in rows};checks={};maxerr=0.;replayed=0
    # Pickle stored Features under __main__ when the training CLI ran.
    import __main__
    __main__.Features=Features
    clusters={}
    for r in rows:
        assert r['cluster_id'] not in clusters or clusters[r['cluster_id']]==r['fold']
        clusters[r['cluster_id']]=r['fold']
    old=json.loads((ROOT/'runs/error-calibration-analysis-20261017-v1/oof_predictions.restricted.json').read_text())
    ch={anon(c):k for c,k in clusters.items()}
    for t in old:
        for c,k in zip(t['cluster_sha256'],t['folds']):assert ch[c]==k
    checks['patient_isolation_and_historical_folds']=True
    for task in RISK:
        rr=[r for r in rows if r['task']==task];out=WORK/'tabular'/task
        pp=json.loads((out/'predictions.restricted.json').read_text());lookup={(r['model'],r['item_id']):r for r in pp}
        assert len(pp)==len(lookup)==2*len(rr)
        for k in range(5):
            tr=[r for r in rr if r['fold']!=k];te=[r for r in rr if r['fold']==k]
            assert not ({r['cluster_id'] for r in tr}&{r['cluster_id'] for r in te})
            ft=joblib.load(out/f'features_fold{k}.joblib');fresh=Features().fit([r['state'] for r in tr])
            assert ft.numeric==fresh.numeric and ft.categories.vocabulary_==fresh.categories.vocabulary_ and ft.text.vocabulary_==fresh.text.vocabulary_
            assert np.array_equal(ft.imputer.statistics_,fresh.imputer.statistics_)
            assert np.array_equal(ft.text.idf_,fresh.text.idf_)
            x=ft.transform([r['state'] for r in te])
            for model in ['LR','CatBoost']:
                m=joblib.load(out/f'{model}_fold{k}.joblib');p=m.predict_proba(x)[:,1];expected=np.array([lookup[model,r['item_id']]['p'] for r in te]);err=float(np.max(abs(p-expected)));assert err<1e-12
                maxerr=max(maxerr,err);replayed+=len(p)
    checks['saved_model_predictions_replayed']=replayed;checks['saved_model_max_abs_error']=maxerr;checks['all_fold_preprocessors_refit_from_training_only']=True
    # Holdout-only categorical/text identifiers must not enter fitted vocabularies.
    ss=[{'demographics':{'age_years':20+j},'chief_complaint':'common complaint','arrival_transport':'walk'} for j in range(4)]
    ft=Features().fit(ss);ft.transform([dict(ss[0],chief_complaint='zzheldoutonly',arrival_transport='zzheldoutonly')])
    assert all('zzheldoutonly' not in k for k in ft.text.vocabulary_) and all('zzheldoutonly' not in k for k in ft.categories.vocabulary_)
    checks['heldout_vocabulary_fixture']=True
    # Independent upstream implementation comparison on every complete case and all boundaries.
    source=ROOT.parents[1]/'all_open_projects/mimic4ed-baseline-reference/helpers.py'
    node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='add_score_CART')
    ns={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns)
    complete=[]
    for r in rows:
        if r['task']!='ed_critical':continue
        s=r['state'];v=s['triage_vital_signs'];age=s['demographics']['age_years'];age=89 if age=='89 or older' else age
        vals=[age]+[v.get(k) for k in ['breathing_rate_per_min','heart_rate_bpm','diastolic_bp_mmhg']]
        if all(x is not None for x in vals):complete.append(vals)
    edges=[[age,rr,hr,dbp] for age in [54,55,69,70,89] for rr in [20,21,23,24,25,26,29,30] for hr in [109,110,139,140] for dbp in [34,35,39,40,49,50]]
    df=pd.DataFrame(complete+edges,columns=['age','triage_resprate','triage_heartrate','triage_dbp'])
    with contextlib.redirect_stdout(io.StringIO()):ns['add_score_CART'](df)
    assert np.array_equal(df.score_CART.values,[cart(*r) for r in complete+edges]);assert len(complete)==2054
    checks['cart_complete_cases']=len(complete);checks['cart_boundary_fixtures']=len(edges);checks['cart_upstream_source_sha256']=sha(source)
    # Weighted metrics: tied predictions and nonuniform patient weights vs sklearn.
    y=np.array([0,1,0,1,1,0]);p=np.array([.1,.1,.4,.8,.4,.8]);w=np.array([[1,1,1,1,1,1],[2,1,3,4,2,1],[1,3,2,1,4,2]])
    z=stats(y,p,w)
    for j in range(len(w)):
        assert abs(z['auroc'][j]-roc_auc_score(y,p,sample_weight=w[j]))<1e-12
        assert abs(z['auprc'][j]-average_precision_score(y,p,sample_weight=w[j]))<1e-12
        assert abs(z['brier'][j]-brier_score_loss(y,p,sample_weight=w[j]))<1e-12
    checks['weighted_tied_metric_fixtures']=True
    # Existing paper values must reproduce on unchanged panel supports.
    prior=list(csv.DictReader((ROOT/'runs/paper-specialist-integration-20261103-v1/common_support.csv').open()))
    metrics=list(csv.DictReader((WORK/'scores/risk_metrics.csv').open()))+list(csv.DictReader((WORK/'scores/cxr_metrics.csv').open()))
    index={(r['panel'],r['task'],r['model'],r['metric']):r for r in metrics}
    compared=0
    for r in prior:
        panel='table2a' if r['condition']=='text' and r['task'] in RISK else 'table2c' if r['condition']=='text_image' and r['task'] in CXR else None
        if panel and r['metric'] in ['auroc','binary_brier']:
            key=(panel,r['task'],r['model'],'brier' if r['metric']=='binary_brier' else 'auroc');new=index[key]
            assert int(new['n'])==int(r['metric_n'])
            assert abs(float(new['estimate'])-float(r['estimate']))<1e-12,(key,new,r)
            compared+=1
    checks['original_paper_points_reproduced']=compared
    # Every CXR task predicted once with finite raw probabilities and correct gold.
    cx=json.loads((WORK/'cxr/predictions.restricted.json').read_text());expected={r['item_id'] for r in rows if r['task'] in CXR}
    assert len(cx)==len(expected)==len({r['item_id'] for r in cx}) and {r['item_id'] for r in cx}==expected
    assert all(r['y']==reg[r['item_id']]['y'] and 0<=r['p']<=1 for r in cx)
    cm=json.loads((WORK/'cxr/completed.json').read_text());assert cm['weight_sha256']==sha(WEIGHT)
    checks['cxr_prediction_count']=len(cx);checks['cxr_image_count']=cm['images'];checks['cxr_weight_hash_verified']=True
    # Every bootstrap interval must be ordered and have reported valid replicates.
    for part in ['risk','cxr']:
        for suffix in ['metrics','paired']:
            for r in csv.DictReader((WORK/f'scores/{part}_{suffix}.csv').open()):
                assert float(r['ci_low'])<=float(r['ci_high']) and 0<int(r['valid_boot'])<=2000
    checks['interval_validity']=True
    dump(WORK/'verification.json',dict(status='passed',checks=checks));print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
