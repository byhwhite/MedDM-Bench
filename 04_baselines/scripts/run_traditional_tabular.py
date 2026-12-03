"""Fixed-hyperparameter patient-OOF LR and CatBoost, no test-guided selection."""
import sys,time,warnings
from pathlib import Path
from traditional_baselines_common import *
sys.path.insert(0,str(WORK/'deps'))
import joblib
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from catboost import CatBoostClassifier

class Features:
    def fit(self,states):
        x=[extract(s) for s in states]
        self.numeric=sorted({k for n,_,_ in x for k in n})
        self.imputer=SimpleImputer(strategy='median',add_indicator=True)
        a=self.imputer.fit_transform(self.numeric_array(x))
        self.scaler=StandardScaler().fit(a)
        self.categories=DictVectorizer(sparse=True).fit([c for _,c,_ in x])
        self.text=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=2000,sublinear_tf=True).fit([t for _,_,t in x])
        return self
    def numeric_array(self,x):return np.array([[n.get(k,np.nan) for k in self.numeric] for n,_,_ in x])
    def transform(self,states):
        x=[extract(s) for s in states]
        a=self.scaler.transform(self.imputer.transform(self.numeric_array(x)))
        b=self.categories.transform([c for _,c,_ in x]);c=self.text.transform([t for _,_,t in x])
        return hstack([csr_matrix(a),b,c],format='csr',dtype=np.float64)

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--task',choices=RISK,required=True);args=ap.parse_args()
    rows=[r for r in load() if r['task']==args.task];out=WORK/'tabular'/args.task;out.mkdir(parents=True,exist_ok=False)
    y=np.array([r['y'] for r in rows]);fold=np.array([r['fold'] for r in rows]);preds={m:np.full(len(rows),np.nan) for m in ['LR','CatBoost']};audit=[]
    warnings.simplefilter('error',ConvergenceWarning)
    for k in range(5):
        tr=np.flatnonzero(fold!=k);te=np.flatnonzero(fold==k)
        assert not ({rows[i]['cluster_id'] for i in tr}&{rows[i]['cluster_id'] for i in te})
        states=[rows[i]['state'] for i in tr];ft=Features().fit(states);a=ft.transform(states);b=ft.transform([rows[i]['state'] for i in te])
        joblib.dump(ft,out/f'features_fold{k}.joblib')
        models={'LR':LogisticRegression(C=1.,solver='lbfgs',max_iter=4000,tol=1e-7),
                'CatBoost':CatBoostClassifier(iterations=500,depth=5,learning_rate=.03,l2_leaf_reg=3,loss_function='Logloss',random_seed=SEED+k,thread_count=4,verbose=False,allow_writing_files=False)}
        for name,m in models.items():
            start=time.time();m.fit(a,y[tr]);preds[name][te]=m.predict_proba(b)[:,1]
            joblib.dump(m,out/f'{name}_fold{k}.joblib')
            audit.append(dict(task=args.task,model=name,fold=k,train_n=len(tr),test_n=len(te),train_positive=int(y[tr].sum()),test_positive=int(y[te].sum()),features=a.shape[1],seconds=time.time()-start,train_patient_hash=anon(sorted({rows[i]['cluster_id'] for i in tr})),test_patient_hash=anon(sorted({rows[i]['cluster_id'] for i in te}))))
            print(args.task,k,name,round(time.time()-start,2),flush=True)
    result=[]
    for name,p in preds.items():
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        result += [dict(item_id=r['item_id'],task=args.task,model=name,fold=r['fold'],y=r['y'],p=float(p[i])) for i,r in enumerate(rows)]
    dump(out/'predictions.restricted.json',result);savecsv(out/'fit_audit.csv',audit)
    dump(out/'completed.json',dict(n=len(rows),models=list(preds),prediction_sha256=sha(out/'predictions.restricted.json')))

if __name__=='__main__':main()
