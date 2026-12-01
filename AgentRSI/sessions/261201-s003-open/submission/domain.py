"""Stand-conditioned transfer and block bagging, with a common model family."""
import sys,json
import numpy as np
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
from models import base,groups
from models import raw_features,tail

def descriptor(ref,root):
 h=base.read(ref,root,base.HEIGHT)[:,0];v=ref.NDVI.to_numpy(float)
 # Label-free stand descriptors on the currently available reference trees.
 return np.array([np.median(h)/10,np.quantile(h,.75)/10,np.median(v),np.std(v)*5])
def design(d,ref,root,c):
 z=raw_features(d,ref,root,c)
 if c.get('condition',False):
  desc=descriptor(ref,root);z=np.c_[z,np.tile(desc,(len(d),1))]
 return z
def run(a,b,ctx,c):
 root=ctx['datasets_dir'];d=a[a.label.isin(['Healthy','Unhealthy'])].reset_index(drop=True);y=d.label.eq('Unhealthy').to_numpy(int);f,s,_=base.fit(d,b,ctx,c)
 refs=[d]+[g[g.label.isin(['Healthy','Unhealthy'])].reset_index(drop=True) for _,g in sorted(ctx['other_labeled'].items())]
 estates=[ctx['estate']]+sorted(ctx['other_labeled']);xs=[design(g,g,root,c) for g in refs];ys=[g.label.eq('Unhealthy').to_numpy(int) for g in refs]
 weights=[base.weights(yy)*len(d)/len(yy) for yy in ys]
 z=design(b,d,root,c);n=c.get('bags',1);rf=np.zeros(len(d));rs=np.zeros(len(b));rng=np.random.default_rng(761203)
 for bag in range(n):
  ws=[w.copy() for w in weights]
  if n>1:
   # Sample original whole blocks in each estate, preserving local dependence.
   for k,(g,e) in enumerate(zip(refs,estates)):
    gg=groups(g,e);ug=np.unique(gg);pick=rng.choice(ug,len(ug),replace=True);counts={v:np.sum(pick==v) for v in ug};bw=np.array([counts[v] for v in gg]);ws[k]*=bw
   if c.get('source_bag',False):
    which=rng.integers(1,3);ws[which]*=0
  if c.get('source_bag',False) and n==1:raise ValueError('requires bags')
  m=LGBMClassifier(n_estimators=180 if c.get('condition') else 120,num_leaves=6 if c.get('condition') else 4,max_depth=3 if c.get('condition') else 2,learning_rate=.03,min_child_samples=70,reg_lambda=40.,reg_alpha=.5,colsample_bytree=.9,n_jobs=int(ctx['cpus']),verbosity=-1,random_state=561203+bag,deterministic=True,force_col_wise=True)
  m.fit(np.vstack(xs),np.hstack(ys),sample_weight=np.hstack(ws));r=m.predict(xs[0],raw_score=True);t=m.predict(z,raw_score=True)
  if c.get('calibrate_rank',False):
   order=np.sort(r);r=np.searchsorted(order,r,side='right')/len(r);t=np.searchsorted(order,t,side='right')/len(r)
  sd=max(r.std(),1e-8);mu=r.mean();rf+=(r-mu)/sd;rs+=(t-mu)/sd
 rf=rf/n*f.std()+f.mean();rs=rs/n*f.std()+f.mean();w=c.get('blend',.5)
 if c.get('bound'):
  cap=c['bound']*f.std();rf=f+cap*np.tanh((rf-f)/max(cap,1e-8));rs=s+cap*np.tanh((rs-s)/max(cap,1e-8))
 return tail(d,b,ctx,(1-w)*f+w*rf,(1-w)*s+w*rs)
CONFIGS={
 'conditioned':dict(condition=True),
 'conditioned_bounded':dict(condition=True,bound=1.),
 'blockbag':dict(bags=12),
 'blockbag_bounded':dict(bags=12,bound=1.),
 'sourcebag':dict(bags=12,source_bag=True),
 'sourcebag_conditioned':dict(bags=12,source_bag=True,condition=True),
 'rankbag':dict(bags=12,calibrate_rank=True),
}
