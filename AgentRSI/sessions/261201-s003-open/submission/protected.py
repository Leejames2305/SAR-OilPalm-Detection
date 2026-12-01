"""Protect confident anchor rankings while refining ambiguous screening cases."""
import sys
import numpy as np
from scipy.special import expit
from scipy.stats import norm
from models import base
from models import raw_features,tail,hybrid
from lightgbm import LGBMClassifier
def run(a,b,ctx,c):
 d=a[a.label.isin(['Healthy','Unhealthy'])].reset_index(drop=True);root=ctx['datasets_dir'];y=d.label.eq('Unhealthy').to_numpy(int);f,s,_=base.fit(d,b,ctx,{})
 feature_cfg={'temporal':c.get('temporal','previous')}
 x=raw_features(d,d,root,feature_cfg);z=raw_features(b,d,root,feature_cfg);xs=[x];ys=[y];ws=[base.weights(y)]
 for e,g in sorted(ctx['other_labeled'].items()):
  g=g[g.label.isin(['Healthy','Unhealthy'])].reset_index(drop=True);yy=g.label.eq('Unhealthy').to_numpy(int);xs.append(raw_features(g,g,root,feature_cfg));ys.append(yy);ws.append(len(d)/len(g)*base.weights(yy))
 m=LGBMClassifier(n_estimators=120,num_leaves=4,max_depth=2,learning_rate=.035,min_child_samples=70,reg_lambda=20.,reg_alpha=.3,colsample_bytree=.85,n_jobs=ctx['cpus'],verbosity=-1,random_state=561202,deterministic=True,force_col_wise=True)
 m.fit(np.vstack(xs),np.hstack(ys),sample_weight=np.hstack(ws));rf=m.predict(x,raw_score=True);rs=m.predict(z,raw_score=True);rs=(rs-rf.mean())/max(rf.std(),1e-8)*f.std()+f.mean();rf=(rf-rf.mean())/max(rf.std(),1e-8)*f.std()+f.mean()
 kind=c.get('protection','margin');sd=max(f.std(),1e-8);bound=sd
 def refine(anchor,branch):
  delta=bound*np.tanh((branch-anchor)/bound)
  if kind=='margin':w=.75/np.cosh(np.clip(anchor/2,-10,10))**2
  elif kind=='highrank':
   q=np.searchsorted(np.sort(f),anchor)/len(f);w=.5*(1-.9*expit((q-.75)/.05))
  elif kind=='agreement':
   # Keep decreases modest when primary low-vigor evidence already indicates risk.
   w=np.where(delta<0,.15,.5)
  elif kind=='coherence':
   # Shared residuals shrink when the fitted anchor already has strong screening separation.
   q=np.searchsorted(np.sort(f),anchor)/len(f);separation=np.mean(y[np.argsort(f)[-max(1,int(.1*len(f))):]])/max(y.mean(),1e-8);w=.5/max(1.,separation/3.)
  else:raise ValueError(kind)
  return anchor+w*delta
 return tail(d,b,ctx,refine(f,rf),refine(s,rs))
CONFIGS={n:dict(protection=n.removeprefix('protected_')) for n in ['protected_margin','protected_highrank','protected_agreement','protected_coherence']}
