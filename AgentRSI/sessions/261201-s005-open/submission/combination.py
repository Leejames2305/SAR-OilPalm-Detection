"""Cross-family research ensemble for a common pipeline across all estates."""
import sys,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit

import confidence,models
import joint_boost_v2,covariate_models,ordinal

def predict(a,b,ctx,c):
 models._DATASETS_ROOT=ctx['datasets_dir']
 target=pd.concat([a.drop(columns='label'),b],ignore_index=True)
 s0=confidence.run(a,target,ctx,{'confidence':'oof_skill'})
 f=s0[:len(a)];s=s0[len(a):]
 branch=c.get('branch','boost')
 if branch=='boost':p=joint_boost_v2.predict(a,target,ctx,dict(cycles=8,local=c.get('local',0)))
 elif branch=='ordinal':p=ordinal.predict(a,target,ctx,dict(family='ordinal',middle_weight=1.,temporal_weight=.25))
 elif branch in ['recent_optical','pigment']:
  p=covariate_models.predict(a,target,ctx,dict(dataset=branch,kind=c.get('kind','change'),weight=c.get('new_weight',.3),family=c.get('family','cat')))
 else:raise ValueError(branch)
 ref=p[:len(a)];s1=(p[len(a):]-ref.mean())/max(ref.std(),1e-8)*f.std()+f.mean()
 w=c.get('blend',.5)
 if c.get('adapt',False):
  # Spectral dynamic range gates nonlinear capacity when NDVI is strongly saturated.
  w*=expit((a.NDVI.std(ddof=0)-.02)/.004)
 s=(1-w)*s+w*s1
 return np.asarray(s,np.float64)
