"""Preserve adaptive stand profiles while bounding total deviation from incumbent."""
import sys
import numpy as np
from models import base,previous
from selection import choose
from models import hybrid,tail
def run(a,b,ctx,c):
 d=a[a.label.isin(['Healthy','Unhealthy'])].reset_index(drop=True);y=d.label.eq('Unhealthy').to_numpy(int);f,s,_=base.fit(d,b,ctx,{})
 mode=c.get('profile','previous')
 if mode=='previous':
  # Use the original adaptive selector and its train and target predictions together.
  g=previous.original_groups(a,ctx);heights=base.read(a,ctx['datasets_dir'],['height_mean6'])[:,0]
  from sklearn.model_selection import GroupKFold
  from sklearn.metrics import average_precision_score
  allowed=['reference','capacity','conservative','low_context','low_canopy'] if np.median(heights)<2 else ['reference','capacity','conservative','optical_rich','source_regularized','linear_geometry']
  scores={}
  for name in allowed:
   pred=np.zeros(len(a))
   for tr,te in GroupKFold(min(3,len(np.unique(g)))).split(a,groups=g):pred[te]=previous.predict_config(a.iloc[tr].reset_index(drop=True),a.iloc[te].drop(columns='label').reset_index(drop=True),ctx,previous.PROFILES[name])
   mask=a.label.isin(['Healthy','Unhealthy']).to_numpy();scores[name]=average_precision_score(a.label.eq('Unhealthy').to_numpy(int)[mask],pred[mask])-(0 if name=='reference' else .005)
  cfg=previous.PROFILES[max(scores,key=scores.get)]
 else:_,cfg,_=choose(a,ctx,'pigment')
 # Prediction on own training covariates is used only for scale matching, not accuracy claims.
 target=b if len(d)==0 else __import__('pandas').concat([d.drop(columns='label'),b],ignore_index=True)
 score=hybrid(a,target,ctx,cfg);rf=score[:len(d)];rs=score[len(d):]
 rs=(rs-rf.mean())/max(rf.std(),1e-8)*f.std()+f.mean();rf=(rf-rf.mean())/max(rf.std(),1e-8)*f.std()+f.mean()
 enrichment=y[np.argsort(f)[-max(1,int(.1*len(f))):]].mean()/max(y.mean(),1e-8);w=1/max(1.,enrichment/3.)
 bound=f.std();rf=f+w*bound*np.tanh((rf-f)/max(bound,1e-8));rs=s+w*bound*np.tanh((rs-s)/max(bound,1e-8))
 return tail(d,b,ctx,rf,rs)
