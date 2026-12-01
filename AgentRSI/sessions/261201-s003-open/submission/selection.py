"""Compact block-honest capacity profiles; all estates use the same family."""
import json,sys
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from scipy.stats import rankdata
from models import base,previous,groups
from models import predict,tail
PROFILES=previous.PROFILES
CACHE={}
def choose(a,ctx,mode='bounded',seeds=(0,)):
 d=a.reset_index(drop=True);h=base.read(d,ctx['datasets_dir'],['height_mean6'])[:,0]
 allowed=['reference','capacity','conservative','low_context','low_canopy'] if np.median(h)<2 else ['reference','capacity','conservative','optical_rich','source_regularized','linear_geometry']
 g=groups(d,ctx['estate']);mask=d.label.isin(['Healthy','Unhealthy']).to_numpy();y=d.label.eq('Unhealthy').to_numpy(int)[mask]
 scores={};preds={}
 for name in allowed:
  cfg={**PROFILES[name]}
  if mode in ['bounded','bounded_stable','bounded_oof']:cfg['bound']=1.
  if mode=='pigment':cfg['temporal']='pigment'
  if mode=='bounded_oof':cfg['calibration']='oof'
  ps=[]
  for seed in seeds:
   pred=np.zeros(len(d));ug=np.unique(g)
   if seed:
    np.random.default_rng(seed).shuffle(ug);mapping={v:i%3 for i,v in enumerate(ug)};fg=np.array([mapping[v] for v in g]);splits=[(np.flatnonzero(fg!=i),np.flatnonzero(fg==i)) for i in range(3)]
   else:splits=GroupKFold(min(3,len(ug))).split(d,groups=g)
   for tr,te in splits:
    pred[te]=predict(d.iloc[tr].reset_index(drop=True),d.iloc[te].drop(columns='label').reset_index(drop=True),ctx,cfg)
   ps.append(pred)
  preds[name]=np.mean(ps,axis=0)
  scores[name]=np.mean([average_precision_score(y,p[mask]) for p in ps])-(0 if name=='reference' else .005)
 if mode=='bounded_stable':
  # Estimate uncertainty of improvement with paired whole-block weights.
  # Select complexity only if its average paired gain exceeds one standard error.
  rng=np.random.default_rng(39103);ug=np.unique(g[mask]);boots={}
  for name in allowed:
   vals=[]
   for _ in range(120):
    pick=rng.choice(ug,len(ug),replace=True);counts={v:int(np.sum(pick==v)) for v in ug};w=np.array([counts[v] for v in g[mask]])
    if (w*y).sum()==0:continue
    vals.append(average_precision_score(y,preds[name][mask],sample_weight=w)-average_precision_score(y,preds['reference'][mask],sample_weight=w))
   boots[name]=np.std(vals)
  scores={n:v-(boots[n] if n!='reference' else 0.) for n,v in scores.items()}
 best=max(scores,key=scores.get)
 return best,{**PROFILES[best],**({'bound':1.} if mode in ['bounded','bounded_stable','bounded_oof'] else {}),**({'temporal':'pigment'} if mode=='pigment' else {}),**({'calibration':'oof'} if mode=='bounded_oof' else {})},scores
def selected(a,b,ctx,mode='bounded'):
 key=(ctx['estate'],tuple(map(tuple,a[['Long','Lat']].to_numpy())),mode)
 if key not in CACHE:CACHE[key]=choose(a,ctx,mode,(0,311,312) if mode=='bounded_stable' else (0,))
 name,c,scores=CACHE[key]
 return predict(a,b,ctx,c)
