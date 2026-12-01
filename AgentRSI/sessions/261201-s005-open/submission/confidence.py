"""Whole-block OOF confidence with bounded common-family adaptation."""
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from scipy.special import expit
from models import base,previous,hybrid,tail

def recall(y,s,q=.1):
 n=q*len(y);cut=np.sort(s)[-max(1,int(np.ceil(n)))];above=s>cut;tied=s==cut
 return (y[above].sum()+max(0,n-above.sum())*y[tied].mean())/max(1,y.sum())

def run(a,b,ctx,c):
 d=a[a.label.isin(['Healthy','Unhealthy'])].reset_index(drop=True)
 if len(b)==0:return np.empty(0,dtype=np.float64)
 if d.label.nunique()<2:return np.full(len(b),d.label.eq('Unhealthy').mean(),dtype=np.float64)
 y=d.label.eq('Unhealthy').to_numpy(int);f,s,_=base.fit(d,b,ctx,{})
 g=previous.original_groups(a,ctx);heights=base.read(a,ctx['datasets_dir'],['height_mean6'])[:,0]
 allowed=['reference','capacity','conservative','low_context','low_canopy'] if np.median(heights)<2 else ['reference','capacity','conservative','optical_rich','source_regularized','linear_geometry']
 scores={}
 for name in allowed:
  pred=np.zeros(len(a))
  for tr,te in GroupKFold(min(3,len(np.unique(g)))).split(a,groups=g):
   train=a.iloc[tr].reset_index(drop=True)
   pred[te]=previous.predict_config(train,a.iloc[te].drop(columns='label').reset_index(drop=True),ctx,previous.PROFILES[name]) if train.label.eq('Unhealthy').sum()>1 else 0.
  mask=a.label.isin(['Healthy','Unhealthy']).to_numpy();scores[name]=average_precision_score(a.label.eq('Unhealthy').to_numpy(int)[mask],pred[mask])-(0 if name=='reference' else .005)
 cfg=previous.PROFILES[max(scores,key=scores.get)]
 target=pd.concat([d.drop(columns='label'),b],ignore_index=True);score=hybrid(a,target,ctx,cfg);hf=score[:len(d)];hs=score[len(d):]
 hs=(hs-hf.mean())/max(hf.std(),1e-8)*f.std()+f.mean();hf=(hf-hf.mean())/max(hf.std(),1e-8)*f.std()+f.mean()
 group=previous.original_groups(d,ctx);oof=np.zeros(len(d));ens=[]
 for tr,te in GroupKFold(min(3,len(np.unique(group)))).split(d,groups=group):
  sub=d.iloc[tr].reset_index(drop=True)
  if sub.label.nunique()<2:
   ens.append(np.full(len(target),f.mean()));oof[te]=f.mean();continue
  _,pred,_=base.fit(sub,target,ctx,{})
  pred=(pred-pred[:len(d)].mean())/max(pred[:len(d)].std(),1e-8)*f.std()+f.mean();oof[te]=pred[te];ens.append(pred)
 E=recall(y,oof)/.1;wo=1/max(1.,E/3);AP=average_precision_score(y,oof)-y.mean();kind=c.get('confidence','oof_enrichment');sd=max(f.std(),1e-8)
 def refine(anchor,branch,unc):
  delta=sd*np.tanh((branch-anchor)/sd);q=np.searchsorted(np.sort(f),anchor,side='right')/len(f)
  if kind=='oof_enrichment':w=wo
  elif kind=='oof_skill':w=np.clip(1/(1+(max(0,AP)/.30)**4),.15,1.)
  elif kind=='oof_skill_soft':w=np.clip(1/(1+(max(0,AP)/.30)**2),.15,1.)
  elif kind=='rank_asymmetric':w=np.where(delta<0,1-(1-wo)*expit((q-.65)/.08),1.)
  elif kind=='rank_symmetric':w=1-(1-wo)*expit((q-.65)/.08)
  elif kind=='ap_threshold':w=.25+.75*expit((.30-AP)/.035)
  elif kind=='ap_threshold_wide':w=.25+.75*expit((.30-AP)/.075)
  elif kind=='score_linear':return anchor+wo*(branch-anchor)
  elif kind=='larger_radius':return anchor+wo*2*sd*np.tanh((branch-anchor)/(2*sd))
  else:raise ValueError(kind)
  return anchor+w*delta
 return np.asarray(tail(d,b,ctx,refine(f,hf,None),refine(s,hs,None)),np.float64)
