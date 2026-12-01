"""Frozen temporal encoder ablations and raw-series controls."""
import sys
from functools import lru_cache
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from lightgbm import LGBMClassifier
from models import base
from models import temporal,tail
def extra(d,root,c):
 kind=c.get('embedding','pretrained_recent')
 if kind.startswith(('pretrained','random')):return base.read(d,root,kind+'_','presto')
 if kind=='monthly':
  bands=['B4','B5','B8','B8A','B11','B12'];a=np.stack([base.read(d,root,[f'm{j:02d}_{b}' for b in bands],'monthly_s2') for j in range(24)],axis=1)
  ndvi=(a[:,:,2]-a[:,:,0])/(a[:,:,2]+a[:,:,0]+1e-6);ndre=(a[:,:,3]-a[:,:,1])/(a[:,:,3]+a[:,:,1]+1e-6);ndmi=(a[:,:,2]-a[:,:,4])/(a[:,:,2]+a[:,:,4]+1e-6)
  ix=np.stack([ndvi,ndre,ndmi],axis=2);slope=np.sum((np.arange(12)-5.5)[None,:,None]*ix[:,12:],axis=1)/143
  return np.c_[ix.mean(1),np.median(ix[:,12:],axis=1)-np.median(ix[:,:12],axis=1),np.quantile(ix[:,12:],.2,axis=1),slope,ix[:,12:].std(1)]
 if kind=='none':return np.empty((len(d),0))
 raise ValueError(kind)
def features(d,ref,root,c):
 corecols=base.OPT+base.HEIGHT+base.MIX
 a=np.c_[ref.NDVI.to_numpy(),base.read(ref,root,corecols),temporal(ref,root,'previous',ref)];b=np.c_[d.NDVI.to_numpy(),base.read(d,root,corecols),temporal(d,root,'previous',ref)]
 if c.get('model','ridge')=='tree':
  ea=extra(ref,root,c);eb=extra(d,root,c)
  if ea.shape[1]>32:
   sc=StandardScaler().fit(ea);pa=PCA(n_components=8,svd_solver='full').fit(sc.transform(ea));ea=pa.transform(sc.transform(ea));eb=pa.transform(sc.transform(eb))
  sc=StandardScaler().fit(np.c_[a,ea]);return np.clip(sc.transform(np.c_[b,eb]),-4,4)
 return base.scaled(a,b,3)[1]
def run(a,b,ctx,c):
 d=a[a.label.isin(['Healthy','Unhealthy'])].reset_index(drop=True);root=ctx['datasets_dir'];y=d.label.eq('Unhealthy').to_numpy(int);f,s,_=base.fit(d,b,ctx,{})
 if c.get('model','ridge')=='ridge':
  original=base.design
  def augmented(tr,te,root,cfg):
   x,z,oi,names=original(tr,te,root,cfg)
   if c.get('embedding')=='none':return x,z,oi,names
   ea=extra(tr,root,c);eb=extra(te,root,c);ea,eb=base.pcs(ea,eb,True,3);w=c.get('weight',.15)
   return np.c_[x,w*ea],np.c_[z,w*eb],oi,names+['embedding'+str(i) for i in range(ea.shape[1])]
  base.design=augmented
  try:rf,rs,_=base.fit(d,b,ctx,{})
  finally:base.design=original
  return tail(d,b,ctx,rf,rs)
 x=features(d,d,root,c);z=features(b,d,root,c);xs=[x];ys=[y];ws=[base.weights(y)]
 for e,g in sorted(ctx['other_labeled'].items()):
  g=g[g.label.isin(['Healthy','Unhealthy'])].reset_index(drop=True);yy=g.label.eq('Unhealthy').to_numpy(int);xs.append(features(g,g,root,c));ys.append(yy);ws.append(len(d)/len(g)*base.weights(yy))
 m=LGBMClassifier(n_estimators=120,num_leaves=4,max_depth=2,learning_rate=.035,min_child_samples=70,reg_lambda=20.,reg_alpha=.3,colsample_bytree=.85,n_jobs=ctx['cpus'],verbosity=-1,random_state=561202,deterministic=True,force_col_wise=True)
 m.fit(np.vstack(xs),np.hstack(ys),sample_weight=np.hstack(ws));rf=m.predict(x,raw_score=True);rs=m.predict(z,raw_score=True);rs=(rs-rf.mean())/max(rf.std(),1e-8)*f.std()+f.mean();rf=(rf-rf.mean())/max(rf.std(),1e-8)*f.std()+f.mean();w=.5
 bound=f.std();rs=s+bound*np.tanh((rs-s)/max(bound,1e-8));rf=f+bound*np.tanh((rf-f)/max(bound,1e-8))
 return tail(d,b,ctx,(1-w)*f+w*rf,(1-w)*s+w*rs)
