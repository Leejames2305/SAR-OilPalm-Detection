"""Source-normalized pooled shallow-tree / ridge hybrid, offline and CPU-only."""
from pathlib import Path
import importlib.util
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
_spec=importlib.util.spec_from_file_location('triage_linear_anchor',Path(__file__).with_name('model_engine.py'))
base=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(base)
CONFIG = {'blend': 0.5}

def trajectories(d,root):
 ix=['NDVI','NDRE','NDMI','NBR','PSRI','EVI2','NIRv']
 a=np.stack([base.read(d,root,[f'y{year}_c_{i}' for i in ix],'temporal_optical') for year in range(2020,2027)],axis=1)
 slope=np.sum((np.arange(7)-3)[None,:,None]*a,axis=1)/28
 recent=a[:,-1]-a[:,-3:-1].mean(1);older=a[:,-3:-1].mean(1)-a[:,:3].mean(1)
 return np.c_[slope,recent,recent-older/2,a[:,-1]-a[:,0],a.std(1)]

def features(d,ref,root):
 cols=base.OPT+base.HEIGHT+base.MIX
 a=np.c_[ref.NDVI.to_numpy(float),base.read(ref,root,cols),trajectories(ref,root)]
 b=np.c_[d.NDVI.to_numpy(float),base.read(d,root,cols),trajectories(d,root)]
 return np.clip(StandardScaler().fit(a).transform(b),-4.,4.)

def predict_config(labeled,unlabeled,ctx,c):
 with threadpool_limits(max(1,int(ctx['cpus']))):
  d=labeled[labeled.label.isin(['Healthy','Unhealthy'])].reset_index(drop=True)
  if not len(unlabeled):return np.empty(0,dtype=np.float64)
  y=d.label.eq('Unhealthy').to_numpy(int)
  if len(np.unique(y))<2:return np.full(len(unlabeled),float(y.mean()),dtype=np.float64)
  root=ctx['datasets_dir'];f,s,_=base.fit(d,unlabeled,ctx,c)
  a=features(d,d,root);b=features(unlabeled,d,root);xs=[a];ys=[y];ws=[base.weights(y)]
  for _,g in sorted(ctx['other_labeled'].items()):
   g=g[g.label.isin(['Healthy','Unhealthy'])];yy=g.label.eq('Unhealthy').to_numpy(int)
   xs.append(features(g,g,root));ys.append(yy);ws.append(len(d)/len(g)*base.weights(yy))
  m=LGBMClassifier(n_estimators=c.get('trees',120),num_leaves=4,max_depth=2,learning_rate=.035,min_child_samples=70,reg_lambda=c.get('l2',20.),reg_alpha=.3,colsample_bytree=.85,n_jobs=max(1,int(ctx['cpus'])),verbosity=-1,random_state=561202,deterministic=True,force_col_wise=True)
  m.fit(np.vstack(xs),np.hstack(ys),sample_weight=np.hstack(ws));rf=m.predict(a,raw_score=True);rs=m.predict(b,raw_score=True)
  sd=max(rf.std(),1e-8);mean=rf.mean();rs=(rs-mean)/sd*f.std()+f.mean();rf=(rf-mean)/sd*f.std()+f.mean()
  w=c.get('blend',.5);f=(1-w)*f+w*rf;s=(1-w)*s+w*rs
  br,bs=base.core(d,unlabeled,ctx)
  z=(unlabeled.NDVI.to_numpy()-d.NDVI.mean())/max(d.NDVI.std(ddof=0),1e-8)
  fallback=base.calibrate(f,br,bs);cap=np.quantile(f,.75)
  desired=np.minimum(fallback,cap+.1*np.std(f)*(bs-np.median(br))/max(np.std(br),1e-8))
  w=np.clip((-z-2.5+.35)/.7,0,1);s=s+w*np.maximum(desired-s,0)
  return np.asarray(s,dtype=np.float64)

from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
PROFILES={
 'reference':dict(blend=.5),
 'conservative':dict(blend=.25,C=.06,pool_strength=.25,clip=3.),
 'capacity':dict(blend=.5,trees=200,l2=40.),
 'low_context':dict(blend=.5,C=.15,context_weight=.5,clip=3.),
 'optical_rich':dict(blend=.5,C=.06,opt_weight=.7,mix_weight=.4,clip=3.),
 'source_regularized':dict(blend=.5,C=.3,pool_strength=4.,clip=3.),
 'linear_geometry':dict(blend=.5,C=.15,poly='none',clip=3.),
 'low_canopy':dict(blend=.5,C=.06,height_weight=.1,ae_weight=.25,sar_weight=.15,mix_weight=.4,clip=3.)}

def original_groups(d,ctx):
 frame=base.table(str(ctx['datasets_dir']),'triage_v12').index.to_frame(index=False)
 u=frame[frame.estate==ctx['estate']]
 x=(d.Long.to_numpy()-u.Long.min())*111320*np.cos(np.deg2rad(u.Lat.mean()));y=(d.Lat.to_numpy()-u.Lat.min())*110540
 return np.floor(x/80).astype(np.int64)*100000+np.floor(y/80).astype(np.int64)

def fit_predict(labeled,unlabeled,ctx):
 if len(unlabeled)==0:return np.empty(0,dtype=np.float64)
 d=labeled.reset_index(drop=True);g=original_groups(d,ctx);heights=base.read(d,ctx['datasets_dir'],['height_mean6'])[:,0]
 allowed=['reference','capacity','conservative','low_context','low_canopy'] if np.median(heights)<2 else ['reference','capacity','conservative','optical_rich','source_regularized','linear_geometry']
 scores={}
 for name in allowed:
  cfg=PROFILES[name];pred=np.full(len(d),np.nan)
  for tr,te in GroupKFold(min(3,len(np.unique(g)))).split(d,groups=g):
   if d.iloc[tr].label.eq('Unhealthy').sum()<2:pred[te]=0.;continue
   pred[te]=predict_config(d.iloc[tr].reset_index(drop=True),d.iloc[te].drop(columns='label').reset_index(drop=True),ctx,cfg)
  mask=d.label.isin(['Healthy','Unhealthy']).to_numpy();y=d.label.eq('Unhealthy').to_numpy(int)[mask];scores[name]=average_precision_score(y,pred[mask])
 best=max(scores,key=lambda n:scores[n]-(0 if n=='reference' else .005))
 return predict_config(labeled,unlabeled,ctx,PROFILES[best])

if __name__ == '__main__':
 import sys,pickle
 with open(sys.argv[1],'rb') as f:labeled,unlabeled,ctx=pickle.load(f)
 np.save(sys.argv[2],fit_predict(labeled,unlabeled,ctx))
