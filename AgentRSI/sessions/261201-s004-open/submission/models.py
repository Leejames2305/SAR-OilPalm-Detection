"""Research models: cross-fitted offsets, robust trajectories, anchored ensembles."""
import sys, hashlib, json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
import importlib.util
def _load(name,filename):
 spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(filename));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
base=_load('runtime_base','model_engine.py')
previous=_load('runtime_previous','prior_worker.py')
def groups(d,e):
 frame=base.table(str(_DATASETS_ROOT),'triage_v12').index.to_frame(index=False);u=frame[frame.estate.eq(e)]
 x=(d.Long.to_numpy()-u.Long.min())*111320*np.cos(np.deg2rad(u.Lat.mean()));y=(d.Lat.to_numpy()-u.Lat.min())*110540
 return np.floor(x/80).astype(np.int64)*100000+np.floor(y/80).astype(np.int64)
_DATASETS_ROOT=None

from threadpoolctl import threadpool_limits

def temporal(d,root,kind='previous',ref=None):
 if kind=='none':return np.empty((len(d),0))
 if kind=='previous':return previous.trajectories(d,root)
 ix=['NDVI','NDRE','NDMI'];t=np.stack([base.read(d,root,[f'y{y}_{mode}_{i}' for i in ix],'temporal_optical') for mode in ['p','c'] for y in range(2020,2027)],axis=1).reshape(len(d),2,7,3)
 def robust(a):
  sl=np.median(np.stack([(a[:,:,j]-a[:,:,i])/(j-i) for i in range(7) for j in range(i+1,7)],axis=2),axis=2)
  early=np.median(a[:,:,:3],axis=2);late=np.median(a[:,:,4:],axis=2);recent=a[:,:,-1]-np.median(a[:,:,3:6],axis=2)
  return sl,late-early,recent
 sl,dr,re=robust(t)
 if kind=='robust':return np.c_[sl.reshape(len(d),-1),dr.reshape(len(d),-1),re.reshape(len(d),-1)]
 if kind=='pigment':
  # Pigment changes orthogonal to biomass/water changes, fitted without labels.
  r=t if ref is None else np.stack([base.read(ref,root,[f'y{y}_{mode}_{i}' for i in ix],'temporal_optical') for mode in ['p','c'] for y in range(2020,2027)],axis=1).reshape(len(ref),2,7,3)
  out=[]
  for mode in range(2):
   rr=r[:,mode].reshape(-1,3);a=np.c_[np.ones(len(rr)),rr[:,[0,2]]];coef=np.linalg.lstsq(a,rr[:,1],rcond=None)[0]
   z=t[:,mode,:,1]-coef[0]-t[:,mode,:,0]*coef[1]-t[:,mode,:,2]*coef[2]
   slope=np.median(np.stack([(z[:,j]-z[:,i])/(j-i) for i in range(7) for j in range(i+1,7)],axis=1),axis=1)
   out.extend([slope,np.median(z[:,4:],axis=1)-np.median(z[:,:3],axis=1),z[:,-1]-np.median(z[:,3:6],axis=1)])
  return np.c_[sl.reshape(len(d),-1),np.array(out).T]
 if kind=='persistent':
  # Separate slow pigment decline from abrupt land-management canopy clearing.
  dif=np.diff(t,axis=2);neg=(dif<0).mean(2);abrupt=np.max(np.abs(dif),axis=2)
  return np.c_[sl.reshape(len(d),-1),neg.reshape(len(d),-1),abrupt.reshape(len(d),-1)]
 raise ValueError(kind)

def raw_features(d,ref,root,c):
 cols=base.OPT+base.HEIGHT+base.MIX
 a=np.c_[ref.NDVI.to_numpy(float),base.read(ref,root,cols),temporal(ref,root,c.get('temporal','previous'),ref)]
 b=np.c_[d.NDVI.to_numpy(float),base.read(d,root,cols),temporal(d,root,c.get('temporal','previous'),ref)]
 # No coordinate input to the shared nonlinear correction.
 return np.clip(StandardScaler().fit(a).transform(b),-4.,4.)

def tail(d,b,ctx,f,s):
 br,bs=base.core(d,b,ctx);z=(b.NDVI.to_numpy()-d.NDVI.mean())/max(d.NDVI.std(ddof=0),1e-8)
 fallback=base.calibrate(f,br,bs);cap=np.quantile(f,.75)
 desired=np.minimum(fallback,cap+.1*np.std(f)*(bs-np.median(br))/max(np.std(br),1e-8))
 w=np.clip((-z-2.5+.35)/.7,0,1)
 return s+w*np.maximum(desired-s,0)

OFFSET_CACHE={}
def crossfit_offset(d,ctx,c):
 cfg={k:v for k,v in c.items() if k in base.DEFAULT};cfg['guard']='budgetfloor'
 source_key=tuple((e,hashlib.sha256(g[['Long','Lat','label']].to_csv(index=False).encode()).hexdigest()) for e,g in sorted(ctx['other_labeled'].items()))
 key=(ctx['estate'],tuple(map(tuple,d[['Long','Lat']].to_numpy())),json.dumps(cfg,sort_keys=True),source_key)
 if key in OFFSET_CACHE:return OFFSET_CACHE[key]
 off=np.zeros(len(d));g=groups(d,ctx['estate'])
 for tr,te in GroupKFold(min(3,len(np.unique(g)))).split(d,groups=g):
  a=d.iloc[tr].reset_index(drop=True);b=d.iloc[te].drop(columns='label').reset_index(drop=True)
  if a.label.nunique()<2:continue
  off[te]=base.fit_predict(a,b,ctx,cfg)
 OFFSET_CACHE[key]=off
 return off

def residual(a,b,ctx,c):
 d=a[a.label.isin(['Healthy','Unhealthy'])].reset_index(drop=True);y=d.label.eq('Unhealthy').to_numpy(int)
 f,s,_=base.fit(d,b,ctx,c);xs=[raw_features(d,d,ctx['datasets_dir'],c)];ys=[y];ws=[base.weights(y)];offs=[crossfit_offset(d,ctx,c)]
 for e,g in sorted(ctx['other_labeled'].items()):
  if not c.get('source',True):break
  g=g[g.label.isin(['Healthy','Unhealthy'])].reset_index(drop=True);yy=g.label.eq('Unhealthy').to_numpy(int)
  cc={**ctx,'estate':e,'other_labeled':{k:v for k,v in ctx['other_labeled'].items() if k!=e}}
  # Source residual targets never depend on any target-estate labels.
  xs.append(raw_features(g,g,ctx['datasets_dir'],c));ys.append(yy);ws.append(len(d)/len(g)*base.weights(yy));offs.append(crossfit_offset(g,cc,c))
 x=np.vstack(xs);yy=np.hstack(ys);w=np.hstack(ws);offset=np.hstack(offs)
 def objective(pred,data):
  prob=expit(np.clip(pred+offset,-30,30));return w*(prob-yy),w*prob*(1-prob)
 params=dict(objective=objective,learning_rate=.03,num_leaves=4,max_depth=2,min_data_in_leaf=70,lambda_l2=c.get('l2',40.),lambda_l1=.3,verbosity=-1,num_threads=int(ctx['cpus']),seed=561203,deterministic=True,force_col_wise=True)
 m=lgb.train(params,lgb.Dataset(x,label=yy,free_raw_data=False),num_boost_round=c.get('trees',120))
 rf=m.predict(xs[0],num_threads=int(ctx['cpus']));rs=m.predict(raw_features(b,d,ctx['datasets_dir'],c),num_threads=int(ctx['cpus']))
 cap=c.get('bound',1.);wgt=c.get('blend',.5);rf=cap*np.tanh(rf/cap);rs=cap*np.tanh(rs/cap)
 f=f+wgt*rf;s=s+wgt*rs
 return tail(d,b,ctx,f,s)

def hybrid(a,b,ctx,c):
 d=a[a.label.isin(['Healthy','Unhealthy'])].reset_index(drop=True);y=d.label.eq('Unhealthy').to_numpy(int)
 f,s,_=base.fit(d,b,ctx,c);x=raw_features(d,d,ctx['datasets_dir'],c);z=raw_features(b,d,ctx['datasets_dir'],c)
 xs=[x];ys=[y];ws=[base.weights(y)]
 for e,g in sorted(ctx['other_labeled'].items()):
  g=g[g.label.isin(['Healthy','Unhealthy'])].reset_index(drop=True);yy=g.label.eq('Unhealthy').to_numpy(int)
  xs.append(raw_features(g,g,ctx['datasets_dir'],c));ys.append(yy);ws.append(len(d)/len(g)*base.weights(yy)*c.get('source_weight',1.))
 m=lgb.LGBMClassifier(n_estimators=c.get('trees',120),num_leaves=4,max_depth=2,learning_rate=.035,min_child_samples=70,reg_lambda=c.get('l2',20.),reg_alpha=.3,colsample_bytree=.85,n_jobs=int(ctx['cpus']),verbosity=-1,random_state=561202,deterministic=True,force_col_wise=True)
 m.fit(np.vstack(xs),np.hstack(ys),sample_weight=np.hstack(ws));rf=m.predict(x,raw_score=True);rs=m.predict(z,raw_score=True)
 method=c.get('calibration','train')
 if method=='oof':
  # Refit nonlinear fits within original blocks to calibrate branch spread honestly.
  oof=np.zeros(len(d));g=groups(d,ctx['estate'])
  for tr,te in GroupKFold(min(3,len(np.unique(g)))).split(d,groups=g):
   mm=lgb.LGBMClassifier(**m.get_params());xx=[xs[0][tr]]+xs[1:];yy=[ys[0][tr]]+ys[1:];ww=[base.weights(yy[0])]+ws[1:]
   mm.fit(np.vstack(xx),np.hstack(yy),sample_weight=np.hstack(ww));oof[te]=mm.predict(x[te],raw_score=True)
  reference=oof
 else:reference=rf
 sd=max(reference.std(),1e-8);mean=reference.mean();rs=(rs-mean)/sd*f.std()+f.mean();rf=(rf-mean)/sd*f.std()+f.mean()
 w=c.get('blend',.5)
 if c.get('bound'):
  bound=c['bound']*f.std();rs=s+bound*np.tanh((rs-s)/max(bound,1e-8));rf=f+bound*np.tanh((rf-f)/max(bound,1e-8))
 f=(1-w)*f+w*rf;s=(1-w)*s+w*rs
 return tail(d,b,ctx,f,s)

def anchored_previous(a,b,ctx,c):
 inc=base.fit_predict(a,b,ctx,{'guard':'budgetfloor'});p=previous.fit_predict(a,b,ctx)
 # Convert each branch to its target rank; robust to branch-specific fold scale.
 from scipy.stats import rankdata
 w=c.get('blend',.5)
 if c.get('rank',False):return (1-w)*rankdata(inc)/len(inc)+w*rankdata(p)/len(p)
 return (1-w)*inc+w*p

def predict(a,b,ctx,c):
 if len(b)==0:return np.empty(0,dtype=np.float64)
 if a[a.label.isin(['Healthy','Unhealthy'])].label.nunique()<2:return np.zeros(len(b),dtype=np.float64)
 with threadpool_limits(max(1,int(ctx['cpus']))):
  family=c.get('family','hybrid');fn={'hybrid':hybrid,'residual':residual,'anchored':anchored_previous}[family]
  return np.asarray(fn(a,b,ctx,c),np.float64)
