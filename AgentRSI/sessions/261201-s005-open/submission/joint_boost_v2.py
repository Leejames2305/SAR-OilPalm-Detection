"""Backfitted multitask semiparametric boosting, explicit shared/local nonlinear effects."""
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from learners import base,raw

def predict(a,b,ctx,c):
 ds=[a]+[g for e,g in sorted(ctx['other_labeled'].items())];loc=[];ys=[];ws=[];phy=[];pools=[]
 for i,d in enumerate(ds):
  d=d[d.label.ne('Middle')].reset_index(drop=True);ds[i]=d
  cf={k:v for k,v in c.items() if k in base.DEFAULT};cf['clip']=c.get('clip',3.)
  x,z,_,ns=base.design(d,b if i==0 else d,ctx['datasets_dir'],cf);loc.append(x);y=d.label.eq('Unhealthy').to_numpy(float);ys.append(y);ws.append(base.weights(y))
  pools.append(np.array([j for j,n in enumerate(ns) if n in base.OPT]))
  r=raw(d,ctx['datasets_dir'],c.get('features','temporal'));sc=StandardScaler().fit(r);r=np.clip(sc.transform(r),-4,4);phy.append(r)
  if i==0:tz=z;test=np.clip(sc.transform(raw(b,ctx['datasets_dir'],c.get('features','temporal'))),-4,4)
 C=c.get('C',.15);betas=[]
 for x,y,w in zip(loc,ys,ws):
  m=LogisticRegression(C=C,fit_intercept=False,max_iter=1500,tol=1e-7).fit(x,y,sample_weight=w);betas.append(m.coef_[0])
 # Directed source-only prior never feeds target labels back into source fitting.
 centre=np.mean([betas[i][pools[i]] for i in [1,2]],axis=0)
 offsets=[np.zeros(len(d)) for d in ds];local_test=np.zeros(len(b));shared_test=np.zeros(len(b));start=np.cumsum([0]+[len(d) for d in ds])
 def fit_linear(i):
  x,y,w=loc[i],ys[i],ws[i];pool=pools[i];off=offsets[i];pen=1/C
  def objective(beta):
   s=x@beta+off;diff=beta[pool]-centre
   loss=np.sum(w*(np.logaddexp(0,s)-y*s))+.5*pen*np.sum(beta*beta)
   grad=x.T@(w*(expit(s)-y))+pen*beta
   if i==0:
    loss+=.5*pen*(np.sum(diff**2)-np.sum(beta[pool]**2));grad[pool]+=pen*(diff-beta[pool])
   return loss,grad
  return minimize(objective,betas[i],jac=True,method='L-BFGS-B',options={'maxiter':400,'ftol':1e-11}).x
 betas[0]=fit_linear(0)
 for cycle in range(c.get('cycles',4)):
  # First fit common physical residual function, optional local interaction via estate indicators.
  x=np.vstack(phy);y=np.hstack(ys);w=np.hstack([ww*len(ds[0])/len(d) for ww,d in zip(ws,ds)]);prior=np.hstack([xx@be+off for xx,be,off in zip(loc,betas,offsets)])
  if c.get('indicators',False):
   es=np.hstack([np.full(len(d),i) for i,d in enumerate(ds)]);x=np.c_[x,np.eye(3)[es]];st=np.c_[test,np.tile([1,0,0],(len(test),1))]
  else:st=test
  def objective(pred,data):
   pr=expit(prior+pred);return w*(pr-y),w*pr*(1-pr)
  params=dict(objective=objective,learning_rate=c.get('lr',.04),num_leaves=c.get('leaves',4),max_depth=c.get('depth',2),min_data_in_leaf=c.get('leaf',70),lambda_l2=c.get('l2',30),lambda_l1=.3,num_threads=int(ctx['cpus']),verbosity=-1,deterministic=True,force_col_wise=True,seed=1301+cycle)
  m=lgb.train(params,lgb.Dataset(x,label=y),num_boost_round=c.get('trees',40));full=m.predict(x,num_threads=ctx['cpus']);shared_test+=m.predict(st,num_threads=ctx['cpus'])
  for i in range(3):offsets[i]+=full[start[i]:start[i+1]]
  if c.get('local',0)>0:
   # Local optical residual branch is fitted at lower learning rate / higher regularization.
   for i in range(3):
    prior0=loc[i]@betas[i]+offsets[i];yy=ys[i];ww=ws[i]
    def local_objective(pred,data):
     pr=expit(prior0+pred);return ww*(pr-yy),ww*pr*(1-pr)
    pp={**params,'objective':local_objective,'lambda_l2':c.get('local_l2',80),'learning_rate':params['learning_rate']*c['local'],'min_data_in_leaf':c.get('local_leaf',50)}
    mm=lgb.train(pp,lgb.Dataset(phy[i],label=yy),num_boost_round=c.get('trees',40));offsets[i]+=mm.predict(phy[i],num_threads=ctx['cpus'])
    if i==0:local_test+=mm.predict(test,num_threads=ctx['cpus'])
  for i in range(3):betas[i]=fit_linear(i)
 f=loc[0]@betas[0]+offsets[0];s=tz@betas[0]+shared_test+local_test
 if c.get('guard',True):
  d=ds[0];br,bs=base.core(d,b,ctx);z=(b.NDVI.to_numpy()-d.NDVI.mean())/max(d.NDVI.std(ddof=0),1e-8);fallback=base.calibrate(f,br,bs);cap=np.quantile(f,.75);desired=np.minimum(fallback,cap+.1*np.std(f)*(bs-np.median(br))/max(np.std(br),1e-8));w=np.clip((-z-2.5+.35)/.7,0,1);s=s+w*np.maximum(desired-s,0)
 return np.asarray(s,np.float64)
