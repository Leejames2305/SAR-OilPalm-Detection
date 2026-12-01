"""New spectral covariates under a common source-regularized direct learning family."""
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from learners import base,raw

def newcols(c,root):
 name=c.get('dataset','pigment');cols=list(base.table(str(root),name).columns);kind=c.get('kind','compact')
 if name=='pigment':
  names=['CIred','MTCI','REIP','SIPI','PSRI','MCARI','TCARI','OSAVI','NDRE5','NDRE6','NDRE7','rededge_slope','swir_ratio']
  if kind=='compact':return [f'y2026_{m}_{n}' for m in ['p','c'] for n in names]
  if kind=='change':return [f'change_{m}_{n}' for m in ['p','c'] for n in names]+[f'y2026_c_{n}' for n in names]
  if kind=='pigment':return [f'y2026_{m}_{n}' for m in ['p','c'] for n in ['CIred','MTCI','REIP','SIPI','PSRI','MCARI','TCARI']]
  if kind=='compact_physical':return ['y2026_'+n for n in ['c_CIred','c_MTCI','c_TCARI','c_CIgreen','c_REIP','p_CIred','p_REIP','p_SIPI','p_PSRI','iqr_CIgreen','c_NDRE5','c_rededge_slope']]
  if kind=='all':return cols
 else:
  names=['NDVI','NDRE','NDMI','NBR','PSRI','EVI2','NIRv','CIred','MTCI','GRVI']
  if kind=='compact':return [f'late_{m}_{n}' for m in ['p','c'] for n in names]
  if kind=='change':return [f'change_late_{m}_{n}' for m in ['p','c'] for n in names]
  if kind=='latest':return [f'latest_{m}_{n}' for m in ['p','c'] for n in names]+[f'change_latest_{m}_{n}' for m in ['p','c'] for n in names]
  if kind=='compact_physical':return [f'{tag}_{m}_{n}' for tag in ['early','late'] for m in ['p','c'] for n in ['NDRE','NDMI','CIred']]
  if kind=='all':return [n for n in cols if not n.endswith('nobs')]
 raise ValueError((name,kind))

def newfeatures(d,ref,ctx,c):
 cols=newcols(c,ctx['datasets_dir']);name=c.get('dataset','pigment');a=base.read(ref,ctx['datasets_dir'],cols,name);b=base.read(d,ctx['datasets_dir'],cols,name);sc=StandardScaler().fit(a);a=np.clip(sc.transform(a),-3,3);b=np.clip(sc.transform(b),-3,3)
 if c.get('pca',False):
  p=PCA(n_components=min(c.get('components',8),a.shape[1])).fit(a);a=p.transform(a);b=p.transform(b);sc=StandardScaler().fit(a);a=sc.transform(a);b=sc.transform(b)
 return a,b

def design(a,b,ctx,c):
 cf={k:v for k,v in c.items() if k in base.DEFAULT};x,z,_,names=base.design(a,b,ctx['datasets_dir'],cf)
 if c.get('replace',False):
  keep=[i for i,n in enumerate(names) if n not in base.OPT+base.MIX];x=x[:,keep];z=z[:,keep];names=[names[i] for i in keep]
 a,t=newfeatures(b,a,ctx,c);w=c.get('weight',.3)
 if c.get('interact',False):
  sa=StandardScaler().fit(a);aa=sa.transform(a);tt=sa.transform(t);ndsc=StandardScaler().fit(a[:,[0]]); # interactions with existing vigor standardization
  na=(x[:,[0]]);nb=z[:,[0]];a=np.c_[a,.3*a*na];t=np.c_[t,.3*t*nb]
 return np.c_[x,w*a],np.c_[z,w*t],names+[f'extra{i}' for i in range(a.shape[1])]

def predict(a,b,ctx,c):
 d=a[a.label.ne('Middle')].reset_index(drop=True);y=d.label.eq('Unhealthy').to_numpy(int);x,z,names=design(d,b,ctx,c);C=c.get('C',.15);pool=np.array([i for i,n in enumerate(names) if n in base.OPT or (c.get('pool_new',False) and n.startswith('extra'))]);cs=[]
 if c.get('family','ridge') in ['cat','lgb']:
  xs=[];ys=[];ws=[]
  for i,g in enumerate([d]+list(v[v.label.ne('Middle')] for _,v in sorted(ctx['other_labeled'].items()))):
   r=raw(g,ctx['datasets_dir'],'temporal');sc=StandardScaler().fit(r);r=np.clip(sc.transform(r),-4,4);nf,_=newfeatures(g,g,ctx,c);geo=StandardScaler().fit(g[['Long','Lat']]);r=np.c_[r,nf,geo.transform(g[['Long','Lat']]),np.tile(np.eye(3)[i],(len(g),1))];xs.append(r);yy=g.label.eq('Unhealthy').to_numpy(int);ys.append(yy);ws.append(base.weights(yy)*len(d)/len(g))
   if i==0:
    _,nf=newfeatures(b,g,ctx,c);test=np.c_[np.clip(sc.transform(raw(b,ctx['datasets_dir'],'temporal')),-4,4),nf,geo.transform(b[['Long','Lat']]),np.tile([1,0,0],(len(b),1))]
  if c['family']=='cat':
   from catboost import CatBoostClassifier
   m=CatBoostClassifier(iterations=350,depth=4,learning_rate=.035,l2_leaf_reg=15,verbose=False,allow_writing_files=False,thread_count=ctx['cpus'],random_seed=1201).fit(np.vstack(xs),np.hstack(ys),sample_weight=np.hstack(ws));return m.predict(test,prediction_type='RawFormulaVal')
  from lightgbm import LGBMClassifier
  m=LGBMClassifier(n_estimators=200,num_leaves=4,max_depth=2,learning_rate=.035,min_child_samples=70,reg_lambda=20,verbosity=-1,deterministic=True,force_col_wise=True,n_jobs=ctx['cpus'],random_state=1201).fit(np.vstack(xs),np.hstack(ys),sample_weight=np.hstack(ws));return m.predict(test,raw_score=True)
 for e,g in sorted(ctx['other_labeled'].items()):
  g=g[g.label.ne('Middle')].reset_index(drop=True);xx,_,_=design(g,g,ctx,c);yy=g.label.eq('Unhealthy').to_numpy(int);m=LogisticRegression(C=C,fit_intercept=False,max_iter=1500,tol=1e-7).fit(xx,yy,sample_weight=base.weights(yy));cs.append(m.coef_[0,pool])
 centre=np.mean(cs,axis=0);pen=1/C;w=base.weights(y)
 def obj(beta):
  s=x@beta;diff=beta[pool]-centre;val=np.sum(w*(np.logaddexp(0,s)-y*s))+.5*pen*np.sum(beta**2)+.5*pen*(np.sum(diff**2)-np.sum(beta[pool]**2));grad=x.T@(w*(expit(s)-y))+pen*beta;grad[pool]+=pen*(diff-beta[pool]);return val,grad
 m=minimize(obj,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':1500,'ftol':1e-11});return np.asarray(z@m.x,np.float64)
