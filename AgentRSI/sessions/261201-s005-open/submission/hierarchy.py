"""Joint multi-task logistic / pairwise / smooth-AP model, trained from scratch."""
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler,SplineTransformer,PolynomialFeatures,QuantileTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis,QuadraticDiscriminantAnalysis
from learners import base,raw

def shared_design(a,b,ctx,c):
 kind=c.get('features','compact');x=raw(a,ctx['datasets_dir'],kind);z=raw(b,ctx['datasets_dir'],kind)
 if c.get('normalization','standard')=='quantile':
  sc=QuantileTransformer(n_quantiles=min(len(x),100),output_distribution='normal',subsample=None).fit(x);x=sc.transform(x);z=sc.transform(z)
 else:
  sc=StandardScaler().fit(x);x=sc.transform(x);z=sc.transform(z)
 x=np.clip(x,-c.get('clip',4),c.get('clip',4));z=np.clip(z,-c.get('clip',4),c.get('clip',4))
 kind=c.get('basis','linear')
 if kind=='spline':
  tr=SplineTransformer(n_knots=3,degree=2,include_bias=False,knots='quantile',extrapolation='linear').fit(x)
  xx=tr.transform(x);zz=tr.transform(z);sc=StandardScaler().fit(xx);x=np.c_[x,.35*np.clip(sc.transform(xx),-4,4)];z=np.c_[z,.35*np.clip(sc.transform(zz),-4,4)]
 elif kind=='poly':
  # Selected vigor x local relative condition interactions, rather than full combinatorics.
  ia=[0,1,2,3];ib=[6,7,8,9,10,11,12]
  xx=np.stack([x[:,i]*x[:,j] for i in ia for j in ib],axis=1);zz=np.stack([z[:,i]*z[:,j] for i in ia for j in ib],axis=1)
  x=np.c_[x,.25*xx];z=np.c_[z,.25*zz]
 return x,z

def features(a,b,ctx,c):
 middle=c.get('middle','drop');datasets=[a]+[v for k,v in sorted(ctx['other_labeled'].items())]
 xs=[];zs=None;ys=[];ws=[];es=[];localdims=[]
 for e,d in enumerate(datasets):
  if middle=='drop':d=d[d.label.isin(['Healthy','Unhealthy'])].reset_index(drop=True)
  localcfg={k:v for k,v in c.items() if k in base.DEFAULT};localcfg['clip']=c.get('clip',4)
  local,targ,_,names=base.design(d,b if e==0 else d,ctx['datasets_dir'],localcfg)
  if c.get('context',True)==False:keep=[i for i,n in enumerate(names) if n not in [f'ae{i}' for i in range(8)]+[f'sar{i}' for i in range(8)]];local=local[:,keep];targ=targ[:,keep]
  share,st=shared_design(d,b if e==0 else d,ctx,c)
  # Independent local residuals retain meaning for estate-specific PCA/geometry.
  localdims.append(local.shape[1]);xs.append((local,share));es.append(np.full(len(d),e));ys.append(d.label.map({'Healthy':0.,'Middle':c.get('middle_y',.3),'Unhealthy':1.}).to_numpy())
  y=ys[-1];w=np.where(y==1,len(y)/2/max(1,(y==1).sum()),len(y)/2/max(1,(y==0).sum()))
  if middle!='drop':w[(y>0)&(y<1)]=c.get('middle_weight',.3)*len(y)/2/max(1,((y>0)&(y<1)).sum())
  w*=len(xs[0][0])/len(d);ws.append(w)
  if e==0:zs=(targ,st)
 size=sum(localdims);sd=xs[0][1].shape[1];x=np.zeros((sum(len(v[0]) for v in xs),size+sd));z=np.zeros((len(b),size+sd));start=0;col=0
 for i,(local,share) in enumerate(xs):
  n=len(local);x[start:start+n,col:col+local.shape[1]]=local;x[start:start+n,size:]=c.get('share',1)*share
  if i==0:z[:,:local.shape[1]]=zs[0];z[:,size:]=c.get('share',1)*zs[1]
  start+=n;col+=local.shape[1]
 y=np.hstack(ys);w=np.hstack(ws);e=np.hstack(es)
 return x,z,y,w,e,size

def smooth_ap(s,y,estate,tau=.5,kind='ap'):
 val=0.;grad=np.zeros(len(s))
 for e in np.unique(estate):
  ix=np.flatnonzero((estate==e)&((y==0)|(y==1)));pos=ix[y[ix]==1];neg=ix[y[ix]==0]
  if not len(pos) or not len(neg):continue
  if kind=='pairwise':
   dif=(s[neg][None,:]-s[pos][:,None])/tau;P=expit(dif);scale=1/(len(pos)*len(neg));val+=np.logaddexp(0,dif).sum()*scale
   grad[pos]-=P.sum(1)*scale/tau;grad[neg]+=P.sum(0)*scale/tau
  else:
   P=expit((s[ix][None,:]-s[pos][:,None])/tau);Q=P*(1-P)/tau;posmask=y[ix]==1
   den=1+P.sum(1);num=1+P[:,posmask].sum(1)
   if kind=='aplog':
    val-=np.log(num/den).mean();D=Q*(1/den[:,None]-posmask[None,:]/num[:,None])/len(pos)
   else:
    val-=(num/den).mean();D=Q*(num[:,None]/den[:,None]**2-posmask[None,:]/den[:,None])/len(pos)
   grad[ix]+=D.sum(0);grad[pos]-=D.sum(1)
 return val,grad

def predict(a,b,ctx,c):
 x,z,y,w,e,size=features(a,b,ctx,c);C=c.get('C',.15);pen=np.full(x.shape[1],1/C);pen[size:]=1/c.get('global_C',.15)
 def logloss(beta):
  s=x@beta;val=np.sum(w*(np.logaddexp(0,s)-y*s))+.5*np.sum(pen*beta**2)
  return val,x.T@(w*(expit(s)-y))+pen*beta
 res=minimize(logloss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':700,'ftol':1e-10})
 beta=res.x
 if c.get('loss','logistic')!='logistic':
  kind=c['loss'];scale=len(y)/3
  def ranking(beta):
   loss,grad=smooth_ap(x@beta,y,e,c.get('tau',1),kind);p=c.get('rank_reg',1.)
   return scale*loss+.5*p*np.sum(pen*beta**2),scale*x.T@grad+p*pen*beta
  rr=minimize(ranking,beta,jac=True,method='L-BFGS-B',options={'maxiter':400,'ftol':1e-10});beta=rr.x
 return np.asarray(z@beta,np.float64)
