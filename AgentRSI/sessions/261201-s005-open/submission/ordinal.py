"""Joint ordinal / multinomial regression with estate-specific category thresholds."""
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logsumexp
from sklearn.preprocessing import StandardScaler
from learners import base,raw
from hierarchy import shared_design

def design(a,b,ctx,c):
 datasets=[a]+[d for e,d in sorted(ctx['other_labeled'].items())];loc=[];ss=[];ys=[];ws=[];es=[]
 for i,d in enumerate(datasets):
  x,z,_,names=base.design(d,b if i==0 else d,ctx['datasets_dir'],{'clip':c.get('clip',3),'C':c.get('C',.15)})
  r,t=shared_design(d,b if i==0 else d,ctx,c)
  if c.get('temporal_weight',0):
   rr=raw(d,ctx['datasets_dir'],'temporal')[:,25:];sc=StandardScaler().fit(rr);r=np.c_[r,c['temporal_weight']*np.clip(sc.transform(rr),-3,3)]
   if i==0:t=np.c_[t,c['temporal_weight']*np.clip(sc.transform(raw(b,ctx['datasets_dir'],'temporal')[:,25:]),-3,3)]
  loc.append(x);ss.append(r);ys.append(d.label.map({'Healthy':0,'Middle':1,'Unhealthy':2}).to_numpy(int));es.append(np.full(len(d),i))
  y=ys[-1];w=np.ones(len(y))
  for v in [0,1,2]:w[y==v]=len(y)/(2 if 1 not in y else 3)/max(1,(y==v).sum())*(c.get('middle_weight',.4) if v==1 else 1)
  w*=len(a)/len(d);ws.append(w)
  if i==0:tz=z;ts=t
 size=sum(x.shape[1] for x in loc);sd=ss[0].shape[1];x=np.zeros((sum(len(v) for v in loc),size+sd));z=np.zeros((len(b),size+sd));start=0;col=0
 for i,(xx,rr) in enumerate(zip(loc,ss)):
  n=len(xx);x[start:start+n,col:col+xx.shape[1]]=xx;x[start:start+n,size:]=rr
  if i==0:z[:,:xx.shape[1]]=tz;z[:,size:]=ts
  start+=n;col+=xx.shape[1]
 return x,z,np.hstack(ys),np.hstack(ws),np.hstack(es),size

def predict(a,b,ctx,c):
 x,z,y,w,e,size=design(a,b,ctx,c);n,p=x.shape;pen=np.full(p,1/c.get('C',.15));pen[size:]=1/c.get('global_C',.15);kind=c.get('family','ordinal')
 if kind=='multinomial':
  # Three-class middle is not assumed to occupy an intermediate point on disease axis.
  B=np.zeros((p,2));target=np.c_[y==1,y==2]
  def obj(flat):
   B=flat.reshape(p,2);s=x@B;pr=np.exp(np.c_[np.zeros(n),s]-logsumexp(np.c_[np.zeros(n),s],axis=1)[:,None]);loss=-np.sum(w*np.log(np.maximum(pr[np.arange(n),y],1e-15)))+.5*np.sum(pen[:,None]*B*B)
   grad=x.T@(w[:,None]*(pr[:,1:]-target))+pen[:,None]*B
   return loss,grad.ravel()
  res=minimize(obj,B.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-11});B=res.x.reshape(p,2);s=z@B
  return s[:,1]
 else:
  # Two cumulative targets share one health-severity direction, with estate-specific thresholds.
  # P(Y>=Middle) and P(Y>=Unhealthy) handled with a composite ordinal likelihood.
  y1=(y>=1).astype(float);y2=(y>=2).astype(float)
  ww=w.copy();ww[y==1]*=c.get('middle_weight',.4)
  D=np.eye(3)[e];P=np.c_[x,D];T=np.c_[z,np.tile([1,0,0],(len(z),1))];pen2=np.r_[pen,[.01]*3]
  def obj(beta):
   B=beta[:-3];gap=beta[-3:];s=P@B;g=expit(gap[e]);delta=np.logaddexp(0,gap[e]);s2=s-delta
   loss=np.sum(ww*(np.logaddexp(0,s)-y1*s+np.logaddexp(0,s2)-y2*s2))+.5*np.sum(pen2*B*B)+.05*np.sum(gap**2)
   grad1=ww*(expit(s)-y1);grad2=ww*(expit(s2)-y2)
   gr=P.T@(grad1+grad2)+pen2*B;gg=np.bincount(e,weights=-grad2*g,minlength=3)+.1*gap
   return loss,np.r_[gr,gg]
  res=minimize(obj,np.zeros(P.shape[1]+3),jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-11});return T@res.x[:-3]
