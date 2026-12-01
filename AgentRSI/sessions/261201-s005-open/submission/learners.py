"""Distinct direct learners; no incumbent score offsets."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.svm import SVC,SVR
from sklearn.kernel_approximation import RBFSampler
from sklearn.metrics.pairwise import rbf_kernel,linear_kernel
from scipy.special import logit
import importlib.util
_spec=importlib.util.spec_from_file_location('joint_triage_base',Path(__file__).with_name('model_engine.py'))
base=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(base)


def raw(d,root,kind='compact'):
 cols=base.OPT+base.HEIGHT+base.MIX
 out=[d[['NDVI']].to_numpy(float),base.read(d,root,cols)]
 if kind in ['temporal','all','optical']:
  ix=['NDVI','NDRE','NDMI','NBR','PSRI','EVI2','NIRv']
  t=np.stack([base.read(d,root,[f'y{year}_{m}_{i}' for i in ix],'temporal_optical') for m in ['p','c'] for year in range(2020,2027)],axis=1).reshape(len(d),2,7,7)
  sl=np.sum((np.arange(7)-3)[None,None,:,None]*t,axis=2)/28
  recent=t[:,:,-1]-np.mean(t[:,:,3:6],axis=2)
  old=np.mean(t[:,:,3:6],axis=2)-np.mean(t[:,:,:3],axis=2)
  out += [sl.reshape(len(d),-1),recent.reshape(len(d),-1),old.reshape(len(d),-1)]
 if kind in ['sar','all']:
  sarcols=[c for c in d if c.startswith(('HH_','HV_','VH_','VV_','HAlpha_'))]
  sar=d[sarcols].to_numpy(float).copy()
  for i,c in enumerate(sarcols):
   if not c.startswith('HAlpha_'):sar[:,i]=10*np.log10(np.maximum(sar[:,i],1e-12))
  out+=[sar,sar[:,7:]-sar[:,:7]]
 if kind=='optical':out=[out[0],out[1][:,:12],out[2],out[3],out[4]]
 return np.hstack(out)
