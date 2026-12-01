"""Runtime common physical-floor wrapper around the verified global spectral ensemble."""
import numpy as np,pandas as pd
from combination import predict as ensemble
from models import tail
from scipy.special import expit

def predict(a,b,ctx,c):
 if not len(b):return np.empty(0,dtype=np.float64)
 d=a[a.label.isin(['Healthy','Unhealthy'])].reset_index(drop=True)
 if d.label.nunique()<2:return np.full(len(b),d.label.eq('Unhealthy').mean(),dtype=np.float64)
 target=pd.concat([d.drop(columns='label'),b],ignore_index=True)
 blend=.5
 if c.get('saturation',False):blend=.5*expit((a.NDVI.std(ddof=0)-.02)/.004)
 s=ensemble(a,target,ctx,dict(branch='recent_optical',kind='compact',blend=blend));f=s[:len(d)];s=s[len(d):]
 return np.asarray(tail(d,b,ctx,f,s),np.float64)
