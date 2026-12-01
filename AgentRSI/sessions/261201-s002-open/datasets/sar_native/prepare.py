"""Radiometrically registered native-SAR 45m multi-polarimetric patches, no labels."""
import numpy as np,pandas as pd,rasterio,json,hashlib
from rasterio.warp import transform,reproject,Resampling
from pathlib import Path
from scipy.ndimage import map_coordinates
OUT=Path('/run/agentrsi/colab-io/in');OUT.mkdir(parents=True,exist_ok=True)
D=pd.concat([pd.read_csv('/app/data/L_labelled.csv').drop(columns='label'),pd.read_csv('/app/data/unlabelled.csv')],ignore_index=True)[['estate','Long','Lat']]
allpatch=np.zeros((7220,22,7,7),np.float32);support=[]
for e,g in D.groupby('estate',sort=False):
 arrays=[]
 ref=None
 for date in ['260610','261014']:
  with rasterio.open(f'/app/rasters/ALOS2-Subset_{e}_{date}_Cal_Spk_TC.tif') as s:
   a=s.read().astype(float);good=np.isfinite(a).all(0)&(a>0).all(0)
   a=np.where(good[None],10*np.log10(np.maximum(a,1e-12)),np.nan)
   if ref is None:ref=dict(transform=s.transform,crs=s.crs,shape=s.shape)
   source=dict(transform=s.transform,crs=s.crs)
  parts=[a]
  for suffix in ['HAlpha','Yamaguchi']:
   with rasterio.open(f'/app/rasters/ALOS2-Subset_{e}_{date}_Cal_mat_{suffix}_Spk_TC.tif') as s:
    b=s.read().astype(float);b=np.where(good[None]&np.isfinite(b),b,np.nan);parts.append(b)
  a=np.concatenate(parts)
  registered=np.zeros((11,*ref['shape']),np.float32)
  for k in range(11):reproject(a[k],registered[k],src_transform=source['transform'],src_crs=source['crs'],dst_transform=ref['transform'],dst_crs=ref['crs'],resampling=Resampling.bilinear,src_nodata=np.nan,dst_nodata=np.nan)
  arrays.append(registered)
 a=np.concatenate(arrays)
 xs,ys=transform('EPSG:4326',ref['crs'],g.Long.tolist(),g.Lat.tolist());aff=~ref['transform'];px,py=aff*(np.array(xs),np.array(ys));dx,dy=np.meshgrid(np.arange(-3,4),np.arange(-3,4));coords=np.stack([py[:,None,None]-.5+dy,px[:,None,None]-.5+dx])
 p=np.stack([map_coordinates(k,coords,order=1,mode='nearest') for k in a],axis=1)
 support.append(dict(estate=e,total=int(p.size),missing=int((~np.isfinite(p)).sum())))
 for k in range(22):
  v=p[:,k];v[~np.isfinite(v)]=np.nanmedian(v);p[:,k]=v
 allpatch[g.index]=p
 print(e,p.shape,support[-1],flush=True)
# Independent estate/channel robust scale, no labels, shared encoder.
for e,g in D.groupby('estate',sort=False):
 p=allpatch[g.index];med=np.median(p,axis=(0,2,3),keepdims=True);sd=np.maximum(np.std(p,axis=(0,2,3),keepdims=True),1e-4);allpatch[g.index]=np.clip((p-med)/sd,-5,5)
np.savez_compressed(OUT/'sar_native_patches.npz',patch=allpatch)
D.to_parquet('/app/report/provenance/sar_native_keys.parquet',index=False)
Path('/app/report/provenance/sar_native_support.json').write_text(json.dumps(support,indent=2))
print('DONE',allpatch.shape,'MB',allpatch.nbytes/2**20,flush=True)
