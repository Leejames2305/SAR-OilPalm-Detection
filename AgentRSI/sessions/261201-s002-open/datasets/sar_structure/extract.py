"""Label-free 6.43m L-band decomposition crown/ring and structural change.
Yamaguchi inputs are dB: signed finite samples cross-mask Cal power support.
"""
from pathlib import Path
import numpy as np,pandas as pd,rasterio
from rasterio.warp import transform
OUT=Path(__file__).parent;ROOT=Path('/app')
D=pd.concat([pd.read_csv(ROOT/'data/L_labelled.csv').drop(columns='label'),pd.read_csv(ROOT/'data/unlabelled.csv')],ignore_index=True)[['estate','Long','Lat']]
def load(e,date,suffix):
 p=ROOT/'rasters'/f'ALOS2-Subset_{e}_{date}_{suffix}.tif'
 with rasterio.open(p) as s:return s.read().astype(float),s.transform,s.crs
rows=[]
for e,d in D.groupby('estate',sort=False):
 vals={};ns={}
 for date in ['260610','261014']:
  power,aff,crs=load(e,date,'Cal_Spk_TC');h,ha,hc=load(e,date,'Cal_mat_HAlpha_Spk_TC');y,ya,yc=load(e,date,'Cal_mat_Yamaguchi_Spk_TC')
  valid=np.isfinite(power).all(0)&(power>0).all(0)
  power=np.where(valid[None],10*np.log10(np.maximum(power,1e-12)),np.nan)
  h=np.where(valid[None]&np.isfinite(h)&(h>0),h,np.nan)
  y=np.where(valid[None]&np.isfinite(y),y,np.nan)
  assert ha==aff and ya==aff and hc==crs and yc==crs
  xz,yz=transform('EPSG:4326',crs,d.Long.tolist(),d.Lat.tolist());r,c=rasterio.transform.rowcol(aff,xz,yz);r=np.array(r);c=np.array(c)
  # ~6m center, ~19m 3x3 crown and 5x5 outer ring (~32m) footprints.
  arrays=[(power,['HH','HV','VH','VV']),(h,['H','A','alpha']),(y,['Pd','Pv','Ps','Pc'])]
  for a,names in arrays:
   for b,n in enumerate(names):
    bdata=a[b];patch=[]
    for dy in range(-2,3):
     for dx in range(-2,3):patch.append(bdata[np.clip(r+dy,0,bdata.shape[0]-1),np.clip(c+dx,0,bdata.shape[1]-1)])
    patch=np.array(patch).T;dr=np.array([(dy,dx) for dy in range(-2,3) for dx in range(-2,3)]);crown=(np.abs(dr).max(1)<=1);ring=~crown
    v=patch[:,crown];bg=np.nanmean(patch[:,ring],axis=1);mean=np.nanmean(v,axis=1)
    for stat,value in [('centre',patch[:,12]),('mean',mean),('contrast',mean-bg),('sd',np.nanstd(v,axis=1)),('p25',np.nanpercentile(v,25,axis=1)),('p75',np.nanpercentile(v,75,axis=1))]:vals[f'{date}_{n}_{stat}']=value
    ns[f'{date}_{n}']=np.isfinite(v).sum(1)
  # Four nonnegative scattering-component fractions from exponentiated dB.
  lin=10**(y/10);total=np.sum(lin,axis=0);frac=lin/np.maximum(total,1e-20)
  for b,n in enumerate(['Pd','Pv','Ps','Pc']):
   patch=[]
   for dy in range(-2,3):
    for dx in range(-2,3):patch.append(frac[b,np.clip(r+dy,0,frac.shape[1]-1),np.clip(c+dx,0,frac.shape[2]-1)])
   patch=np.array(patch).T;dr=np.array([(dy,dx) for dy in range(-2,3) for dx in range(-2,3)]);cr=(np.abs(dr).max(1)<=1)
   mean=np.nanmean(patch[:,cr],1);bg=np.nanmean(patch[:,~cr],1)
   vals[f'{date}_{n}_frac']=mean;vals[f'{date}_{n}_fraccontrast']=mean-bg
  for a,b in [('Pv','Ps'),('Pd','Ps'),('Pc','Pv')]:
   for stat in ['mean','contrast']:vals[f'{date}_{a}minus{b}_{stat}']=vals[f'{date}_{a}_{stat}']-vals[f'{date}_{b}_{stat}']
 for n in list(vals):
  if n.startswith('261014_'):vals['delta_'+n[7:]]=vals[n]-vals['260610_'+n[7:]]
 out=d.copy();out=pd.concat([out.reset_index(drop=True),pd.DataFrame(vals)],axis=1);rows.append(out)
 print(e,out.shape,'NaNs',out.isna().sum().sum(),'min valid3x3',min(x.min() for x in ns.values()),flush=True)
result=D.merge(pd.concat(rows,ignore_index=True),on=['estate','Long','Lat'],how='left',validate='one_to_one')
assert len(result)==7220 and np.isfinite(result.iloc[:,3:].to_numpy()).all()
result.to_parquet(OUT/'features.parquet',index=False)
print('DONE',result.shape,flush=True)
