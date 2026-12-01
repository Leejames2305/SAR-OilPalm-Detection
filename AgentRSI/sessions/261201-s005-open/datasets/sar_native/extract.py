"""Rebuild label-free native SAR moments with authoritative positional bands."""
from pathlib import Path
import numpy as np,pandas as pd,rasterio
from rasterio.warp import transform
from rasterio.windows import Window
from scipy.ndimage import uniform_filter
ROOT=Path('/app');OUT=ROOT/'datasets/sar_native';OUT.mkdir(exist_ok=True)
keys=['estate','Long','Lat'];trees=pd.concat([pd.read_csv(ROOT/'data/L_labelled.csv',usecols=keys),pd.read_csv(ROOT/'data/unlabelled.csv',usecols=keys)],ignore_index=True)
rows=[];support=[]
for estate,d in trees.groupby('estate',sort=False):
 out=d.copy().reset_index(drop=True);dates={}
 for date in ['260610','261014']:
  prefix=ROOT/'rasters'/f'ALOS2-Subset_{estate}_{date}'
  with rasterio.open(str(prefix)+'_Cal_Spk_TC.tif') as src:
   power=src.read().astype(float);meta=(src.crs,src.transform,src.width,src.height);xx,yy=transform('EPSG:4326',src.crs,d.Long.to_list(),d.Lat.to_list());rr,cc=rasterio.transform.rowcol(src.transform,xx,yy);rr=np.array(rr);cc=np.array(cc)
  valid=np.isfinite(power).all(0)&(power>0).all(0)
  with rasterio.open(str(prefix)+'_Cal_mat_Yamaguchi_Spk_TC.tif') as src:
   assert (src.crs,src.transform,src.width,src.height)==meta;yama=src.read().astype(float)
  valid &= np.isfinite(yama).all(0)
  # Physical dB units retained. Finite ROI cross-mask, never <=0 masking on Yamaguchi.
  full=np.concatenate([10*np.log10(np.maximum(power,1e-20)),yama],axis=0)
  names=['HH','HV','VH','VV','Pd','Pv','Ps','Pc'];channel={n:full[i] for i,n in enumerate(names)}
  lin=10**(np.clip(yama,-100,30)/10);total=np.maximum(lin.sum(0),1e-15);frac=lin/total
  for i,n in enumerate(['Pd','Pv','Ps','Pc']):channel['f'+n]=frac[i]
  channel['span']=10*np.log10(total);channel['cross_co']=channel['HV']-(channel['HH']+channel['VV'])/2;channel['co_ratio']=channel['HH']-channel['VV'];channel['reciprocity']=channel['HV']-channel['VH'];channel['volume_surface']=channel['Pv']-channel['Ps'];channel['double_surface']=channel['Pd']-channel['Ps']
  def moments(im,n):
   den=uniform_filter(valid.astype(float),n,mode='constant');mu=uniform_filter(np.where(valid,im,0.),n,mode='constant')/np.maximum(den,1e-10);ss=uniform_filter(np.where(valid,im*im,0.),n,mode='constant')/np.maximum(den,1e-10);return mu,np.sqrt(np.maximum(0,ss-mu*mu)),den
  values={}
  for n,im in channel.items():
   m3,s3,v3=moments(im,3);m5,s5,v5=moments(im,5);m9,s9,v9=moments(im,9)
   values[n+'_m3']=m3[rr,cc];values[n+'_sd3']=s3[rr,cc];values[n+'_m5']=m5[rr,cc];values[n+'_sd5']=s5[rr,cc];values[n+'_contrast']=m3[rr,cc]-m9[rr,cc]
  support.append(dict(estate=estate,date=date,min_valid3=float(v3[rr,cc].min()),min_valid9=float(v9[rr,cc].min())))
  for n,v in values.items():out[date+'_'+n]=v
  dates[date]=values
 for n in dates['260610']:out['delta_'+n]=dates['261014'][n]-dates['260610'][n]
 rows.append(out)
out=pd.concat(rows,ignore_index=True);assert len(out)==7220 and not out.duplicated(keys).any() and np.isfinite(out.drop(columns=keys).to_numpy()).all();out.to_parquet(OUT/'features.parquet',index=False)
print(out.shape,support)
(OUT/'MANIFEST.md').write_text('''# Native multitemporal SAR decomposition moments

Source: all three estates ALOS2 Cal_Spk_TC and Cal_mat_Yamaguchi_Spk_TC, June10 and October14 2026. Native EPSG32648 at6.43m. Exact7220 original keys preserved without rounding; WGS84 coordinates reprojected to each raster CRS before pixel indexing. Sigma0 bands1..4 HH/HV/VH/VV linear power ->10log10. Yamaguchi bands1..4 Pd/Pv/Ps/Pc already dB, kept negative. Support cross-masked using all finite andpositive sigma0 bands plus finite Yamaguchi; no <=0 Yamaguchi mask. Masked means/SD within3x3 (~19m),5x5 (~32m); centre3x3-minus9x9 (~58m) local contrasts. Boundaries normalized by valid support. All sampled windows have full support in this extraction.

Yamaguchi components converted10**(clip(dB,-100,30)/10) for total span and fractional components. Features include component fractions, span dB, HVminusmean(HH,VV)dB, HHminusVVdB, HVminusVHdB, PvminusPsdB, PdminusPsdB, their window means/SD/contrasts and OctminusJune changes. Fractions are decomposition outputs, not independent physiological measurements. Fixed clipping protects exponentiation only. No labels or fitted outputs used. No T3 single-estate features. 7220x273, zero duplicates/NaNs/nonfinite. Larger windows can cross80m blocks and require coarse/buffer controls. Reproduce python extract.py with rasterio,scipy,pandas,numpy; runtime uses table only.
''')
