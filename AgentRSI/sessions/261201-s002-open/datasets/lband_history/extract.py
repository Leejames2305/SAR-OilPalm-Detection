"""Historical 25m ALOS-2 annual mosaic canopy structure (not per-crown resolution)."""
import os,time,concurrent.futures
from pathlib import Path
import ee,numpy as np,pandas as pd
OUT=Path(__file__).parent;RAW=Path('/app/report/provenance/lband_history');RAW.mkdir(exist_ok=True)
D=pd.concat([pd.read_csv('/app/data/L_labelled.csv').drop(columns='label'),pd.read_csv('/app/data/unlabelled.csv')],ignore_index=True)[['estate','Long','Lat']]
ee.Initialize(ee.ServiceAccountCredentials(None,os.environ['GOOGLE_APPLICATION_CREDENTIALS']),project=os.environ['GCP_PROJECT'])
def run(job):
 e,g,yr=job;p=RAW/f'{e}_{yr}.parquet'
 if p.exists():return pd.read_parquet(p)
 roi=ee.Geometry.Rectangle([g.Long.min()-.001,g.Lat.min()-.001,g.Long.max()+.001,g.Lat.max()+.001]);im=ee.ImageCollection('JAXA/ALOS/PALSAR/YEARLY/SAR_EPOCH').filterBounds(roi).filterDate(f'{yr}-01-01',f'{yr+1}-01-01').mosaic().setDefaultProjection('EPSG:32648',None,25)
 raw=im.select(['HH','HV']);good=im.select('qa').eq(255).And(raw.reduce(ee.Reducer.min()).gt(0));db=raw.updateMask(good).log10().multiply(20).subtract(83)
 # JAXA calibration is gamma0=DN^2 *10^(-8.3), distinct from native SAR sigma0.
 bg=db.focalMean(40,'circle','meters');out=db.rename(['p_HH','p_HV']).addBands(db.subtract(bg).rename(['c_HH','c_HV'])).addBands(good.rename('valid')).toFloat()
 rows=[]
 for off in range(0,len(g),500):
  sub=g.iloc[off:off+500];fc=ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.Long),float(r.Lat)]),{'seq':int(i)}) for i,r in sub.iterrows()]);got=out.reduceRegions(collection=fc,reducer=ee.Reducer.mean(),scale=25,crs='EPSG:32648',tileScale=4).getInfo()['features']
  for f in got:
   z=f['properties'];idx=z.pop('seq');r=D.loc[idx].to_dict();r.update({f'y{yr}_{k}':v for k,v in z.items()});rows.append(r)
 r=pd.DataFrame(rows);print(e,yr,'NaNs',r.isna().sum().sum(),flush=True)
 cols=[c for c in r if c not in ['estate','Long','Lat']];r[cols]=r[cols].fillna(r[cols].median());assert not r.isna().any().any();r.to_parquet(p,index=False);return r
if __name__=='__main__':
 jobs=[(e,g,y) for e,g in D.groupby('estate',sort=False) for y in [2020,2022,2024]];parts=list(concurrent.futures.ThreadPoolExecutor(3).map(run,jobs));out=D.copy()
 for y in [2020,2022,2024]:
  a=pd.concat([p for p in parts if f'y{y}_p_HH' in p],ignore_index=True);out=out.merge(a,on=['estate','Long','Lat'],how='left',validate='one_to_one')
 assert len(out)==7220 and not out.isna().any().any();out.to_parquet(OUT/'features.parquet',index=False);print('DONE',out.shape,flush=True)
