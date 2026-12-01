"""Label-free matched April-August ascending C-band structure trajectories."""
import os,time,concurrent.futures
from pathlib import Path
import ee,numpy as np,pandas as pd
OUT=Path(__file__).parent;RAW=Path('/app/report/provenance/s1_history');RAW.mkdir(exist_ok=True)
D=pd.concat([pd.read_csv('/app/data/L_labelled.csv').drop(columns='label'),pd.read_csv('/app/data/unlabelled.csv')],ignore_index=True)[['estate','Long','Lat']]
ee.Initialize(ee.ServiceAccountCredentials(None,os.environ['GOOGLE_APPLICATION_CREDENTIALS']),project=os.environ['GCP_PROJECT'])
def run(job):
 e,g,yr=job;p=RAW/f'{e}_{yr}.parquet'
 if p.exists():return pd.read_parquet(p)
 roi=ee.Geometry.Rectangle([g.Long.min()-.001,g.Lat.min()-.001,g.Long.max()+.001,g.Lat.max()+.001])
 col=ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(roi).filterDate(f'{yr}-04-15',f'{yr}-08-15').filter(ee.Filter.eq('instrumentMode','IW')).filter(ee.Filter.eq('orbitProperties_pass','ASCENDING')).filter(ee.Filter.listContains('transmitterReceiverPolarisation','VH')).select(['VV','VH'])
 med=col.median().setDefaultProjection('EPSG:32648',None,10);med=med.addBands(med.select('VV').subtract(med.select('VH')).rename('ratio'))
 im=med.rename(['p_VV','p_VH','p_ratio']).addBands(med.subtract(med.focalMean(40,'circle','meters')).rename(['c_VV','c_VH','c_ratio'])).addBands(col.select('VV').count().rename('nobs')).toFloat()
 rows=[]
 for off in range(0,len(g),500):
  sub=g.iloc[off:off+500];fc=ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.Long),float(r.Lat)]),{'seq':int(i)}) for i,r in sub.iterrows()])
  for attempt in range(4):
   try:got=im.reduceRegions(collection=fc,reducer=ee.Reducer.mean(),scale=10,crs='EPSG:32648',tileScale=4).getInfo()['features'];break
   except Exception as ex:
    print(e,yr,'retry',attempt,str(ex)[:150],flush=True)
    if attempt==3:raise
    time.sleep(3)
  for f in got:
   z=f['properties'];idx=z.pop('seq');r=D.loc[idx].to_dict();r.update({f'y{yr}_{k}':v for k,v in z.items()});rows.append(r)
 print(e,yr,'ok',len(rows),flush=True);r=pd.DataFrame(rows);assert not r.isna().any().any();r.to_parquet(p,index=False);return r
if __name__=='__main__':
 jobs=[(e,g,y) for e,g in D.groupby('estate',sort=False) for y in range(2020,2027)];parts=list(concurrent.futures.ThreadPoolExecutor(3).map(run,jobs));out=D.copy()
 for y in range(2020,2027):
  a=pd.concat([p for p in parts if f'y{y}_p_VV' in p],ignore_index=True);out=out.merge(a,on=['estate','Long','Lat'],how='left',validate='one_to_one')
 assert len(out)==7220 and not out.isna().any().any();out.to_parquet(OUT/'features.parquet',index=False);print('DONE',out.shape,flush=True)
