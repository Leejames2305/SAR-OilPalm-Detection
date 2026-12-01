"""Point-only monthly S2 SR for a frozen Presto encoder. No labels used."""
import os,time,concurrent.futures,json
from pathlib import Path
import ee,numpy as np,pandas as pd
RAW=Path('/app/report/provenance/monthly_s2');RAW.mkdir(parents=True,exist_ok=True)
OUT=Path('/app/datasets/monthly_s2');OUT.mkdir(exist_ok=True)
D=pd.concat([pd.read_csv('/app/data/L_labelled.csv').drop(columns='label'),pd.read_csv('/app/data/unlabelled.csv')],ignore_index=True)[['estate','Long','Lat']]
BANDS=['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12']
DATES=pd.date_range('2024-10-01','2026-10-01',freq='MS')
ee.Initialize(ee.ServiceAccountCredentials(None,os.environ['GOOGLE_APPLICATION_CREDENTIALS']),project=os.environ['GCP_PROJECT'])
def run(job):
 e,g,k=job;p=RAW/f'{e}_{k:02d}.parquet'
 if p.exists():return pd.read_parquet(p)
 roi=ee.Geometry.Rectangle([g.Long.min()-.001,g.Lat.min()-.001,g.Long.max()+.001,g.Lat.max()+.001]);cs=ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
 raw=ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(roi).filterDate(str((DATES[k]-pd.Timedelta(days=45)).date()),str((DATES[k+4]+pd.Timedelta(days=45)).date())).linkCollection(cs,['cs_cdf'])
 def prep(im):
  scl=im.select('SCL');return im.updateMask(scl.gte(4).And(scl.lte(7)))
 raw=raw.map(prep);pieces=[]
 for j in range(k,k+4):
  a,b=str(DATES[j].date()),str(DATES[j+1].date());col=raw.filterDate(a,b)
  q=col.map(lambda im:im.updateMask(im.select('cs_cdf').gte(.65)))
  med=q.select(BANDS).median().unmask(col.select(BANDS).median()).unmask(raw.filterDate(str((DATES[j]-pd.Timedelta(days=45)).date()),str((DATES[j+1]+pd.Timedelta(days=45)).date())).select(BANDS).median())
  pieces.append(med.divide(10000).rename([f'm{j:02d}_{n}' for n in BANDS]));pieces.append(q.select('B4').count().unmask(0).rename(f'm{j:02d}_nobs'))
 im=ee.Image.cat(pieces).toFloat();rows=[]
 for off in range(0,len(g),400):
  sub=g.iloc[off:off+400];fc=ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.Long),float(r.Lat)]),{'seq':int(i)}) for i,r in sub.iterrows()])
  for attempt in range(5):
   try:got=im.reduceRegions(collection=fc,reducer=ee.Reducer.mean(),scale=10,crs='EPSG:32648',tileScale=4).getInfo()['features'];break
   except Exception as ex:
    print(e,k,'retry',attempt,type(ex).__name__,str(ex)[:150],flush=True)
    if attempt==4:raise
    time.sleep(3)
  for f in got:
   z=f['properties'];i=z.pop('seq');rows.append(dict(**D.loc[i].to_dict(),**z))
  print(e,k,off,'ok',flush=True)
 a=pd.DataFrame(rows)
 for j in range(k,k+4):
  for n in BANDS+['nobs']:
   if f'm{j:02d}_{n}' not in a:a[f'm{j:02d}_{n}']=np.nan
 a.to_parquet(p,index=False);return a
if __name__=='__main__':
 jobs=[(e,g,k) for e,g in D.groupby('estate',sort=False) for k in range(0,24,4)]
 parts=list(concurrent.futures.ThreadPoolExecutor(3).map(run,jobs));out=D.copy()
 for k in range(0,24,4):
  a=pd.concat([r for r in parts if f'm{k:02d}_B2' in r],ignore_index=True);out=out.merge(a,on=['estate','Long','Lat'],how='left',validate='one_to_one')
 missing={c:int(out[c].isna().sum()) for c in out if out[c].isna().any()};(RAW/'missing_before_imputation.json').write_text(json.dumps(missing,indent=2))
 for band in BANDS:
  cols=[f'm{j:02d}_{band}' for j in range(24)];a=out[cols].T.interpolate(limit_direction='both').T
  for c in cols:
   for e,g in out.groupby('estate'):a.loc[g.index,c]=a.loc[g.index,c].fillna(a.loc[g.index,c].median())
  out[cols]=a
 for j in range(24):out[f'm{j:02d}_nobs']=out[f'm{j:02d}_nobs'].fillna(0)
 assert len(out)==7220 and not out.isna().any().any();out.to_parquet(OUT/'features.parquet',index=False)
 (OUT/'extract.py').write_text(Path(__file__).read_text());print('DONE',out.shape,flush=True)
