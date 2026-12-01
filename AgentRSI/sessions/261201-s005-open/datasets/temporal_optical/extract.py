"""Label-free matched-season, multi-year Sentinel-2 trajectory extraction.
Credentials remain in the host secret mount; no credentials are copied.
"""
import os,time,json,hashlib,concurrent.futures
from pathlib import Path
import ee,numpy as np,pandas as pd,requests,rasterio
from rasterio.warp import transform
OUT=Path(__file__).parent;RAW=Path('/app/report/provenance/temporal_optical');RAW.mkdir(parents=True,exist_ok=True)
D=pd.concat([pd.read_csv('/app/data/L_labelled.csv').drop(columns='label'),pd.read_csv('/app/data/unlabelled.csv')],ignore_index=True)[['estate','Long','Lat']]
NAMES=['NDVI','NDRE','NDMI','NBR','PSRI','EVI2','NIRv']
ee.Initialize(ee.ServiceAccountCredentials(None,os.environ['GOOGLE_APPLICATION_CREDENTIALS']),project=os.environ['GCP_PROJECT'])
def make(roi,start,end):
 cs=ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
 raw=ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(roi).filterDate(start,end).filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE',85)).linkCollection(cs,['cs_cdf'])
 def prep(im):
  s=im.select('SCL');mask=s.gte(4).And(s.lte(7));im=im.updateMask(mask)
  def ix(a,b):return im.select(a).subtract(im.select(b)).divide(im.select(a).add(im.select(b)).add(1e-6))
  r=im.select('B4').divide(10000);n=im.select('B8').divide(10000)
  out=ee.Image.cat([ix('B8','B4').rename('NDVI'),ix('B8A','B5').rename('NDRE'),ix('B8','B11').rename('NDMI'),ix('B8','B12').rename('NBR'),im.select('B4').subtract(im.select('B2')).divide(im.select('B6').add(1e-6)).rename('PSRI'),n.subtract(r).multiply(2.5).divide(n.add(r.multiply(2.4)).add(1)).rename('EVI2'),n.multiply(ix('B8','B4')).rename('NIRv')])
  return out.addBands(im.select('cs_cdf'))
 col=raw.map(prep);quality=col.map(lambda im:im.updateMask(im.select('cs_cdf').gte(.65))).select(NAMES)
 med=quality.median().unmask(col.select(NAMES).median()).setDefaultProjection('EPSG:32648',None,10)
 bg=med.focalMean(40,'circle','meters')
 return med.rename(['p_'+n for n in NAMES]).addBands(med.subtract(bg).rename(['c_'+n for n in NAMES])).addBands(quality.select('NDVI').count().unmask(0).rename('nobs')).toFloat()
def run(job):
 e,g,tag,start,end=job;p=RAW/f'{e}_{tag}.parquet'
 if p.exists():return pd.read_parquet(p)
 roi=ee.Geometry.Rectangle([g.Long.min()-.0008,g.Lat.min()-.0008,g.Long.max()+.0008,g.Lat.max()+.0008]);im=make(roi,start,end)
 rows=[]
 for off in range(0,len(g),400):
  sub=g.iloc[off:off+400];fc=ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.Long),float(r.Lat)]),{'seq':int(i)}) for i,r in sub.iterrows()])
  for attempt in range(5):
   try:
    got=im.reduceRegions(collection=fc,reducer=ee.Reducer.mean(),scale=10,crs='EPSG:32648',tileScale=4).getInfo()['features'];break
   except Exception as ex:
    print(e,tag,'retry',attempt,type(ex).__name__,str(ex)[:120],flush=True)
    if attempt==4:raise
    time.sleep(3)
  for f in got:
   z=f['properties'];idx=z.pop('seq');row=D.loc[idx].to_dict();row.update({f'{tag}_{k}':v for k,v in z.items()});rows.append(row)
  print(e,tag,off,'ok',flush=True)
 result=pd.DataFrame(rows);assert len(result)==len(g) and not result.isna().any().any(),(e,tag,result.isna().sum().to_dict())
 result.to_parquet(p,index=False);return result
if __name__=='__main__':
 jobs=[]
 for e,g in D.groupby('estate',sort=False):
  for year in range(2020,2027):jobs.append((e,g,f'y{year}',f'{year}-04-15',f'{year}-08-15'))
  for year in [2021,2023,2025]:
   jobs.append((e,g,f'w{year}',f'{year-1}-10-01',f'{year}-03-31'))
 parts=list(concurrent.futures.ThreadPoolExecutor(3).map(run,jobs));result=D.copy()
 for tag in sorted(set(j[2] for j in jobs)):
  a=pd.concat([p for p in parts if any(c.startswith(tag+'_') for c in p)],ignore_index=True)
  result=result.merge(a,on=['estate','Long','Lat'],how='left',validate='one_to_one')
 assert len(result)==7220 and not result.isna().any().any() and not result.duplicated(['estate','Long','Lat']).any()
 result.to_parquet(OUT/'features.parquet',index=False)
 (RAW/'hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in RAW.glob('*.parquet')},indent=2))
 print('DONE',result.shape,flush=True)
