"""Recent 2026 within-year disease-progression optical covariates."""
import os,time,concurrent.futures,json
from pathlib import Path
import numpy as np,pandas as pd,ee
OUT=Path(__file__).parent;RAW=Path('/app/report/provenance/recent_optical');RAW.mkdir(parents=True,exist_ok=True)
D=pd.concat([pd.read_csv('/app/data/L_labelled.csv',usecols=['estate','Long','Lat']),pd.read_csv('/app/data/unlabelled.csv',usecols=['estate','Long','Lat'])],ignore_index=True)
ee.Initialize(ee.ServiceAccountCredentials(None,os.environ['GOOGLE_APPLICATION_CREDENTIALS']),project=os.environ['GCP_PROJECT'])
NAMES=['NDVI','NDRE','NDMI','NBR','PSRI','EVI2','NIRv','CIred','MTCI','GRVI']
WINDOWS={'early':('2026-04-15','2026-07-15'),'late':('2026-08-15','2026-11-15'),'latest':('2026-09-15','2026-11-25')}
def image(roi,start,end):
 cs=ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');col=ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(roi).filterDate(start,end).filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE',85)).linkCollection(cs,['cs_cdf'])
 def prep(im):
  scl=im.select('SCL');im=im.updateMask(scl.gte(4).And(scl.lte(7)))
  def b(n):return im.select(n).divide(10000)
  B,G,R,N,E1,E2,E3,NA,S1,S2=[b(n) for n in ['B2','B3','B4','B8','B5','B6','B7','B8A','B11','B12']]
  def ratio(a,b):return a.divide(b.max(.01))
  def nd(a,b):return a.subtract(b).divide(a.add(b).max(.01))
  ndvi=nd(N,R);imgs=[ndvi,nd(NA,E1),nd(N,S1),nd(N,S2),ratio(R.subtract(B),E2),N.subtract(R).multiply(2.5).divide(N.add(R.multiply(2.4)).add(1)),N.multiply(ndvi),ratio(E3,E1).subtract(1),ratio(E2.subtract(E1),E1.subtract(R)).clamp(-2,10),nd(G,R)]
  return ee.Image.cat(imgs).rename(NAMES).addBands(im.select('cs_cdf'))
 all=col.map(prep);q=all.map(lambda im:im.updateMask(im.select('cs_cdf').gte(.65))).select(NAMES)
 med=q.median().unmask(all.select(NAMES).median()).setDefaultProjection('EPSG:32648',None,10)
 high=q.reduce(ee.Reducer.percentile([75])).rename(NAMES).unmask(med).setDefaultProjection('EPSG:32648',None,10)
 contrast=med.subtract(med.focalMean(40,'circle','meters'));std=med.reduceNeighborhood(ee.Reducer.stdDev(),ee.Kernel.circle(20,'meters'))
 count=q.select('NDVI').count().unmask(0).rename('nobs');return med.rename(['p_'+n for n in NAMES]).addBands(contrast.rename(['c_'+n for n in NAMES])).addBands(high.rename(['p75_'+n for n in NAMES])).addBands(std.rename(['sd_'+n for n in NAMES])).addBands(count).toFloat()
def run(job):
 estate,g,tag=job;p=RAW/f'{estate}_{tag}.parquet'
 if p.exists():return pd.read_parquet(p)
 roi=ee.Geometry.Rectangle([g.Long.min()-.001,g.Lat.min()-.001,g.Long.max()+.001,g.Lat.max()+.001]);im=image(roi,*WINDOWS[tag]);rows=[]
 for k in range(0,len(g),400):
  sub=g.iloc[k:k+400];fc=ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.Long),float(r.Lat)]),{'seq':int(i)}) for i,r in sub.iterrows()])
  for attempt in range(4):
   try:fs=im.reduceRegions(collection=fc,reducer=ee.Reducer.mean(),scale=10,crs='EPSG:32648',tileScale=4).getInfo()['features'];break
   except Exception as ex:
    print(estate,tag,'retry',attempt,type(ex).__name__,str(ex)[:150],flush=True)
    if attempt==3:raise
    time.sleep(2)
  for f in fs:
   v=f['properties'];i=v.pop('seq');r=D.loc[i].to_dict();r.update({tag+'_'+n:value for n,value in v.items()});rows.append(r)
  print(estate,tag,k,'ok',flush=True)
 t=pd.DataFrame(rows);t.to_parquet(p,index=False);return t
if __name__=='__main__':
 jobs=[(e,g,tag) for e,g in D.groupby('estate',sort=False) for tag in WINDOWS];parts=list(concurrent.futures.ThreadPoolExecutor(3).map(run,jobs));out=D.copy()
 for tag in WINDOWS:
  t=pd.concat([v for v in parts if f'{tag}_p_NDVI' in v]);out=out.merge(t,on=['estate','Long','Lat'],how='left',validate='one_to_one')
 for tag in ['late','latest']:
  for col in [c for c in out if c.startswith(tag+'_') and not c.endswith('nobs')]:out['change_'+col]=out[col]-out['early_'+col[len(tag)+1:]]
 assert len(out)==7220 and not out.duplicated(['estate','Long','Lat']).any() and not out.isna().any().any();out.to_parquet(OUT/'features.parquet',index=False);print('DONE',out.shape,flush=True)
