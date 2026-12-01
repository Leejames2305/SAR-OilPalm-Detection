"""Matched-year pigment and red-edge shape, normalized on common20m grid."""
import os,time,concurrent.futures,json
from pathlib import Path
import numpy as np,pandas as pd,ee
OUT=Path(__file__).parent;RAW=Path('/app/report/provenance/pigment');RAW.mkdir(parents=True,exist_ok=True)
D=pd.concat([pd.read_csv('/app/data/L_labelled.csv',usecols=['estate','Long','Lat']),pd.read_csv('/app/data/unlabelled.csv',usecols=['estate','Long','Lat'])],ignore_index=True)
ee.Initialize(ee.ServiceAccountCredentials(None,os.environ['GOOGLE_APPLICATION_CREDENTIALS']),project=os.environ['GCP_PROJECT'])
NAMES=['CIred','CIgreen','MTCI','REIP','SIPI','PSRI','MCARI','TCARI','OSAVI','NDRE5','NDRE6','NDRE7','rededge_slope','swir_ratio','blue_red','green_red']
def image(roi,year):
 cs=ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');col=ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(roi).filterDate(f'{year}-04-15',f'{year}-08-15').filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE',85)).linkCollection(cs,['cs_cdf'])
 def prep(im):
  scl=im.select('SCL');mask=scl.gte(4).And(scl.lte(7));im=im.updateMask(mask)
  # Average10m to20m grid before combining with native20m red-edge/SWIR bands.
  def b(n):
   v=im.select(n).divide(10000)
   if n in ['B2','B3','B4','B8']:v=v.reduceResolution(ee.Reducer.mean(),maxPixels=64).reproject('EPSG:32648',None,20)
   else:v=v.resample('bilinear').reproject('EPSG:32648',None,20)
   return v
  B,G,R,N,E1,E2,E3,NA,S1,S2=[b(n) for n in ['B2','B3','B4','B8','B5','B6','B7','B8A','B11','B12']]
  def ratio(a,b,eps=.01):return a.divide(b.max(eps))
  def nd(a,b):return a.subtract(b).divide(a.add(b).max(.01))
  mtci=ratio(E2.subtract(E1),E1.subtract(R)).clamp(-2,10)
  reip=ratio(R.add(E3).multiply(.5).subtract(E1),E2.subtract(E1)).clamp(-1,3)
  sipi=ratio(N.subtract(B),N.subtract(R)).clamp(-2,5)
  psri=ratio(R.subtract(B),E2).clamp(-2,5)
  mcari=E1.subtract(R).subtract(E1.subtract(G).multiply(.2)).multiply(ratio(E1,R))
  tcari=E1.subtract(R).subtract(E1.subtract(G).multiply(.2).multiply(ratio(E1,R))).multiply(3)
  osavi=N.subtract(R).multiply(1.16).divide(N.add(R).add(.16))
  imgs=[ratio(E3,E1).subtract(1),ratio(N,G).subtract(1),mtci,reip,sipi,psri,mcari,tcari,osavi,nd(NA,E1),nd(NA,E2),nd(NA,E3),E3.subtract(E1),nd(S1,S2),ratio(B,R),ratio(G,R)]
  return ee.Image.cat(imgs).rename(NAMES).addBands(im.select('cs_cdf').resample('bilinear').reproject('EPSG:32648',None,20))
 all=col.map(prep);q=all.map(lambda im:im.updateMask(im.select('cs_cdf').gte(.65))).select(NAMES)
 med=q.median().unmask(all.select(NAMES).median()).setDefaultProjection('EPSG:32648',None,20)
 iqr=q.reduce(ee.Reducer.percentile([25,75]));iqr=ee.Image.cat([iqr.select(n+'_p75').subtract(iqr.select(n+'_p25')).rename(n) for n in NAMES]).unmask(0).setDefaultProjection('EPSG:32648',None,20)
 contrast=med.subtract(med.focalMean(40,'circle','meters'))
 return med.rename(['p_'+n for n in NAMES]).addBands(contrast.rename(['c_'+n for n in NAMES])).addBands(iqr.rename(['iqr_'+n for n in NAMES])).toFloat()
def run(job):
 estate,g,year=job;p=RAW/f'{estate}_{year}.parquet'
 if p.exists():return pd.read_parquet(p)
 roi=ee.Geometry.Rectangle([g.Long.min()-.001,g.Lat.min()-.001,g.Long.max()+.001,g.Lat.max()+.001]);im=image(roi,year);rows=[]
 for k in range(0,len(g),400):
  sub=g.iloc[k:k+400];fc=ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.Long),float(r.Lat)]),{'seq':int(i)}) for i,r in sub.iterrows()])
  for attempt in range(4):
   try:fs=im.reduceRegions(collection=fc,reducer=ee.Reducer.mean(),scale=20,crs='EPSG:32648',tileScale=4).getInfo()['features'];break
   except Exception as ex:
    print(estate,year,'retry',attempt,type(ex).__name__,str(ex)[:150],flush=True)
    if attempt==3:raise
    time.sleep(2)
  for f in fs:
   v=f['properties'];i=v.pop('seq');r=D.loc[i].to_dict();r.update({f'y{year}_'+n:value for n,value in v.items()});rows.append(r)
  print(estate,year,k,'ok',flush=True)
 t=pd.DataFrame(rows);t.to_parquet(p,index=False);return t
if __name__=='__main__':
 jobs=[(e,g,year) for e,g in D.groupby('estate',sort=False) for year in [2025,2026]];parts=list(concurrent.futures.ThreadPoolExecutor(3).map(run,jobs));out=D.copy()
 for year in [2025,2026]:
  t=pd.concat([v for v in parts if f'y{year}_p_CIred' in v]);out=out.merge(t,on=['estate','Long','Lat'],how='left',validate='one_to_one')
 for col in [c for c in out if c.startswith('y2026_')]:out['change_'+col[6:]]=out[col]-out['y2025_'+col[6:]]
 assert len(out)==7220 and not out.duplicated(['estate','Long','Lat']).any() and not out.isna().any().any();out.to_parquet(OUT/'features.parquet',index=False);print('DONE',out.shape,flush=True)
