"""Multi-period Sentinel1 GRD microwave covariates; label-free extraction."""
import os,time,concurrent.futures
from pathlib import Path
import numpy as np,pandas as pd,ee
OUT=Path(__file__).parent;RAW=Path('/app/report/provenance/sentinel1');RAW.mkdir(parents=True,exist_ok=True)
D=pd.concat([pd.read_csv('/app/data/L_labelled.csv',usecols=['estate','Long','Lat']),pd.read_csv('/app/data/unlabelled.csv',usecols=['estate','Long','Lat'])],ignore_index=True)
ee.Initialize(ee.ServiceAccountCredentials(None,os.environ['GOOGLE_APPLICATION_CREDENTIALS']),project=os.environ['GCP_PROJECT'])
WINDOWS={'early':('04-15','07-15'),'late':('08-15','11-15')}
NAMES=['VV','VH','ratio','rvi','span']
def image(roi,year,tag,orbit):
 start,end=WINDOWS[tag];col=ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(roi).filterDate(f'{year}-{start}',f'{year}-{end}').filter(ee.Filter.eq('instrumentMode','IW')).filter(ee.Filter.listContains('transmitterReceiverPolarisation','VV')).filter(ee.Filter.listContains('transmitterReceiverPolarisation','VH')).filter(ee.Filter.eq('orbitProperties_pass',orbit))
 count=col.size().getInfo();print(year,tag,orbit,'SCENES',count,flush=True)
 if not count:raise ValueError('No S1 scenes')
 def prep(im):
  vv=im.select('VV');vh=im.select('VH');mask=vv.gt(-35).And(vh.gt(-40)).And(im.select('angle').gt(30)).And(im.select('angle').lt(46));v=ee.Image.constant(10).pow(vv.divide(10));h=ee.Image.constant(10).pow(vh.divide(10));rvi=h.multiply(4).divide(v.add(h));span=v.add(h).log10().multiply(10)
  return vv.addBands(vh).addBands(vh.subtract(vv).rename('ratio')).addBands(rvi.rename('rvi')).addBands(span.rename('span')).updateMask(mask)
 col=col.map(prep);med=col.median().setDefaultProjection('EPSG:32648',None,10);sd=col.reduce(ee.Reducer.stdDev()).rename(NAMES).setDefaultProjection('EPSG:32648',None,10)
 return med.rename(['p_'+n for n in NAMES]).addBands(med.subtract(med.focalMean(40,'circle','meters')).rename(['c_'+n for n in NAMES])).addBands(sd.rename(['sd_'+n for n in NAMES])).addBands(col.select('VV').count().rename('nobs')).toFloat()
def run(job):
 estate,g,year,tag,orbit=job;name=f'{year}_{tag}_{orbit[0]}';p=RAW/f'{estate}_{name}.parquet'
 if p.exists():return pd.read_parquet(p)
 roi=ee.Geometry.Rectangle([g.Long.min()-.001,g.Lat.min()-.001,g.Long.max()+.001,g.Lat.max()+.001]);im=image(roi,year,tag,orbit);rows=[]
 for k in range(0,len(g),400):
  sub=g.iloc[k:k+400];fc=ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.Long),float(r.Lat)]),{'seq':int(i)}) for i,r in sub.iterrows()])
  for attempt in range(4):
   try:fs=im.reduceRegions(collection=fc,reducer=ee.Reducer.mean(),scale=10,crs='EPSG:32648',tileScale=4).getInfo()['features'];break
   except Exception as ex:
    print(estate,name,'retry',attempt,type(ex).__name__,str(ex)[:150],flush=True)
    if attempt==3:raise
    time.sleep(2)
  for f in fs:
   v=f['properties'];i=v.pop('seq');r=D.loc[i].to_dict();r.update({name+'_'+n:value for n,value in v.items()});rows.append(r)
  print(estate,name,k,'ok',flush=True)
 t=pd.DataFrame(rows);t.to_parquet(p,index=False);return t
if __name__=='__main__':
 jobs=[(e,g,y,t,o) for e,g in D.groupby('estate',sort=False) for y in [2025,2026] for t in WINDOWS for o in ['ASCENDING','DESCENDING']];parts=list(concurrent.futures.ThreadPoolExecutor(3).map(run,jobs));out=D.copy()
 for y in [2025,2026]:
  for t in WINDOWS:
   for o in ['A','D']:
    tag=f'{y}_{t}_{o}';v=pd.concat([v for v in parts if tag+'_p_VV' in v]);out=out.merge(v,on=['estate','Long','Lat'],how='left',validate='one_to_one')
 extra={}
 for o in ['A','D']:
  for m in ['p','c','sd']:
   for n in NAMES:
    extra[f'season_{o}_{m}_{n}']=out[f'2026_late_{o}_{m}_{n}']-out[f'2026_early_{o}_{m}_{n}']
    for t in WINDOWS:extra[f'annual_{t}_{o}_{m}_{n}']=out[f'2026_{t}_{o}_{m}_{n}']-out[f'2025_{t}_{o}_{m}_{n}']
 out=pd.concat([out,pd.DataFrame(extra)],axis=1);assert len(out)==7220 and not out.duplicated(['estate','Long','Lat']).any() and not out.isna().any().any();out.to_parquet(OUT/'features.parquet',index=False);print('DONE',out.shape,flush=True)
