"""Label-free 7x7 native10m Sentinel-2 MS chips, maximum footprint70m.
SR use rather than model's L1C pretraining is documented domain shift.
"""
import os,json,time,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,ee
ROOT=Path('/app'); RAW=ROOT/'report/provenance/satlas_tci';RAW.mkdir(parents=True,exist_ok=True)
D=pd.concat([pd.read_csv(ROOT/'data/L_labelled.csv').drop(columns='label'),pd.read_csv(ROOT/'data/unlabelled.csv')],ignore_index=True)[['estate','Long','Lat']]
BANDS=['TCI_R','TCI_G','TCI_B','B5','B6','B7','B8','B11','B12']
ee.Initialize(ee.ServiceAccountCredentials(None,os.environ['GOOGLE_APPLICATION_CREDENTIALS']),project=os.environ['GCP_PROJECT'])

def run(job):
 e,g,year=job;dest=RAW/f'{e}_{year}.npz'
 if dest.exists():return
 roi=ee.Geometry.Rectangle([float(g.Long.min()-.001),float(g.Lat.min()-.001),float(g.Long.max()+.001),float(g.Lat.max()+.001)])
 cs=ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED')
 def prep(im):
  s=im.select('SCL');return im.updateMask(s.gte(4).And(s.lte(7))).select(BANDS+['cs_cdf'])
 raw=ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(roi).filterDate(f'{year}-04-15',f'{year}-08-15').filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE',85)).linkCollection(cs,['cs_cdf']).map(prep)
 clear=raw.map(lambda im:im.updateMask(im.select('cs_cdf').gte(.65))).select(BANDS)
 im=clear.median().unmask(raw.select(BANDS).median()).setDefaultProjection('EPSG:32648',None,10).toFloat()
 # Final estate-band median fallback uses covariates only and is never label-fitted.
 med=im.reduceRegion(ee.Reducer.median(),roi,10,maxPixels=1000000).getInfo();fill=ee.Image.constant([med[b] for b in BANDS]).rename(BANDS)
 im=im.unmask(fill).neighborhoodToArray(ee.Kernel.square(3,'pixels'))
 arrays=[];idx=[]
 for off in range(0,len(g),150):
  p=RAW/f'{e}_{year}_{off}.npz'
  if p.exists():
   z=np.load(p);arrays.extend(z['chips']);idx.extend(z['idx']);continue
  sub=g.iloc[off:off+150];fc=ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.Long),float(r.Lat)]),{'seq':int(i)}) for i,r in sub.iterrows()])
  for attempt in range(4):
   try:
    rows=im.sampleRegions(collection=fc,properties=['seq'],scale=10,projection='EPSG:32648',tileScale=4,geometries=False).getInfo()['features'];break
   except Exception as ex:
    if attempt==3:raise
    print(e,year,off,'retry',type(ex).__name__,str(ex)[:100],flush=True);time.sleep(2)
  a=[];ii=[]
  for row in rows:
   props=row['properties'];a.append([props[b] for b in BANDS]);ii.append(props['seq'])
  a=np.asarray(a,np.float32);ii=np.asarray(ii);assert a.shape==(len(sub),9,7,7) and np.isfinite(a).all(),a.shape
  np.savez_compressed(p,chips=a,idx=ii);arrays.extend(a);idx.extend(ii);print(e,year,off,flush=True)
 np.savez_compressed(dest,chips=np.asarray(arrays),idx=np.asarray(idx))
if __name__=='__main__':
 jobs=[(e,g,y) for e,g in D.groupby('estate',sort=False) for y in [2025,2026]]
 with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(run,jobs))
 chips=np.zeros((len(D),2,9,7,7),np.float32)
 for e,g,y in jobs:
  z=np.load(RAW/f'{e}_{y}.npz');chips[z['idx'],y-2025]=z['chips']
 assert (chips>0).all() and np.isfinite(chips).all()
 stage=Path('/run/agentrsi/colab-io/in');stage.mkdir(exist_ok=True,parents=True);np.savez_compressed(stage/'satlas_tci_chips.npz',chips=chips)
 D.to_parquet(RAW/'keys.parquet',index=False)
 (RAW/'input_hash.json').write_text(json.dumps({'sha256':hashlib.sha256((stage/'satlas_tci_chips.npz').read_bytes()).hexdigest(),'shape':list(chips.shape),'bands':BANDS},indent=2))
 print('COMPLETE',chips.shape,flush=True)
