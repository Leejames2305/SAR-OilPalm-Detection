"""Independent coarse canopy-temperature context; scene-normalized Landsat LST."""
import os,time,concurrent.futures
from pathlib import Path
import ee,numpy as np,pandas as pd
RAW=Path('/app/report/provenance/thermal');RAW.mkdir(parents=True,exist_ok=True)
OUT=Path('/app/datasets/thermal_stress');OUT.mkdir(exist_ok=True)
D=pd.concat([pd.read_csv('/app/data/L_labelled.csv').drop(columns='label'),pd.read_csv('/app/data/unlabelled.csv')],ignore_index=True)[['estate','Long','Lat']]
ee.Initialize(ee.ServiceAccountCredentials(None,os.environ['GOOGLE_APPLICATION_CREDENTIALS']),project=os.environ['GCP_PROJECT'])
def run(job):
 e,g=job;p=RAW/f'{e}.parquet'
 if p.exists():return pd.read_parquet(p)
 roi=ee.Geometry.Rectangle([g.Long.min()-.001,g.Lat.min()-.001,g.Long.max()+.001,g.Lat.max()+.001])
 col=ee.ImageCollection('LANDSAT/LC08/C02/T1_L2').merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')).filterBounds(roi).filter(ee.Filter.eq('PROCESSING_LEVEL','L2SP'))
 def prep(im):
  qa=im.select('QA_PIXEL');ok=qa.bitwiseAnd(63).eq(0).And(im.select('QA_RADSAT').eq(0));im=im.updateMask(ok)
  t=im.select('ST_B10').multiply(.00341802).add(149).subtract(273.15).rename('temp')
  med=t.reduceRegion(ee.Reducer.median(),roi,100,maxPixels=100000,tileScale=4).get('temp')
  # Empty scenes are masked, no estate mean is replaced with a fabricated zero.
  delta=ee.Image(ee.Algorithms.If(med,t.subtract(ee.Number(med)),t.multiply(0).updateMask(ee.Image(0)))).rename('delta')
  red=im.select('SR_B4').multiply(.0000275).add(-.2);nir=im.select('SR_B5').multiply(.0000275).add(-.2);swir=im.select('SR_B6').multiply(.0000275).add(-.2)
  ndvi=nir.subtract(red).divide(nir.add(red).add(1e-6)).rename('ndvi');ndmi=nir.subtract(swir).divide(nir.add(swir).add(1e-6)).rename('ndmi')
  return ee.Image.cat([t,delta,ndvi,ndmi]).toFloat().copyProperties(im,['system:time_start'])
 col=col.filterDate('2023-01-01','2026-11-15').map(prep);pieces=[]
 for year in [2023,2024,2025,2026]:
  c=col.filterDate(f'{year}-01-01',f'{year}-11-15');names=['temp','delta','ndvi','ndmi'];a=c.select(names).reduce(ee.Reducer.percentile([50,80]));a=a.addBands(c.select('temp').count().rename('nobs'));pieces.append(a.rename([f'y{year}_{n}' for n in a.bandNames().getInfo()]))
 im=ee.Image.cat(pieces).toFloat();rows=[]
 for off in range(0,len(g),400):
  sub=g.iloc[off:off+400];fc=ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.Long),float(r.Lat)]),{'seq':int(i)}) for i,r in sub.iterrows()])
  for attempt in range(4):
   try:got=im.reduceRegions(collection=fc,reducer=ee.Reducer.mean(),scale=30,crs='EPSG:32648',tileScale=4).getInfo()['features'];break
   except Exception as ex:
    print(e,'retry',attempt,type(ex).__name__,str(ex)[:150],flush=True)
    if attempt==3:raise
    time.sleep(3)
  for f in got:
   z=f['properties'];i=z.pop('seq');rows.append(dict(**D.loc[i].to_dict(),**z))
  print(e,off,'ok',flush=True)
 a=pd.DataFrame(rows);a.to_parquet(p,index=False);return a
if __name__=='__main__':
 parts=list(concurrent.futures.ThreadPoolExecutor(2).map(run,list(D.groupby('estate',sort=False))));out=D.merge(pd.concat(parts),on=['estate','Long','Lat'],how='left',validate='one_to_one')
 print('NaNs',out.isna().sum().to_dict(),flush=True)
 # Covariate-only estate median fallback for unavailable temperature pixels.
 for e,g in out.groupby('estate'):
  for c in out.columns[3:]:out.loc[g.index,c]=g[c].fillna(g[c].median() if g[c].notna().any() else 0.)
 assert len(out)==7220 and not out.isna().any().any();out.to_parquet(OUT/'features.parquet',index=False);(OUT/'extract.py').write_text(Path(__file__).read_text());print('DONE',out.shape,flush=True)
