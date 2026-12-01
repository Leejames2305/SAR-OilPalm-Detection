"""Label-free terrain and management-context probabilities; native supports retained."""
import os,json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import ee,numpy as np,pandas as pd
ROOT=Path('/app');OUT=ROOT/'datasets/environment';OUT.mkdir(exist_ok=True);RAW=ROOT/'report/provenance/environment';RAW.mkdir(parents=True,exist_ok=True)
D=pd.concat([pd.read_csv(ROOT/'data/L_labelled.csv').drop(columns='label'),pd.read_csv(ROOT/'data/unlabelled.csv')],ignore_index=True)[['estate','Long','Lat']]
ee.Initialize(ee.ServiceAccountCredentials(None,os.environ['GOOGLE_APPLICATION_CREDENTIALS']),project=os.environ['GCP_PROJECT'])
def run(e,g):
 p=RAW/(e+'.parquet')
 if p.exists():return pd.read_parquet(p)
 roi=ee.Geometry.Rectangle([float(g.Long.min()-.003),float(g.Lat.min()-.003),float(g.Long.max()+.003),float(g.Lat.max()+.003)])
 dem=ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(roi).select('DEM').mosaic().setDefaultProjection('EPSG:32648',None,30)
 terrain=ee.Terrain.products(dem);slope=terrain.select('slope');aspect=terrain.select('aspect').multiply(np.pi/180)
 # Terrain roughness/position computed on30m DEM; 10m sampling never adds detail.
 im=dem.rename('elevation30').addBands(slope.rename('slope30')).addBands(aspect.cos().rename('northness30')).addBands(aspect.sin().rename('eastness30'))
 for radius in [60,150]:im=im.addBands(dem.subtract(dem.focalMean(radius,'circle','meters')).rename(f'tpi{radius}')).addBands(dem.reduceNeighborhood(ee.Reducer.stdDev(),ee.Kernel.circle(radius,'meters')).rename(f'rough{radius}'))
 bands=['trees','grass','flooded_vegetation','crops','built','bare','water']
 dw=ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(roi)
 ims=[]
 for y in [2020,2023,2026]:
  a=dw.filterDate(f'{y}-04-15',f'{y}-08-15').select(bands).mean().setDefaultProjection('EPSG:32648',None,10)
  ims.append(a);im=im.addBands(a.rename([f'dw{y}_{b}' for b in bands]))
 for k in [0,1]:im=im.addBands(ims[2].subtract(ims[k]).rename([f'dw_change{k}_{b}' for b in bands]))
 rows=[]
 for off in range(0,len(g),350):
  sub=g.iloc[off:off+350];fc=ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.Long),float(r.Lat)]),{'seq':int(i)}) for i,r in sub.iterrows()])
  got=im.reduceRegions(collection=fc,reducer=ee.Reducer.mean(),scale=10,crs='EPSG:32648',tileScale=4).getInfo()['features']
  for f in got:
   a=f['properties'];i=a.pop('seq');rows.append({**D.loc[i].to_dict(),**a})
  print(e,off,flush=True)
 a=pd.DataFrame(rows);a.to_parquet(p,index=False);return a
if __name__=='__main__':
 with ThreadPoolExecutor(max_workers=3) as pool:parts=list(pool.map(lambda eg:run(*eg),D.groupby('estate',sort=False)))
 a=D.merge(pd.concat(parts),on=['estate','Long','Lat'],validate='one_to_one');missing=a.isna().sum().to_dict();a=a.drop(columns=[c for c in a if c.startswith(('dw2020_','dw_change0_'))])
 # Only if genuinely absent: covariate-only estate median, tracked explicitly.
 for c in a.columns[3:]:a[c]=a[c].fillna(a.groupby('estate')[c].transform('median'))
 assert len(a)==7220 and not a.isna().any().any() and not a.duplicated(['estate','Long','Lat']).any()
 a.to_parquet(OUT/'features.parquet',index=False);(RAW/'missing.json').write_text(json.dumps(missing,indent=2));print('DONE',a.shape,flush=True)
