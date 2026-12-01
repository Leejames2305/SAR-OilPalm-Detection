"""Reproduce label-free NASADEM terrain features for every exact tree key.
Run with authenticated Earth Engine only at preparation time.
"""
import os,json
from pathlib import Path
import numpy as np,pandas as pd
import ee
OUT=Path('/app/datasets/terrain');OUT.mkdir(exist_ok=True)
creds=ee.ServiceAccountCredentials(None,os.environ['GOOGLE_APPLICATION_CREDENTIALS']);ee.Initialize(creds,project=os.environ['GCP_PROJECT'])
D=pd.concat([pd.read_csv('/app/data/L_labelled.csv').drop(columns='label'),pd.read_csv('/app/data/unlabelled.csv')],ignore_index=True);KEYS=['estate','Long','Lat'];rows=[]
dem=ee.Image('NASA/NASADEM_HGT/001').select('elevation').resample('bilinear');terrain=ee.Terrain.products(dem)
rad=terrain.select('aspect').multiply(np.pi/180)
im=dem.rename('elevation').addBands(terrain.select('slope')).addBands(rad.sin().rename('aspect_east')).addBands(rad.cos().rename('aspect_north'))
for r in [30,90,180]:
 k=ee.Kernel.circle(r,'meters');mean=dem.reduceNeighborhood(ee.Reducer.mean(),k);sd=dem.reduceNeighborhood(ee.Reducer.stdDev(),k)
 im=im.addBands(dem.subtract(mean).rename('tpi'+str(r))).addBands(sd.rename('roughness'+str(r)))
im=im.addBands(dem.convolve(ee.Kernel.laplacian8()).rename('laplacian'))
for estate,g in D.groupby('estate',sort=False):
 for i in range(0,len(g),350):
  sub=g.iloc[i:i+350];fc=ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.Long),float(r.Lat)]),{'seq':int(j)}) for j,r in sub.iterrows()])
  fs=im.reduceRegions(collection=fc,reducer=ee.Reducer.mean(),scale=30,crs='EPSG:32648',tileScale=4).getInfo()['features']
  for f in fs:
   prop=f['properties'];seq=int(prop.pop('seq'));r=D.loc[seq];rows.append({**{k:r[k] for k in KEYS},**prop})
  print(estate,i,'ok',flush=True)
out=D[KEYS].merge(pd.DataFrame(rows),on=KEYS,how='left',sort=False,validate='one_to_one')
assert len(out)==7220 and out.isna().sum().sum()==0
out.to_parquet(OUT/'features.parquet',index=False)
(OUT/'MANIFEST.md').write_text('''# NASADEM terrain covariates

Source Earth Engine NASA/NASADEM_HGT/001 elevation, nominal 30 m (SRTM acquisition February 2000, NASADEM reprocessing). Covariates: elevation (m), ee.Terrain slope (degrees), sine/cosine aspect (east/north), elevation minus circular neighborhood mean (TPI) and local elevation SD at radii30/90/180m, Laplacian8 elevation convolution (unitless grid curvature proxy; not hydrological flow accumulation). Bilinear elevation resampling, reduceRegions(mean) at30m EPSG32648. No labels, IDs or fitted risks. No actual wetness index or disease claim. Wide180m footprints require buffered/coarser evaluation. All7220 exact original coordinate keys; zeroNaNs/duplicates. No in-model network calls. Reproduce extract.py with authorized GEE credentials. Historical terrain does not identify pathogen or distinguish management.
''')
print(out.shape,out.isna().sum().sum(),flush=True)
