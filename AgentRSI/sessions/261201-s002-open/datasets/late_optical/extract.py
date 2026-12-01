import sys,concurrent.futures
from pathlib import Path
import importlib.util
spec=importlib.util.spec_from_file_location('opt_extract','/app/datasets/temporal_optical/extract.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.OUT=Path('/app/datasets/late_optical');m.OUT.mkdir(exist_ok=True);m.RAW=Path('/app/report/provenance/late_optical');m.RAW.mkdir(exist_ok=True)
jobs=[]
for e,g in m.D.groupby('estate',sort=False):
 for yr in [2025,2026]:
  for tag,st,en in [('early','01-01','04-15'),('mid','05-15','08-15'),('late','08-15','11-15')]:jobs.append((e,g,f'{tag}{yr}',f'{yr}-{st}',f'{yr}-{en}'))
parts=list(concurrent.futures.ThreadPoolExecutor(3).map(m.run,jobs));out=m.D.copy()
for tag in sorted(set(j[2] for j in jobs)):
 a=m.pd.concat([p for p in parts if any(c.startswith(tag+'_') for c in p)],ignore_index=True);out=out.merge(a,on=['estate','Long','Lat'],how='left',validate='one_to_one')
assert len(out)==7220 and not out.isna().any().any();out.to_parquet(m.OUT/'features.parquet',index=False);print('DONE',out.shape,flush=True)
