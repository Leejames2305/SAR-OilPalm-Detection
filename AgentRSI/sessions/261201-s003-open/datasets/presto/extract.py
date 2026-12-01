"""Rebuild frozen Presto features from monthly_s2 using a GPU (or CPU fallback).
Run outside grading: python extract.py. Downloads only the official frozen model,
verifies its SHA256, and writes transient assets into /app/report/provenance.
"""
from pathlib import Path
import hashlib,runpy,sys,shutil,os
import requests
OUT=Path(__file__).parent;RAW=Path('/app/report/provenance/presto_rebuild');RAW.mkdir(parents=True,exist_ok=True);INPUT=RAW/'presto_input';INPUT.mkdir(exist_ok=True)
EXPECTED='559c9d76f525bdf2dd3774da8b1e7f1510769b73baacac12e9e4d8d5c67fbe65'
for name in ['single_file_presto.py','data/default_model.pt']:
 target=INPUT/Path(name).name
 if not target.exists():
  r=requests.get('https://raw.githubusercontent.com/nasaharvest/presto/main/'+name,timeout=120);r.raise_for_status();target.write_bytes(r.content)
assert hashlib.sha256((INPUT/'default_model.pt').read_bytes()).hexdigest()==EXPECTED
assert hashlib.sha256((INPUT/'single_file_presto.py').read_bytes()).hexdigest()=='fb487a3a9ceb6040eaa8e97b9cd2dd9df8cb6c650ab889ac0868944ed55700df'
shutil.copyfile(OUT.parent/'monthly_s2/features.parquet',INPUT/'monthly.parquet');sys.path.insert(0,str(INPUT));old=Path.cwd();os.chdir(RAW)
try:runpy.run_path(str(OUT/'encode_gpu.py'),run_name='__main__')
finally:os.chdir(old)
shutil.copyfile(RAW/'presto_features.parquet',OUT/'features.parquet')
