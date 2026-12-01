"""Offline inference wrapper, using the base sklearn wheel's bundled OpenMP.

The evaluation image need not provide system libgomp. Copy the installed base
wheel's library into scratch, and resolve it in a fresh CPU worker. All writes
are confined to scratch; no library or network dependency is downloaded.
"""
from pathlib import Path
import os,pickle,shutil,subprocess,sys,tempfile
import numpy as np
import sklearn

def fit_predict(labeled,unlabeled,ctx):
 if not len(unlabeled):return np.empty(0,dtype=np.float64)
 with tempfile.TemporaryDirectory(prefix='triage_',dir=ctx['scratch_dir']) as td:
  p=Path(td);root=Path(sklearn.__file__).resolve().parent.parent
  candidates=sorted(root.glob('scikit_learn.libs/libgomp*.so*'))
  if not candidates:candidates=sorted(root.glob('sklearn.libs/libgomp*.so*'))
  if not candidates:raise RuntimeError('Base sklearn wheel OpenMP runtime missing')
  shutil.copyfile(candidates[0],p/'libgomp.so.1')
  with (p/'input.pkl').open('wb') as f:pickle.dump((labeled,unlabeled,ctx),f,protocol=5)
  env=os.environ.copy();env['LD_LIBRARY_PATH']=str(p)+os.pathsep+env.get('LD_LIBRARY_PATH','')
  env['OMP_NUM_THREADS']=str(max(1,int(ctx['cpus'])));env['OPENBLAS_NUM_THREADS']=str(max(1,int(ctx['cpus'])))
  r=subprocess.run([sys.executable,str(Path(__file__).with_name('worker.py')),str(p/'input.pkl'),str(p/'scores.npy')],env=env,cwd=ctx['scratch_dir'],capture_output=True,text=True,timeout=260)
  if r.returncode:raise RuntimeError('Triage worker failed: '+r.stderr[-3000:])
  return np.asarray(np.load(p/'scores.npy'),dtype=np.float64)
