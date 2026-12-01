from pathlib import Path
import sys,pickle,json
import numpy as np
import models
from selection import selected
def fit_predict(a,b,c):
 models._DATASETS_ROOT=c['datasets_dir']
 cfg=json.loads(Path(__file__).with_name('config.json').read_text())
 if 'selected' in cfg:return selected(a,b,c,cfg['selected'])
 if 'embedding' in cfg:
  from embedding_models import run
  return run(a,b,c,cfg)
 if cfg.get('family')=='domain':
  from domain import run
  return run(a,b,c,cfg)
 if cfg.get('family')=='protected':
  from protected import run
  return run(a,b,c,cfg)
 if cfg.get('family')=='adaptive_protection':
  from adaptive_protection import run
  return run(a,b,c,cfg)
 return models.predict(a,b,c,cfg)
if __name__=='__main__':
 with open(sys.argv[1],'rb') as f:a,b,c=pickle.load(f)
 np.save(sys.argv[2],fit_predict(a,b,c))
