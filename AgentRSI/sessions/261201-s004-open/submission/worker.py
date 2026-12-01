from pathlib import Path
import sys,pickle,json
import numpy as np
from threadpoolctl import threadpool_limits
import models
from confidence import run
def fit_predict(a,b,c):
 models._DATASETS_ROOT=c['datasets_dir']
 cfg=json.loads(Path(__file__).with_name('config.json').read_text())
 with threadpool_limits(max(1,int(c['cpus']))):return run(a,b,c,cfg)
if __name__=='__main__':
 with open(sys.argv[1],'rb') as f:a,b,c=pickle.load(f)
 np.save(sys.argv[2],fit_predict(a,b,c))
