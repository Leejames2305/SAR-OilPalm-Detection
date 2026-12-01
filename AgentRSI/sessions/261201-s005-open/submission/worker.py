from pathlib import Path
import sys,pickle,json,numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from safety_runtime import predict
from threadpoolctl import threadpool_limits
with open(sys.argv[1],'rb') as f:a,b,ctx=pickle.load(f)
c=json.loads(Path(__file__).with_name('config.json').read_text())
with threadpool_limits(max(1,int(ctx['cpus']))):s=predict(a,b,ctx,c)
np.save(sys.argv[2],s)
