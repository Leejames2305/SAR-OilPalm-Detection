"""Frozen pretrained and random-control temporal embeddings, without labels."""
import sys,json,hashlib,platform,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from single_file_presto import Presto
torch.manual_seed(26120103);np.random.seed(26120103);torch.set_num_threads(4)
p=Path('presto_input');d=pd.read_parquet(p/'monthly.parquet')
bands=['B2','B3','B4','B5','B6','B7','B8','B8A','B11','B12']
a=np.stack([d[[f'm{j:02d}_{b}' for b in bands]].to_numpy(np.float32) for j in range(24)],axis=1)
x=np.zeros((len(d),24,17),np.float32);x[:,:,2:12]=a;x[:,:,16]=(a[:,:,6]-a[:,:,2])/(a[:,:,6]+a[:,:,2]+1e-6)
mask=np.ones_like(x);mask[:,:,2:12]=0;mask[:,:,16]=0
dw=np.full((len(d),24),9,np.int64)
# Constant regional position prevents encoding within-estate coordinates.
ll=np.tile(np.array([[2.85,102.45]],np.float32),(len(d),1))
out=d[['estate','Long','Lat']].copy();meta={'torch':torch.__version__,'python':platform.python_version(),'gpu':torch.cuda.get_device_name(),'seed':26120103,'position':[2.85,102.45],'n':len(d),'weights_sha256':hashlib.sha256((p/'default_model.pt').read_bytes()).hexdigest()}
for control in ['pretrained','random']:
 model=Presto.construct()
 if control=='pretrained':model.load_state_dict(torch.load(p/'default_model.pt',map_location='cpu',weights_only=True))
 model=model.cuda().eval();zs=[]
 with torch.inference_mode():
  for start,end,tag in [(0,12,'old'),(12,24,'recent'),(0,24,'all')]:
   chunks=[]
   for off in range(0,len(d),256):
    sl=slice(off,off+256)
    z=model.encoder(torch.from_numpy(x[sl,start:end]).cuda(),torch.from_numpy(dw[sl,start:end]).cuda(),torch.from_numpy(ll[sl]).cuda(),torch.from_numpy(mask[sl,start:end]).cuda(),month=9,eval_task=True)
    chunks.append(z.cpu().numpy())
   z=np.concatenate(chunks);zs.append(z)
   for i in range(z.shape[1]):out[f'{control}_{tag}_{i:03d}']=z[:,i]
   print(control,tag,z.shape,flush=True)
  delta=zs[1]-zs[0]
  for i in range(delta.shape[1]):out[f'{control}_change_{i:03d}']=delta[:,i]
 del model;torch.cuda.empty_cache()
out.to_parquet('presto_features.parquet',index=False);Path('presto_meta.json').write_text(json.dumps(meta,indent=2))
