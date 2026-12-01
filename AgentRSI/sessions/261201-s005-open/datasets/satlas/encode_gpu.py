"""Frozen Satlas MS SwinT on two matched seasons. No labels are uploaded."""
from pathlib import Path
import json,hashlib,subprocess,sys,importlib.metadata
import numpy as np,requests,torch,torch.nn.functional as F
from sklearn.decomposition import PCA
from satlaspretrain_models import Model
from satlaspretrain_models.utils import Backbone
OUT=Path('/content/satlas_out');OUT.mkdir(exist_ok=True)
torch.set_num_threads(4);torch.manual_seed(26120104)
name='sentinel2_swint_si_ms.pth';url='https://huggingface.co/allenai/satlas-pretrain/resolve/main/'+name+'?download=true'
r=requests.get(url,timeout=180);r.raise_for_status();p=OUT/name;p.write_bytes(r.content)
assert hashlib.sha256(p.read_bytes()).hexdigest() == 'ea15889fd2feb8723def74b6a650d406296940d3b71cfca0ea50933a95bf2a11', 'Official checkpoint changed'
assert importlib.metadata.version('satlaspretrain-models') == '0.3.1'
weights=torch.load(p,map_location='cpu',weights_only=False)
model=Model(9,False,Backbone.SWINT,fpn=False,weights=weights).cuda().eval()
a=np.load('/content/satlas_tci_chips.npz')['chips'];a[:,:,:3]/=255;a[:,:,3:]/=8160;a=np.clip(a,0,1)
# Upsampling changes tensor size only; each representation sees exactly70m physical support.
emb=[]
with torch.inference_mode():
 for date in range(2):
  z=[]
  for i in range(0,len(a),96):
   x=torch.from_numpy(a[i:i+96,date]).cuda();x=F.interpolate(x,size=(112,112),mode='bilinear',align_corners=False)
   with torch.autocast('cuda',dtype=torch.float16):maps=model(x)
   # All scales preserve both low-level canopy texture and semantic context.
   vec=torch.cat([m.float().mean((2,3)) for m in maps],dim=1)
   z.append(vec.cpu().numpy())
   if i%960==0:print(date,i,flush=True)
  emb.append(np.concatenate(z))
emb=np.stack(emb,axis=1);np.savez_compressed(OUT/'raw_embedding.npz',embedding=emb)
features=[];meta={}
for tag,x in [('y2025',emb[:,0]),('y2026',emb[:,1]),('change',emb[:,1]-emb[:,0])]:
 pca=PCA(n_components=48,svd_solver='full').fit(x);features.append(pca.transform(x).astype(np.float32));np.savez_compressed(OUT/(tag+'_pca.npz'),mean=pca.mean_,components=pca.components_,variance=pca.explained_variance_ratio_);meta[tag]=pca.explained_variance_ratio_.sum().item()
np.savez_compressed(OUT/'features.npz',features=np.concatenate(features,axis=1))
meta.update(weights_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(Path('/content/satlas_tci_chips.npz').read_bytes()).hexdigest(),versions={n:importlib.metadata.version(n) for n in ['torch','torchvision','satlaspretrain-models','numpy','scikit-learn']},gpu=torch.cuda.get_device_name(),shape=list(emb.shape),url=url)
(OUT/'metadata.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)
