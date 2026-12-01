"""Frozen label-free DINOv2 representations of cloud-controlled S2 patches.
No labels are uploaded. All transforms are fixed and identical across estates.
"""
import os,time,json,hashlib
os.environ['OMP_NUM_THREADS']='4'
import numpy as np,torch
import torch.nn.functional as F
torch.set_num_threads(4);start=time.time();assert torch.cuda.is_available()
commit='7764ea0f912e53c92e82eb78a2a1631e92725fc8'
model=torch.hub.load('facebookresearch/dinov2:'+commit,'dinov2_vits14',pretrained=True,trust_repo=True).cuda().eval()
data=np.load('/content/epoch2_optical.npz')['chips'];mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None];out={}
# Data bands B2,B3,B4,B8,B5,B8A,B11. 6px=60m,10px=100m.
for name,side,bands,den in [('rgb60',6,[2,1,0],[.3,.3,.3]),('nrg60',6,[3,2,1],[.6,.3,.3]),('rgb100',10,[2,1,0],[.3,.3,.3]),('nrg100',10,[3,2,1],[.6,.3,.3])]:
 feat=[]
 for i in range(0,len(data),96):
  a=torch.from_numpy(data[i:i+96,bands].copy()).cuda().float();lo=16-side//2;a=a[:,:,lo:lo+side,lo:lo+side]
  a=(a/torch.tensor(den,device='cuda')[None,:,None,None]).clamp(0,1);a=F.interpolate(a,size=(224,224),mode='bilinear',align_corners=False)
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):v=model((a-mean)/std)
  feat.append(v.float().cpu().numpy())
 out[name]=np.concatenate(feat);print(name,out[name].shape,'seconds',time.time()-start,flush=True)
np.savez_compressed('/content/epoch2_optical_dino.npz',**out)
metadata=dict(commit=commit,encoder='dinov2_vits14',input_shape=list(data.shape),output_views=list(out),seconds=time.time()-start,labels_used=False)
open('/content/epoch2_optical_metadata.json','w').write(json.dumps(metadata,indent=2));print('DONE',flush=True)
