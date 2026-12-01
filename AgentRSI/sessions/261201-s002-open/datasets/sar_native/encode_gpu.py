import os,time,random
import numpy as np,torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
os.environ['OMP_NUM_THREADS']='2';torch.set_num_threads(2)
SEED=561201;random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
x=np.load('/content/sar_native_patches.npz')['patch'];n=len(x)
a=np.concatenate([x[:,:11],x[:,11:]],axis=0)
class AE(nn.Module):
 def __init__(self):
  super().__init__();self.enc=nn.Sequential(nn.Conv2d(11,32,3,padding=1),nn.GELU(),nn.Conv2d(32,48,3,stride=2,padding=1),nn.GELU(),nn.Flatten(),nn.Linear(48*4*4,32))
  self.dec=nn.Sequential(nn.Linear(32,48*4*4),nn.GELU(),nn.Unflatten(1,(48,4,4)),nn.ConvTranspose2d(48,32,4,stride=2,padding=1),nn.GELU(),nn.Conv2d(32,11,3,padding=1))
 def forward(self,a):
  z=self.enc(a);return self.dec(z)[:,:,:7,:7],z
m=AE().cuda();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
loader=DataLoader(TensorDataset(torch.from_numpy(a)),batch_size=256,shuffle=True,num_workers=0)
start=time.time()
for ep in range(80):
 m.train();losses=[]
 for (v,) in loader:
  v=v.cuda();mask=(torch.rand((len(v),1,7,7),device='cuda')>.15).float();noisy=v*mask+torch.randn_like(v)*.05
  pred,z=m(noisy);loss=(pred-v).square().mean()+.0003*z.square().mean();opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
 if ep%10==0:print(ep,float(np.mean(losses)),time.time()-start,flush=True)
m.eval();outs=[];recon=[]
with torch.no_grad():
 for st in range(0,len(a),512):
  p,z=m(torch.from_numpy(a[st:st+512]).cuda());outs.append(z.cpu().numpy());recon.append((p-torch.from_numpy(a[st:st+512]).cuda()).square().mean((1,2,3)).cpu().numpy())
z=np.concatenate(outs);er=np.concatenate(recon)
np.savez_compressed('/content/sar_native_embeddings.npz',jun=z[:n],oct=z[n:],change=z[n:]-z[:n],error_jun=er[:n],error_oct=er[n:])
torch.save(m.cpu().state_dict(),'/content/sar_native_weights.pt');print('DONE',z.shape,time.time()-start,flush=True)
