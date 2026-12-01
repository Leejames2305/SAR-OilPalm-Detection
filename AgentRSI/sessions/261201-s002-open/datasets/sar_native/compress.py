from pathlib import Path
import numpy as np,pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
root=Path('/app/report/provenance/sar_native');out=Path(__file__).parent
D=pd.read_parquet('/app/report/provenance/sar_native_keys.parquet');e=np.load(root/'sar_native_embeddings.npz');x=np.load('/run/agentrsi/colab-io/in/sar_native_patches.npz')['patch']
with threadpool_limits(1):
 for view in ['jun','oct','change']:
  D[[f'{view}_z{j:02}' for j in range(32)]]=e[view]
 for v,raw in [('jun',x[:,:11]),('oct',x[:,11:]),('change',x[:,11:]-x[:,:11])]:
  flat=raw.reshape(len(raw),-1);p=PCA(n_components=32,svd_solver='full').fit(flat);z=p.transform(flat);D[[f'{v}_pca{j:02}' for j in range(32)]]=z
  np.savez_compressed(root/f'{v}_pca.npz',mean=p.mean_,components=p.components_)
D['jun_reconstruction_error']=e['error_jun'];D['oct_reconstruction_error']=e['error_oct'];D.to_parquet(out/'features.parquet',index=False);print(D.shape)
