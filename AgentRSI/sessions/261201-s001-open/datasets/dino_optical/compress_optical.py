"""Compress label-free frozen encoder outputs and preserve original exact keys."""
import sys,json,hashlib,shutil
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.decomposition import PCA
ROOT=Path('/app');src=Path(sys.argv[1]);out=ROOT/'datasets/dino_optical';out.mkdir(exist_ok=True)
keys=pd.read_parquet(ROOT/'research/optical_chips/keys.parquet');raw=np.load(src);parts=[keys];audit=[]
for name in raw.files:
 a=raw[name];assert a.shape==(7220,384) and np.isfinite(a).all()
 p=PCA(n_components=32,svd_solver='full').fit(a);z=p.transform(a).astype(np.float32);parts.append(pd.DataFrame(z,columns=[f'{name}_pc{i:02}' for i in range(32)]));audit.append(dict(view=name,input_shape=list(a.shape),explained_variance=float(p.explained_variance_ratio_.sum())))
 # Labels never enter this union covariate-only compression. Keep transform evidence outside datasets.
 path=ROOT/'report/provenance/dino_optical';path.mkdir(parents=True,exist_ok=True);np.savez_compressed(path/(name+'_pca.npz'),mean=p.mean_,components=p.components_,variance=p.explained_variance_)
d=pd.concat(parts,axis=1);assert len(d)==7220 and not d.isna().any().any() and not d.duplicated(['estate','Long','Lat']).any();d.to_parquet(out/'features.parquet',index=False)
(out/'MANIFEST.md').write_text('''# Label-free Sentinel-2 DINOv2 canopy representations

S2_SR_HARMONIZED April15–August15 2026, SCL4 and CloudScore+ cs_cdf>=.65, median reflectance, fallback SCL4 March15–September15. Bilinear sampling is not used: native10m EPSG32648 grid from sampleRectangle with audited pixel corner transform. B2/B3/B4/B8/B5/B8A/B11. Per-tree32px chips saved only as research intermediates; any nonpositive/nonfinite reflectance pixel filled with local32px per-band median, estate-image median fallback. Exact original WGS84 coordinates reprojected to raster CRS before indexing.

Frozen official DINOv2 ViT-S/14 commit7764ea0f912e53c92e82eb78a2a1631e92725fc8, no labels/fine-tuning. Four fixed RGB and NIR/red/green views at6px(~60m) and10px(~100m). Even chips are anchored on the trunk-containing raster pixel; geometric centre offset is half a pixel relative to that pixel centre. RGB display denominators .3/.3/.3 reflectance; NRG .6/.3/.3, clip0..1, bilinear224px upsample, ImageNet normalization; CLS384. Each view compressed label-free to32 PCs on all7220 covariate vectors. In-model PCA/scaling fitted only on training rows. Original exact7220 keys, no duplicates/NaNs/forbidden columns. Wide chip overlap is challenged under coarser and160m buffered validation. Out-of-domain generic RGB encoder; no disease specificity or superresolution claim.

Reproduce extract_optical_chips.py, remote optical_gpu.py, then compress_optical.py with downloaded NPZ path. Model generation requires GPU/network only during preparation. Runtime uses saved table CPU/offline. Union PCA sidecars and encoder/job metadata live under report/provenance/dino_optical, not datasets. Citation https://arxiv.org/abs/2304.07193.
''')
for source,name in [('research/extract_optical_chips.py','extract_optical_chips.py'),('research/optical_gpu.py','optical_gpu.py'),('research/compress_optical.py','compress_optical.py')]:shutil.copy(ROOT/source,out/name)
(ROOT/'report/optical_compression.json').write_text(json.dumps(audit,indent=2));print(d.shape,d.memory_usage(deep=True).sum()/2**20,audit)
