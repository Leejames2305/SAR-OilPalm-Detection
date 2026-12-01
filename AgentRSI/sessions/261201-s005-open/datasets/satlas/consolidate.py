from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path('/app');raw=ROOT/'report/provenance/satlas_tci'
keys=pd.read_parquet(raw/'keys.parquet');a=np.load(raw/'features.npz')['features'];assert a.shape==(7220,144)
cols=[f'{tag}_{i:02d}' for tag in ['y2025','y2026','change'] for i in range(48)]
result=pd.concat([keys,pd.DataFrame(a,columns=cols)],axis=1);assert not result.isna().any().any() and not result.duplicated(['estate','Long','Lat']).any();result.to_parquet(Path(__file__).parent/'features.parquet',index=False)
