import numpy as np
from sklearn.cluster import KMeans

def cluster(vectors,k):
    if k not in (2,3,4): raise ValueError('Speaker count must be 2–4')
    vectors=np.asarray(vectors)
    if vectors.ndim!=2 or len(vectors)<k or not np.isfinite(vectors).all() or len(np.unique(vectors,axis=0))<k: return None
    return KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(vectors)
