import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import numpy as np,pandas as pd,json,sys,time
from pathlib import Path
from scipy.stats import spearmanr,kurtosis,skew
from scipy.spatial.distance import cdist,pdist
from sklearn.linear_model import Ridge
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent; F=['tracking_error','relative_velocity','target_velocity','wind'];N=['next_'+x for x in F];names=['angle','scaled_angle','pca_angle','amplitude','scaled_amplitude','pca_amplitude','iqp','reupload','hybrid'];scale0=np.ones(4);bits=((np.arange(16)[:,None]>>np.arange(4))&1);signs=1-2*bits;perm=np.arange(16).copy()
for q in range(4):perm^=((perm>>q)&1)<<((q+1)%4)
inv=np.argsort(perm)
def product(a):return np.prod(np.where(bits[None,:,:],np.sin(a[:,None,:]/2),np.cos(a[:,None,:]/2)),axis=2)
def ry(s,a,q):
 lo=np.arange(16)[(np.arange(16)&(1<<q))==0];hi=lo+(1<<q);c=np.cos(a[:,None]/2);b=np.sin(a[:,None]/2);t=s.copy();t[:,lo]=c*s[:,lo]-b*s[:,hi];t[:,hi]=b*s[:,lo]+c*s[:,hi];return t
def amp(z):
 s=np.zeros((len(z),16));s[:,0]=1;s[:,[1,2,4,8]]=z;return s/np.linalg.norm(s,axis=1,keepdims=True)
def params(x):
 med=np.median(x,0);sc=np.maximum(np.quantile(np.abs(x),.75,axis=0)/.7,1e-6);z=(x-med)/sc;ev,V=np.linalg.eigh(np.cov(z.T));V=V[:,::-1];psc=np.maximum(np.quantile(np.abs(z@V),.75,axis=0)/.7,1e-6);return med,sc,V,psc
def encode(x,n,p):
 med,sc,V,psc=p;z=x/scale0 if n in ['angle','amplitude'] else ((x-med)/sc@V)/psc if n.startswith('pca') else x/sc;a=np.pi*np.tanh(z)
 if 'amplitude' in n:return amp(z)
 if n=='iqp':
  t=np.tanh(z);phase=t@signs.T
  for q in range(3):phase+=t[:,q,None]*t[:,q+1,None]*(signs[:,q]*signs[:,q+1])[None,:]
  return np.exp(1j*np.pi*phase/2)/4
 if n in ['hybrid','reupload']:
  s=(amp(z) if n=='hybrid' else product(a))[:,inv]
  for q in range(4):s=ry(s,a[:,q]*.5,q)
  return s
 return product(a)
