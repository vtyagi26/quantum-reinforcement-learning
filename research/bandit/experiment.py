"""Frozen-policy transfer on five synthetic contextual bandits; exact four-qubit simulator.
Run python experiment.py [seed ...]. Binary reward under a random action reveals the optimal label.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,pandas as pd,torch,time,sys,hashlib
from torch import nn
from pathlib import Path
from itertools import permutations,combinations
from maps import encode as original,signs,bits,inv,ry,amp
P=Path(__file__).parent;torch.set_num_threads(1)
F=['amplitude','angle','hybrid'];SC=['greenhouse_crosstalk','radio_channel_rewire','inspection_nonlinear','grid_price_interaction','hidden_mode'];NT=4096;NP=384;NE=4096;ST=240
fixed=(np.zeros(4),np.ones(4),np.eye(4),np.ones(4))
def enc(x,f):
 if f.startswith('ctrl'):
  _,i,j,d=f.split('_');i,j=int(i),int(j);s=amp(x);t=ry(s,float(d)*np.pi*np.tanh(x[:,j]),j);return np.where(bits[:,i][None,:],t,s)
 return original(x,f,fixed)
class Actor(nn.Module):
 def __init__(self,seed):
  super().__init__();torch.manual_seed(seed);self.theta=nn.Parameter(.35*torch.randn(2,4));self.head=nn.Linear(4,2);self.register_buffer('sg',torch.tensor(signs.T,dtype=torch.float32));self.register_buffer('flip',torch.tensor(np.array([np.arange(16)^(1<<q) for q in range(4)])));self.register_buffer('perm',torch.tensor(inv))
 def evolve(self,s):
  for l in range(2):
   for q in range(4):
    a=self.theta[l,q]/2;s=a.cos()*s-a.sin()*self.sg[q]*s[:,self.flip[q]]
   s=s[:,self.perm]
  return s
 def forward(self,s):return self.head(sg(s,self.evolve(s),self.sg))
 @torch.no_grad()
 def comp(self):return self.evolve(torch.eye(16)).numpy(),self.head.weight.numpy().copy(),self.head.bias.numpy().copy()
 def fingerprint(self):return hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in self.parameters())).hexdigest()
def sg(s,t,sign):return t.abs().square()@sign.T
def pred(s,c):
 U,W,b=c;return (abs(s@U)**2@signs@W.T+b).argmax(1)
def acc(s,c,y):return float(np.mean(pred(s,c)==y))
def sample(seed,n,sc='source'):
 r=np.random.default_rng(seed);z=r.uniform(-1,1,(n,4));score=z[:,0]+.55*z[:,1]-.25*z[:,2];x=z.copy()
 if sc==SC[0]:x[:,0]=6*z[:,0]+2.5*z[:,1]+1.5;x[:,1]=.6*z[:,1]-.4
 elif sc==SC[1]:x=z[:,[2,0,3,1]]*np.array([1,-1,1,1])
 elif sc==SC[2]:score=1.4*z[:,0]*z[:,1]-.25*z[:,2]+.15*z[:,3]
 elif sc==SC[3]:score+=1.6*z[:,1]*z[:,3];x[:,3]*=5
 elif sc==SC[4]:score*=r.choice([-1,1],n)
 return x,(score>0).astype(np.int64)
def train(x,y,f,seed,init=None):
 t=time.perf_counter();m=Actor(seed);opt=torch.optim.Adam(m.parameters(),lr=.035);s=torch.tensor(enc(x,f),dtype=torch.float32);yy=torch.tensor(y);g=torch.Generator().manual_seed(seed+17)
 if init is not None:m.load_state_dict(init.state_dict())
 for i in range(ST):
  j=torch.randint(len(y),(256,),generator=g);loss=nn.functional.cross_entropy(m(s[j]),yy[j]);opt.zero_grad();loss.backward();opt.step()
 return m,time.perf_counter()-t
def transforms(ref,x):
 mu,sd=ref.mean(0),ref.std(0);m,s=x.mean(0),np.maximum(x.std(0),.001)
 def norm(z):return (z-m)/s*sd+mu
 fs={'identity':lambda z:z,'standardize':norm,'scale':lambda z:z/(s/sd),'robust':lambda z:np.tanh((z-m)/s)*.9}
 def root(a,p):v,U=np.linalg.eigh(a);return (U*np.maximum(v,1e-6)**p)@U.T
 M=root(np.cov(x.T),-.5)@root(np.cov(ref.T),.5);fs['coral']=lambda z:(z-m)@M+mu
 # Pairwise de-mixing via regression residuals, plus Cholesky whitening in two orders.
 for i,j in permutations(range(4),2):
  coef=np.cov(x.T)[i,j]/max(np.var(x[:,j],ddof=1),1e-8)
  resid=x[:,i]-coef*(x[:,j]-m[j]);rs=max(resid.std(),.001)
  def demix(z,i=i,j=j,coef=coef,rs=rs):
   q=norm(z).copy();q[:,i]=(z[:,i]-m[i]-coef*(z[:,j]-m[j]))/rs*sd[i]+mu[i];return q
  fs[f'demix{i}by{j}']=demix
 for i,j in combinations(range(4),2):
  for k in range(4):
   for a in [-2.,-1.,1.,2.]:
    def add(z,i=i,j=j,k=k,a=a):q=norm(z).copy();q[:,k]+=a*q[:,i]*q[:,j];return q
    fs[f'add{i}{j}to{k}_{a}']=add
 for pp in permutations(range(4)):
  for k in [-1,0,1,2,3]:
   def rewire(z,pp=pp,k=k):
    q=norm(z)[:,pp].copy()
    if k>=0:q[:,k]*=-1
    return q
   fs['perm'+''.join(map(str,pp))+'flip'+str(k)]=rewire
 for i,j in combinations(range(4),2):
  for k in range(4):
   def prod(z,i=i,j=j,k=k):q=norm(z).copy();q[:,k]=1.5*q[:,i]*q[:,j];return q
   fs[f'product{i}{j}to{k}']=prod
 for k in range(4):
  def drop(z,k=k):q=norm(z).copy();q[:,k]=0;return q
  fs[f'drop{k}']=drop
 return fs
def select(x,y,ref,model,quantum):
 t=time.perf_counter();c=model.comp();tr=slice(0,128);va=slice(128,256);au=slice(256,384);fs=transforms(ref,x[tr]);cand=[];n=0
 def screen(f,k):
  nonlocal n
  s=enc(fs[k](x[tr]),f);a=acc(s,c,y[tr]);n+=1;q=0.
  if quantum:
   ss=s[:64];lab=y[:64];K=abs(ss@ss.conj().T)**2;mask=lab[:,None]==lab[None,:];q=float(K[mask].mean()-K[~mask].mean()) if (~mask).any() else 0
  cand.append((a,q,f,k))
 for k in fs:screen('amplitude',k)
 # Compare best classical candidate and best structural candidate on distinct validation data.
 top=sorted(cand,reverse=True)[:4]
 def validate(pool):
  nonlocal n
  vv=[]
  for a,q,f,k in sorted(pool,reverse=True)[:8]:vv.append((acc(enc(fs[k](x[va]),f),c,y[va]),a,q,f,k));n+=1
  return max(vv)
 bestc=validate(cand);struct=[]
 if quantum and bestc[0]<.97:
  old=len(cand)
  for _,_,_,k in top:
   for f in ['angle','hybrid','reupload','iqp']+[f'ctrl_{i}_{j}_{d}' for i,j in [(0,1),(1,0),(0,2),(0,3)] for d in [-1,1]]:screen(f,k)
  struct=cand[old:]
 bestq=validate(struct) if struct else None
 # Prefer a cheap transform unless structural change has a clear validation advantage.
 chosen=bestq if bestq and bestq[0]>bestc[0]+.015 else bestc
 v,a,q,f,k=chosen;p=pred(enc(fs[k](x[au]),f),c);p0=pred(enc(x[au],'amplitude'),c);delta=(p==y[au]).astype(float)-(p0==y[au]);d=delta.mean();se=delta.std(ddof=1)/np.sqrt(len(delta));auacc=float((p==y[au]).mean());ok=bool(auacc>=.65 and v>=.65 and d>max(.015,1.282*se) and v>=acc(enc(x[va],'amplitude'),c,y[va]));log=dict(screen=a,validation=v,audit=auacc,audit_gain=d,audit_se=se,accepted=ok,proposed_family=f,proposed_transform=k,classical_validation=bestc[0],structural_validation=bestq[0] if bestq else np.nan)
 if not ok:f,k='amplitude','identity'
 return f,k,fs[k],time.perf_counter()-t,n+3,log

def job(seed):
 x,y=sample(seed*1000+1,NT);tx,ty=sample(seed*1000+2,NE);src,stime=train(x,y,'amplitude',seed);c=src.comp();nom=acc(enc(tx,'amplitude'),c,ty);hash0=src.fingerprint();rows=[];logs=[]
 for j,sc in enumerate(SC):
  xp,yp=sample(seed*1000+10+j,NP,sc);xe,ye=sample(seed*1000+20+j,NE,sc);xt,yt=sample(seed*1000+30+j,NT,sc);ar=np.random.default_rng(seed*1000+40+j).integers(0,2,NP);reward=(ar==yp).astype(int);yp=np.where(reward==1,ar,1-ar)
  def record(method,f,fn,seconds,interactions,updates,n=0,model=src,k='identity'):
   rows.append(dict(seed=seed,scenario=sc,method=method,accuracy=acc(enc(fn(xe),f),model.comp(),ye),nominal=nom,seconds=seconds,target_interactions=interactions,optimizer_steps=updates,encodings_screened=n,encoding=f,transform=k,return_source=acc(enc(tx,'amplitude'),c,ty)))
  record('frozen_amplitude','amplitude',lambda z:z,0,0,0);ref=x[:1024];t=time.perf_counter();sd=xp[:128].std(0)/ref.std(0);scal=np.where(sd>3,sd,1.);record('V5D_scale_fallback','amplitude',lambda z:z/scal,time.perf_counter()-t,128,0)
  t=time.perf_counter();mu=xp[:128].mean(0);s=xp[:128].std(0);record('statistical','amplitude',lambda z:(z-mu)/s*ref.std(0)+ref.mean(0),time.perf_counter()-t,128,0)
  for quantum,name in [(False,'classical_search'),(True,'V5E')]:
   f,k,fn,dt,n,l=select(xp,yp,ref,src,quantum);record(name,f,fn,dt,NP,0,n,k=k);logs.append(dict(seed=seed,scenario=sc,method=name,**l))
  for f in F:
   m,dt=train(xt,yt,f,seed+100+j);record('retrain_'+f,f,lambda z:z,dt,NT,ST,model=m)
  m,dt=train(xp,yp,'amplitude',seed+200+j,init=src);record('finetune_equal_budget','amplitude',lambda z:z,dt,NP,ST,model=m)
  assert hash0==src.fingerprint()
 return rows,logs,dict(seed=seed,nominal=nom,source_seconds=stime,source_interactions=NT,source_steps=ST,source_hash=hash0)
if __name__=='__main__':
 seeds=list(range(2001,2011)) if len(sys.argv)==1 else list(map(int,sys.argv[1:]));rr=[];ll=[];ss=[]
 for seed in seeds:
  r,l,s=job(seed);rr+=r;ll+=l;ss.append(s);print('seed',seed,'nominal',s['nominal'],flush=True);pd.DataFrame(rr).to_csv(P/'results.csv',index=False);pd.DataFrame(ll).to_csv(P/'decisions.csv',index=False);pd.DataFrame(ss).to_csv(P/'source.csv',index=False)
