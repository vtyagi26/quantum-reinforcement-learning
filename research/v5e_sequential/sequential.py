import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd,torch,time,sys
from pathlib import Path
from bandit_reference import Actor,enc,pred,transforms
from torch import nn
P=Path(__file__).parent;torch.set_num_threads(1)
G=.95; NS=21; SMALL=1536; FULL=8192; STEPS=180
SC=['inventory_rewire','battery_price_regime','maintenance_wear']
def env(sc,target):
 x=[];T=np.zeros((NS,2,NS));R=np.zeros((NS,2))
 for k in range(7):
  for m in range(3):
   i=3*k+m;x.append([(k-3)/3.,m-1.,(m==2)*.8-.3,(k-3)/6.])
   for a in range(2):
    if sc==SC[0]:
     for d,p in [(m,.75),(max(0,m-1),.125),(m+1,.125)]:
      available=min(6,k+2*a);end=max(0,available-d);reward=1.-.15*a-.13*end-.95*max(0,d-available)-.15*max(0,k+2*a-6)
      for j in range(3):T[i,a,3*end+j]+=p*(.7*(m==j)+.1);R[i,a]+=p*(.7*(m==j)+.1)*reward
    elif sc==SC[1]:
     price=([.18,.65,1.45] if not target else [.95,.20,1.65])[m];end=min(6,k+1) if a==0 else max(0,k-1);flow=end-k;reward=-price*flow-.035*abs(flow)-.045*(flow==0)
     for j in range(3):T[i,a,3*end+j]+=.55*(m==j)+.15;R[i,a]+=(.55*(m==j)+.15)*reward
    else:
     if a==1:outcomes=[(0,.85),(1,.15)];reward=-.35 if not target else -.48
     else:
      rate=([.15,.35,.65] if not target else [.40,.75,.92])[m];outcomes=[(k,1-rate),(min(6,k+1),rate)];reward=.9+.22*m-(.065 if not target else .12)*k*k
     for end,p in outcomes:
      for j in range(3):T[i,a,3*end+j]+=p*(.7*(m==j)+.1);R[i,a]+=p*(.7*(m==j)+.1)*reward
 x=np.array(x)
 if target and sc==SC[0]:x=x[:,[1,0,3,2]]*np.array([-1,1,1,1]);x[:,0]*=4;x[:,1]+=.4
 assert np.allclose(T.sum(2),1)
 return x,T,R

def sample(E,n,seed):
 x,T,R=E;rng=np.random.default_rng(seed);ii=[];aa=[];jj=[];rr=[];s=0;u=rng.random(n);actions=rng.integers(2,size=n);starts=rng.integers(NS,size=n);cdf=T.cumsum(2);cdf[:,:,-1]=1
 for t,a in enumerate(actions):
  if t%32==0:s=starts[t]
  j=np.searchsorted(cdf[s,a],u[t]);ii.append(s);aa.append(a);jj.append(j);rr.append(R[s,a]);s=j
 return x[ii],np.array(aa),np.array(rr),x[jj]
def fit_model(data):
 x,a,r,z=data;states,idx=np.unique(np.concatenate([x,z]),axis=0,return_inverse=True);n=len(states);i,j=np.split(idx,2);counts=np.zeros((n,2,n));rs=np.zeros((n,2));ct=np.zeros((n,2));np.add.at(counts,(i,a,j),1);np.add.at(rs,(i,a),r);np.add.at(ct,(i,a),1)
 for i,b in zip(*np.where(ct==0)):counts[i,b,i]=1;rs[i,b]=r.min();ct[i,b]=1
 return states,counts/ct[:,:,None],rs/ct

def value(T,R,pol=None):
 if pol is None:
  v=np.zeros(len(R))
  for _ in range(300):q=R+G*T@v;v=q.max(1)
  return q,v
 if pol.ndim==1:tp=T[np.arange(len(R)),pol];rp=R[np.arange(len(R)),pol]
 else:tp=(T*pol[:,:,None]).sum(1);rp=(R*pol).sum(1)
 return (1-G)*np.linalg.solve(np.eye(len(R))-G*tp,rp).mean()
def score(E,m,f='amplitude',fn=lambda z:z):
 x,T,R=E;return value(T,R,pred(enc(fn(x),f),m.comp()))
def train(data,f,seed,init=None):
 t=time.perf_counter();x,T,R=fit_model(data);q,_=value(T,R);m=Actor(seed)
 if init is not None:m.load_state_dict(init.state_dict())
 opt=torch.optim.Adam(m.parameters(),lr=.035);s=torch.tensor(enc(x,f),dtype=torch.float32);y=torch.tensor(q.argmax(1));w=torch.tensor(np.maximum(abs(q[:,1]-q[:,0]),.03),dtype=torch.float32);w/=w.mean()
 for _ in range(STEPS):
  loss=(nn.functional.cross_entropy(m(s),y,reduction='none')*w).mean();opt.zero_grad();loss.backward();opt.step()
 return m,time.perf_counter()-t

def select(data,ref,actor,quantum):
 start=time.perf_counter();parts=[tuple(v[i*512:(i+1)*512] for v in data) for i in range(3)];models=[fit_model(d) for d in parts];c=actor.comp();fs=transforms(ref,parts[0][0]);candidates=[];n=0
 def calc(f,k,M):
  nonlocal n
  x,T,R=M;n+=1;return value(T,R,pred(enc(fs[k](x),f),c))
 for k in fs:candidates.append((calc('amplitude',k,models[0]),'amplitude',k))
 top=sorted(candidates,reverse=True)[:8]
 def validation(pool):return max((calc(f,k,models[1]),a,f,k) for a,f,k in sorted(pool,reverse=True)[:8])
 bc=validation(candidates);bq=None
 if quantum:
  struct=[]
  for _,_,k in top[:4]:
   for f in ['angle','hybrid','reupload','iqp']+[f'ctrl_{i}_{j}_{d}' for i,j in [(0,1),(1,0),(0,2),(0,3)] for d in [-1,1]]:struct.append((calc(f,k,models[0]),f,k))
  bq=validation(struct)
 v,a,f,k=bq if bq and bq[0]>bc[0]+.005 else bc
 baseline=calc('amplitude','identity',models[2]);audit=calc(f,k,models[2]);bv=calc('amplitude','identity',models[1]);ok=audit>baseline+.003 and v>bv+.003
 log=dict(proposed_family=f,proposed_transform=k,validation=v,audit=audit,audit_baseline=baseline,accepted=ok,classical_validation=bc[0],structural_validation=bq[0] if bq else np.nan,candidates=n)
 if not ok:f,k='amplitude','identity'
 return f,k,fs[k],time.perf_counter()-start,log

def job(seed):
 rows=[];logs=[];sources=[]
 for i,sc in enumerate(SC):
  S=env(sc,False);E=env(sc,True);sdata=sample(S,FULL,seed*100+10*i);src,st=train(sdata,'amplitude',seed+i);hash0=src.fingerprint();sopt=(1-G)*value(S[1],S[2])[1].mean();srand=value(S[1],S[2],np.full((NS,2),.5));sv=score(S,src);sq=(sv-srand)/(sopt-srand);opt=(1-G)*value(E[1],E[2])[1].mean();rand=value(E[1],E[2],np.full((NS,2),.5));sources.append(dict(seed=seed,scenario=sc,source=sv,optimal=sopt,random=srand,source_quality=sq,seconds=st,hash=hash0))
  small=sample(E,SMALL,seed*100+10*i+1);full=sample(E,FULL,seed*100+10*i+2);ref=sdata[0];
  def rec(method,m=src,f='amplitude',fn=lambda z:z,dt=0.,n=0,steps=0,k='identity'):
   v=score(E,m,f,fn);rows.append(dict(seed=seed,scenario=sc,method=method,value=v,optimal=opt,random=rand,quality=(v-rand)/(opt-rand),seconds=dt,target_interactions=n,optimizer_steps=steps,encoding=f,transform=k,source_quality=sq,restored_source=score(S,src)))
  rec('frozen');t=time.perf_counter();mu=small[0][:512].mean(0);sd=np.maximum(small[0][:512].std(0),1e-6);rmu=ref.mean(0);rsd=ref.std(0);rec('statistical',fn=lambda z:(z-mu)/sd*rsd+rmu,dt=time.perf_counter()-t,n=512)
  for quantum,name in [(False,'classical_search'),(True,'V5E_sequential')]:
   f,k,fn,dt,l=select(small,ref,src,quantum);rec(name,f=f,fn=fn,dt=dt,n=SMALL,k=k);logs.append(dict(seed=seed,scenario=sc,method=name,**l))
  for f in ['amplitude','angle','hybrid']:
   m,dt=train(full,f,seed+i+100);rec('retrain_'+f,m,f,dt=dt,n=FULL,steps=STEPS)
  m,dt=train(small,'amplitude',seed+i+200,init=src);rec('finetune_equal',m,dt=dt,n=SMALL,steps=STEPS)
  assert src.fingerprint()==hash0
 return rows,logs,sources
if __name__=='__main__':
 rr=[];ll=[];ss=[]
 for seed in map(int,sys.argv[1:] or range(3101,3111)):
  r,l,s=job(seed);rr+=r;ll+=l;ss+=s;print(seed,[(v['scenario'],round(v['source_quality'],3)) for v in s],flush=True);pd.DataFrame(rr).to_csv(P/'results.csv',index=False);pd.DataFrame(ll).to_csv(P/'decisions.csv',index=False);pd.DataFrame(ss).to_csv(P/'source.csv',index=False)
