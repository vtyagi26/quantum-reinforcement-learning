import pandas as pd,numpy as np,time
from sequential import env,sample,fit_model,value,SC,SMALL,FULL,G,NS
r=pd.read_csv('results.csv');r=r[~r.method.str.startswith('tabular')].copy();s=pd.read_csv('source.csv');rows=[]
for seed in sorted(r.seed.unique()):
 for i,sc in enumerate(SC):
  E=env(sc,True);x,T,R=E;src=r[(r.seed==seed)&(r.scenario==sc)].iloc[0];opt=src.optimal;rand=src.random
  for name,n,offset in [('tabular_equal',SMALL,1),('tabular_full',FULL,2)]:
   data=sample(E,n,int(seed)*100+10*i+offset);t=time.perf_counter();states,tm,rm=fit_model(data);q,_=value(tm,rm);lookup=dict(zip(map(tuple,states),q.argmax(1)));p=np.array([lookup.get(tuple(z),0) for z in x]);dt=time.perf_counter()-t;v=value(T,R,p);rows.append(dict(seed=seed,scenario=sc,method=name,value=v,optimal=opt,random=rand,quality=(v-rand)/(opt-rand),seconds=dt,target_interactions=n,optimizer_steps=0,encoding='none',transform='new_tabular_policy',source_quality=src.source_quality,restored_source=np.nan))
r=pd.concat([r,pd.DataFrame(rows)],ignore_index=True);r.to_csv('results_with_tabular.csv',index=False);r.groupby(['scenario','method']).agg(quality=('quality','mean'),value=('value','mean'),seconds=('seconds','mean'),n=('seed','size')).reset_index().to_csv('aggregate.csv',index=False)
rng=np.random.default_rng(42); out=[]
for sc,g in r.groupby('scenario'):
 p=g.pivot(index='seed',columns='method',values='quality');best=p[['retrain_amplitude','retrain_angle','retrain_hybrid']].mean().idxmax()
 for b in [best,'classical_search','finetune_equal','tabular_equal','frozen']:
  d=(p.V5E_sequential-p[b]).to_numpy();lo,hi=np.quantile(rng.choice(d,(10000,len(d)),replace=True).mean(1),[.025,.975]);out.append(dict(scenario=sc,baseline=b,mean_difference=d.mean(),ci_low=lo,ci_high=hi,within_2pp=int(sum(d>=-.02)),n=len(d)))
pd.DataFrame(out).to_csv('paired_comparisons.csv',index=False)
print(r.pivot_table(index='scenario',columns='method',values='quality').round(4).to_string());print(pd.DataFrame(out).round(4).to_string(index=False));print(r.groupby('method').seconds.mean());print(s.source_quality.mean())
