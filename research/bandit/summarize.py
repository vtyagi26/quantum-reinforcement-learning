import pandas as pd,numpy as np
from pathlib import Path
P=Path(__file__).parent;r=pd.read_csv(P/'results.csv');d=pd.read_csv(P/'decisions.csv');s=pd.read_csv(P/'source.csv')
g=r.groupby(['scenario','method']).agg(mean_accuracy=('accuracy','mean'),sd_accuracy=('accuracy','std'),mean_seconds=('seconds','mean'),median_seconds=('seconds','median'),target_interactions=('target_interactions','mean'),optimizer_steps=('optimizer_steps','mean'),mean_candidates=('encodings_screened','mean'),n=('seed','size')).reset_index();g.to_csv(P/'aggregate.csv',index=False)
w=r.pivot(index=['scenario','seed'],columns='method',values='accuracy');re=['retrain_amplitude','retrain_angle','retrain_hybrid'];w['best_retrain_per_seed']=w[re].max(axis=1);w['best_retrain_family']=np.nan;out=[];rng=np.random.default_rng(71)
for sc,df in w.groupby(level=0):
 best=df[re].mean().idxmax();v=df.V5E;row=dict(scenario=sc,seed_count=len(df),best_fixed_family=best,adaptive=v.mean(),best_fixed_mean=df[best].mean(),best_per_seed=df.best_retrain_per_seed.mean(),equal_budget=df.finetune_equal_budget.mean(),classical_search=df.classical_search.mean(),within_2pp_best_fixed=(v>=df[best]-.02).sum(),within_2pp_oracle_fixed=(v>=df.best_retrain_per_seed-.02).sum(),within_2pp_finetune=(v>=df.finetune_equal_budget-.02).sum())
 for lab,col in [('fixed',best),('oracle_fixed','best_retrain_per_seed'),('finetune','finetune_equal_budget'),('classical','classical_search'),('frozen','frozen_amplitude')]:
  a=(v-df[col]).to_numpy();b=rng.choice(a,size=(20000,len(a)),replace=True).mean(axis=1);row.update({lab+'_diff':a.mean(),lab+'_lo':np.quantile(b,.025),lab+'_hi':np.quantile(b,.975)})
 out.append(row)
pd.DataFrame(out).to_csv(P/'paired_comparisons.csv',index=False);w.to_csv(P/'paired_seeds.csv')
print('SOURCE',s.nominal.describe().to_string(),'qualified >=.95:',sum(s.nominal>=.95));print(g.pivot(index='scenario',columns='method',values='mean_accuracy').round(4).to_string());print(pd.DataFrame(out).round(4).to_string(index=False));print('TIME',r.groupby('method').seconds.agg(['mean','median','sum']).to_string());print('SWITCH',r[r.method=='V5E'].groupby('scenario').encoding.value_counts().to_string());print('ACCEPT',d.groupby(['scenario','method']).accepted.agg(['sum','count']).to_string());print('N',len(r),'n source',len(s),'weights',s.source_hash.nunique())
