'use strict';
const Lab=(()=>{
const methods={
 compare:['Encoding comparison','Fit an independent source readout for each map. Compare on the same held-out rows.'],
 fixed:['Fixed encoding','Keep the chosen map and its fitted readout unchanged.'],
 periodic:['Periodic switching','Alternate amplitude and angle every 12 test rows with a frozen readout.'],
 random:['Random switching','Choose amplitude or angle per 12-row block with a seeded coin flip.'],
 pade:['PADE · alignment','Choose by task skill and source agreement, then distill the amplitude scores into a new readout.'],
 tia:['DSVS + TIA · probe gaps','Compare raw, quantum-state and measured features. Test a replacement only if the state probe trails raw features.'],
 v2:['V2 · gradual correction','Move toward healthy feature scaling in six steps with an action KL or score-change cap.'],
 v3:['V3 · data-driven selection','Use scale shift and correlation to shortlist maps and validate task skill.'],
 v4:['V4 · prediction screen','Compare fixed-map task predictors on the screening block and confirm on validation.'],
 v5:['V5 · virtual update','Use a temporary gradient step on the readout to rank alternatives. Discard temporary weights.'],
 b:['V5-B · scale correction','Evaluate continuous scale corrections on the frozen source actor.'],
 c:['V5-C · healthy reference','Restore source moments or covariance using the source block as the healthy reference.'],
 d:['V5-D · combined search','Combine scale repair, covariance alignment and structural map candidates.'],
 e:['V5-E · frozen transfer','Screen input transforms and quantum maps. Prefer simple corrections and require validation and audit gains.'],
 geom:['Quantum geometry','Compare fidelity, effective rank and distance alignment without using outcomes.']
};
const maps=['Amplitude','Angle','Scaled angle','Permuted','Hybrid','Re-upload','IQP','Controlled RY'];
const sum=a=>a.reduce((v,w)=>v+w,0), mean=a=>sum(a)/a.length, dot=(a,b)=>sum(a.map((v,i)=>v*b[i])),range=n=>Array.from({length:n},(_,i)=>i);
function std(a){let m=mean(a);return Math.sqrt(mean(a.map(v=>(v-m)**2)))}
function corr(a,b){let m=mean(a),n=mean(b);return mean(a.map((v,i)=>(v-m)*(b[i]-n)))/(std(a)*std(b)||1)}
function rng(seed){return ()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296)}
function parse(text){
 text=text.replace(/^\uFEFF/,'');let h=text.split(/\r?\n/)[0],del=[',',';','\t'].sort((a,b)=>h.split(b).length-h.split(a).length)[0];
 let all=[],row=[],q=false,s='';
 for(let i=0;i<=text.length;i++){let c=text[i]??'\n';
 if(c==='"'){if(q&&text[i+1]==='"'){s+='"';i++}else q=!q}
 else if(!q&&(c===del||c==='\n'||c==='\r')){row.push(s.trim());s='';if(c!==del){if(row.some(Boolean))all.push(row);row=[]}}
 else s+=c}
 if(q)throw Error('Unclosed quotation mark in file.');
 let cols=all.shift()||[];
 if(!cols.length||cols.some(x=>!x)||new Set(cols).size!==cols.length||cols.length>300)throw Error('Use 1–300 unique, nonempty column headers.');
 if(all.some(r=>r.length!==cols.length))throw Error('Rows have unequal column counts. Check your delimiter and quotes.');
 if(all.length<20||all.length>100000)throw Error('Use between 20 and 100,000 data rows.');
 return {cols,rows:all}
}
function sample(kind){
 let r=rng(313),t=[],k=3;
 for(let i=0;i<1200;i++){
 let x=range(4).map(()=>2*r()-1),[a,b,c,d]=x,shift=i>=480;
 if(kind==='rl'){k=Math.floor(r()*7);let action=+(r()>.5),next=Math.min(6,Math.max(0,k+action*2-(r()<.65?1:0)));
 t.push([k,action,1-Math.abs(next-3)*.28-.05*action,next,(k-3)*(shift?-2:1),(k-3)**2/9]);k=next;continue}
 if(shift)x=[a*4+2,b*.6-.25,c,d];
 t.push([...x,...(kind==='raw'?[]:[kind==='reg'?50+12*a+6*b-3*c: +(a+.55*b-.25*c>0)])])}
 return (kind==='rl'?'state,action,reward,next_state,level,pressure':'temperature,load,flow,vibration'+(kind==='raw'?'':kind==='reg'?',demand':',label'))+'\n'+t.map(a=>a.map(v=>+v.toFixed(5)).join(',')).join('\n')
}
function stats(xs){let a=xs[0].map((_,i)=>xs.map(x=>x[i]));return {mu:a.map(mean),s:a.map(v=>std(v)||1),C:a.map(v=>a.map(w=>corr(v,w)))}}
function scale(x,p){return x.map((v,j)=>(v-p.mu[j])/p.s[j])}
function rot(s,j,t,ctrl=-1){let c=Math.cos(t/2),b=Math.sin(t/2);for(let i=0;i<16;i++)if(!(i>>j&1)&&(ctrl<0||i>>ctrl&1)){let h=i|1<<j,v=s[i];s[i]=c*v-b*s[h];s[h]=b*v+c*s[h]}}
function ring(s){for(let j=0;j<4;j++){let b=1<<((j+1)%4);for(let k=0;k<16;k++)if((k>>j&1)&&!(k&b)){let v=s[k];s[k]=s[k+b];s[k+b]=v}}}
function state(x,f){
 let z=[...x,0,0,0,0].slice(0,4),s=Array(16).fill(0),im=Array(16).fill(0),t=z.map(v=>Math.PI*Math.tanh(v));s[0]=1;
 if(f==='Permuted')t=[t[1],t[0],t[3],t[2]];
 if(f==='IQP'){for(let i=0;i<16;i++){let a=t.map((v,j)=>i>>j&1?-v:v),p=(sum(a)+sum(a.slice(1).map((v,j)=>v*a[j]/Math.PI)))/2;s[i]=Math.cos(p)/4;im[i]=Math.sin(p)/4}}
 else if(['Amplitude','Hybrid','Controlled RY'].includes(f)){let n=Math.sqrt(1+dot(z,z));s[0]=1/n;z.forEach((v,j)=>s[1<<j]=v/n);if(f==='Controlled RY')rot(s,1,t[1],0)}
 else t.forEach((v,j)=>rot(s,j,f==='Scaled angle'?v*.5:v));
 if(['Hybrid','Re-upload'].includes(f)){ring(s);t.forEach((v,j)=>rot(s,j,v/2))}
 return [s,im]
}
function measure(pair){let m=[0,0,0,0];for(let a of pair){let v=a.slice();for(let l=0;l<2;l++){m.forEach((_,j)=>rot(v,j,.84*Math.sin(2*j+3*l+1)));ring(v)}
 v.forEach((p,i)=>m.forEach((_,j)=>m[j]+=(i>>j&1?-1:1)*p*p))}
 return m}
function fidelity([a,b],[c,d]){return (dot(a,c)+dot(b,d))**2+(dot(a,d)-dot(b,c))**2}
function geometry(xs){let X=range(Math.min(64,xs.length)).map(i=>xs[Math.floor(i*xs.length/Math.min(64,xs.length))]);return maps.map(name=>{
 let states=X.map(x=>state(x,name)),a=[],b=[];
 X.forEach((x,i)=>{for(let j=0;j<i;j++){a.push(Math.hypot(...x.map((v,k)=>v-X[j][k])));b.push(Math.sqrt(Math.max(0,1-fidelity(states[i],states[j]))))}});
 let f=b.map(v=>1-v*v);return {name,score:corr(a,b),rank:X.length**2/(X.length+2*sum(f)),overlap:mean(f),collisions:mean(f.map((v,i)=>+(v>.99&&a[i]>1)))}
})}
function solve(A,b){
 let M=A.map((a,i)=>a.concat(b[i])),n=A.length;
 for(let i=0;i<n;i++){let k=i;for(let j=i+1;j<n;j++)if(Math.abs(M[j][i])>Math.abs(M[k][i]))k=j;
 [M[i],M[k]]=[M[k],M[i]];let v=M[i][i];if(Math.abs(v)<1e-13)throw Error('Ill-conditioned model. Check constant columns.');
 M[i]=M[i].map(x=>x/v);for(let j=0;j<n;j++)if(i!==j){v=M[j][i];for(let l=i;l<M[j].length;l++)M[j][l]-=v*M[i][l]}}
 return M.map(a=>a.slice(n))
}
const arg=a=>a.indexOf(Math.max(...a));
function ridge(X,Y){let D=X[0].length,K=Y[0].length,A=range(D).map(()=>Array(D).fill(0)),B=range(D).map(()=>Array(K).fill(0));
 X.forEach((x,n)=>x.forEach((v,i)=>{x.forEach((w,j)=>A[i][j]+=v*w);Y[n].forEach((w,j)=>B[i][j]+=v*w)}));
 A.forEach((a,i)=>a[i]+=i?.001*X.length:1e-7);return solve(A,B)}
const predict=(x,W)=>W[0].map((_,j)=>sum(x.map((v,i)=>v*W[i][j])));
function model(rows,ids,actions){
 let n=ids.length,k=actions.length,L=range(n).map(()=>range(k).map(()=>({n:0,r:0,p:Array(n).fill(0)}))),xs=Array(n),floor=Math.min(...rows.map(r=>r.reward));
 rows.forEach(r=>{let i=ids.indexOf(r.id),c=L[i][actions.indexOf(r.y)];c.n++;c.r+=r.reward;c.p[ids.indexOf(r.next)]++;xs[i]=r.x});
 if(xs.includes(undefined))throw Error('Each source and target block must contain every state as a current state. Use more transitions or fewer states.');
 let seen=0;L.forEach((l,i)=>l.forEach(c=>{if(c.n){seen++;c.r/=c.n;c.p=c.p.map(p=>p/c.n)}else{c.p[i]=1;c.r=floor}}));
 let val=Array(n).fill(0),q;for(let t=0;t<300;t++){q=L.map(l=>l.map(c=>c.r+.95*dot(c.p,val)));val=q.map(a=>Math.max(...a))}
 function evaluate(policy){let P=L.map((l,i)=>l[policy[i]]);return .05*mean(solve(P.map((c,i)=>c.p.map((p,j)=>+(i===j)-.95*p)),P.map(c=>[c.r])).flat())}
 return {xs,L,q,seen,total:n*k,evaluate,optimal:.05*mean(val)}
}
function whiten(C){let L=C.map(a=>a.map(()=>0));for(let i=0;i<L.length;i++)for(let j=0;j<=i;j++){let a=C[i][j]-dot(L[i],L[j]);L[i][j]=i===j?Math.sqrt(Math.max(a,0)+.01):a/L[j][j]}return L}
function run(data,c){
 let random=rng(c.seed),rl=c.task==='rl',raw=c.task==='raw',reg=c.task==='reg',mode=c.method;
 let rows=[],F=c.features;
 if(!F.length||F.length>4)throw Error('Choose 1–4 numeric inputs. Keep labels and future information out of the features.');
 for(let a of data.rows){
 if([...F,...Object.values(c.roles)].some(i=>!a[i]?.trim()))continue;
 let x=F.map(i=>Number(a[i])),r={x,y:a[c.roles.target]};
 if(!x.every(Number.isFinite))continue;
 if(reg){r.y=Number(r.y);if(!Number.isFinite(r.y))continue}
 if(rl){r.id=a[c.roles.state];r.next=a[c.roles.next];r.reward=Number(a[c.roles.reward]);if(!Number.isFinite(r.reward))continue}
 rows.push(r)}
 if(rows.length<(raw?20:100))throw Error('Too few complete numeric rows. Need '+(raw?20:100)+' or more. Check column roles.');
 if(c.shuffle&&!rl)for(let i=rows.length-1;i;i--){let j=Math.floor(random()*(i+1));[rows[i],rows[j]]=[rows[j],rows[i]]}
 let n=rows.length,cut=Math.floor(n*c.share/100),b=Math.floor((n-cut)/4);
 let blocks=[rows.slice(0,cut),...range(4).map(i=>rows.slice(cut+i*b,i===3?n:cut+(i+1)*b))];
 let [src,S,V,A,T]=blocks,base=stats(src.map(r=>r.x));
 rows.forEach(r=>r.x=scale(r.x,base));
 let drift=stats(S.map(r=>r.x)),out={config:c,columns:data.cols,labels:F.map(i=>data.cols[i]),used:n,removed:data.rows.length-n,sizes:blocks.map(x=>x.length),base,drift,geometry:geometry(S.map(r=>r.x)),logs:[]};
 if(raw)return {...out,scores:out.geometry,metric:'Distance alignment'};
 let classes=reg?[]:[...new Set(src.map(r=>r.y))],K=reg?1:classes.length;
 if(!reg&&(K<2||K>12||rows.some(r=>!classes.includes(r.y))))throw Error('Use 2–12 classes/actions, all represented in the source. For continuous outcomes select regression.');
 let ids=rl?[...new Set(rows.flatMap(r=>[r.id,r.next]))]:[];
 if(rl&&(ids.length>50||ids.length<2))throw Error('Finite RL supports 2–50 distinct states. Use discrete identifiers.');
 if(rl){blocks.forEach(B=>{let seen=new Map;for(let r of B){let prev=seen.get(r.id);if(prev&&prev.some((v,i)=>Math.abs(v-r.x[i])>1e-6))throw Error('Each state ID needs one consistent feature vector within each block. Exclude action, reward and time.');seen.set(r.id,r.x)}B.model=model(B,ids,classes)});
 out.coverage=blocks.map(B=>[B.model.seen,B.model.total]);out.optimal=T.model.optimal;out.states=ids}
 let Y=r=>reg?[r.y]:range(K).map((_,i)=>+(classes[i]===r.y));
 let trainX=rl?src.model.xs:src.map(r=>r.x),trainY=rl?src.model.q.map(q=>range(K).map(i=>+(i===arg(q)))):src.map(Y);
 let id=x=>x,feat=(x,f)=>[1,...(f==='Classical'?x:f==='State probe'?state(x,'Amplitude')[0].slice(0,9).flatMap((v,i,a)=>a.slice(i).map(w=>v*w)):measure(state(x,f)))];
 function fit(f,targets=trainY){return ridge(trainX.map(x=>feat(x,f)),targets)}
 function candidate(name,f,W,tr=id){return {name,f,W,tr,fn:x=>predict(feat(tr(x),f),W)}}
 function assess(p,B,details=false){
 if(rl){let policy=B.model.xs.map(x=>arg(p.fn(x)));if(details)out.actions=policy.map(j=>classes[j]);return B.model.evaluate(policy)}
 let v=B.map((r,i)=>{let a=p.fn(r.x,i);return reg?(a[0]-r.y)**2:+(classes[arg(a)]===r.y)});
 if(details)out.observations=B.map((r,i)=>[r.y,reg?p.fn(r.x,i)[0]:classes[arg(p.fn(r.x,i))]]);
 return reg?-Math.sqrt(mean(v)):mean(v)}
 let W=fit('Amplitude'),orig=candidate('Frozen source','Amplitude',W),selected=orig,others=[];
 function top(arr,B){return arr.map(p=>({p,s:assess(p,B)})).sort((a,b)=>b.s-a.s)}
 let adjust=(a,center=true)=>x=>x.map((v,i)=>(v-(center?drift.mu[i]*a:0))/((1-a)+a*Math.max(.05,drift.s[i])));
 let choices=[orig,...[.25,.5,.75,1].flatMap(a=>[false,true].map(k=>candidate((k?'Align ':'Scale ')+a,'Amplitude',W,adjust(a,k))))];
 let norm=adjust(1),L=whiten(drift.C),H=whiten(base.C);
 choices.push(candidate('Covariance','Amplitude',W,x=>{let z=norm(x),y=z.map(()=>0);y.forEach((_,i)=>y[i]=(z[i]-dot(L[i],y))/L[i][i]);return H.map(h=>dot(h,y))}));
 for(let i=0;i<F.length;i++){
 choices.push(candidate('Flip '+(i+1),'Amplitude',W,x=>norm(x).map((v,j)=>j===i?-v:v)));
 for(let j=0;j<i;j++){
 choices.push(candidate('Swap '+(j+1)+'↔'+(i+1),'Amplitude',W,x=>{let y=norm(x);[y[i],y[j]]=[y[j],y[i]];return y}));
 choices.push(candidate('Product '+(j+1)+'×'+(i+1),'Amplitude',W,x=>{let y=norm(x);y[i]*=y[j];return y}))}}
 function audited(p){
 let val=assess(p,V)-assess(orig,V),audit=assess(p,A)-assess(orig,A),eps=reg?.003*(std(src.map(r=>r.y))||1):.003;
 let ok=val>eps&&audit>eps;
 out.logs.push({candidate:p.name,validationGain:val,auditGain:audit,threshold:eps,accepted:ok});
 return ok?p:orig}
 if(mode==='compare'||mode==='fixed'){
 others=(mode==='fixed'?[c.map]:maps).map(f=>candidate(f,f,fit(f)));
 selected=top(others,V)[0].p;
 }else if(['periodic','random'].includes(mode)){
 if(rl)throw Error('Switching schedules require ordered prediction rows.');
 let plan=T.map((_,i)=>i%12===0?(mode==='random'?+(random()>.5):Math.floor(i/12)%2):0);
 selected={name:methods[mode][0].split(' ')[0],fn:(x,i=0)=>predict(feat(x,plan[12*Math.floor(i/12)]?'Angle':'Amplitude'),W)}
 }else if(mode==='v2'){
 let xs=S.slice(0,256).map(r=>r.x),soft=a=>{let v=a.map(t=>Math.exp(t-Math.max(...a)));return v.map(t=>t/sum(v))};
 for(let i=1;i<=6;i++){let p=candidate('Step '+i,'Amplitude',W,adjust(i/6));
 let cost=mean(xs.map(x=>{let a=selected.fn(x),b=p.fn(x);if(reg)return ((a[0]-b[0])/(std(src.map(r=>r.y))||1))**2;
 a=soft(a);b=soft(b);return sum(a.map((v,j)=>v*Math.log((v+1e-15)/(b[j]+1e-15))))}));
 out.logs.push({step:i,cost});if(cost>.02)break;selected=p}
 selected=audited(selected)
 }else if(mode==='tia'){
 let probes=['Classical','State probe','Amplitude'].map(f=>candidate(f,f,fit(f)));
 out.probes=probes.map(p=>({name:p.name,score:assess(p,S)}));
 if(out.probes[1].score<out.probes[0].score)selected=audited(top(choices,S)[0].p);
 else out.logs.push({reason:'No raw-to-state skill deficit. Retained source.'})
 }else if(['pade','v3','v4','v5'].includes(mode)){
 let names=mode==='v3'?['Amplitude',...(drift.s.some(s=>s>1.5||s<.65)?['Scaled angle','Angle']:['Hybrid']),...(drift.C.some((a,i)=>a.some((v,j)=>i!==j&&Math.abs(v)>.55))?['Permuted']:['Controlled RY'])]:maps;
 let pool=names.map(f=>candidate(f,f,f==='Amplitude'?W:fit(f,mode==='pade'?trainX.map(x=>orig.fn(x)):trainY)));
 if(mode==='v5'){
 let X=rl?S.model.xs:S.map(r=>r.x),Z=rl?S.model.q.map(q=>range(K).map(i=>+(i===arg(q)))):S.map(Y);
 let virtual=pool.map(p=>{let temp=p.W.map(a=>a.slice());X.forEach((x,i)=>{let u=feat(x,p.f),a=p.fn(x);u.forEach((v,j)=>a.forEach((w,k)=>temp[j][k]-=.1*v*(w-Z[i][k])/X.length))});return candidate(p.name,p.f,temp)});
 let best=top(virtual,V)[0].p;selected=audited(pool.find(p=>p.f===best.f))
 }else{
 let ranked=top(pool,S);
 if(mode==='pade'){for(let a of ranked)a.s-=.1*mean(trainX.slice(0,128).map(x=>mean(a.p.fn(x).map((v,i)=>(v-orig.fn(x)[i])**2))));ranked.sort((a,b)=>b.s-a.s)}
 selected=audited(top(ranked.slice(0,2).map(r=>r.p),V)[0].p)}
 out.screened=pool.length
 }else{
 let pool=mode==='b'?choices.slice(0,9):mode==='c'?[orig,choices[8],choices[9]]:choices;
 let ranked=top(pool,S),p=top(ranked.slice(0,8).map(a=>a.p),V)[0].p;
 out.screened=pool.length;
 if(mode==='e'||mode==='d'){
 let structural=ranked.slice(0,mode==='e'?4:2).flatMap(({p})=>maps.slice(1).map(f=>candidate(f+' / '+p.name,f,W,p.tr)));
 let q=top(top(structural,S).slice(0,8).map(a=>a.p),V)[0].p;
 out.screened+=structural.length;
 let delta=assess(q,V)-assess(p,V);out.logs.push({classical:p.name,structural:q.name,validationDifference:delta});
 if(delta>.005*(reg?std(src.map(r=>r.y))||1:1))p=q}
 selected=audited(p)}
 out.selected=selected.name;out.classes=classes;out.metric=reg?'RMSE':rl?'Estimated discounted return':'Accuracy';
 let display=v=>reg?-v:v;
 out.scores=(others.length?others:[orig, ...selected===orig?[]:[selected]]).concat(candidate('Raw ridge','Classical',fit('Classical'))).map(p=>({name:p.name,score:display(assess(p,T))}));
 out.score=display(assess(selected,T,true));out.baseline=display(assess(orig,T));out.gain=reg?out.baseline-out.score:out.score-out.baseline;
 if(reg&&out.probes)out.probes.forEach(a=>a.score*=-1);
 if(!rl){let chunk=Math.ceil(T.length/8);out.curve=[];for(let i=0;i<T.length;i+=chunk){
 let a=T.slice(i,i+chunk);out.curve.push([display(assess({...selected,fn:(x,k)=>selected.fn(x,k+i)},a)),display(assess(orig,a))])}}
 return out
}
return {parse,sample,methods,maps,run,state,measure,fidelity,model}
})();
if(typeof module!=='undefined')module.exports=Lab;
