'use strict';
const $=id=>document.getElementById(id),esc=a=>String(a).replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';'),f=x=>Number(x).toFixed(3),pct=x=>(100*x).toFixed(1)+'%',opt=(v,n)=>'<option value="'+esc(v)+'">'+esc(n)+'</option>';
let data,fileName,result,active=0;
const roleMap={class:{target:'Class label'},reg:{target:'Numeric outcome'},raw:{},rl:{state:'State ID',target:'Action',reward:'Reward',next:'Next state ID'}};
const hint={class:'Use class labels for a prediction experiment. Accuracy measures label agreement.',reg:'Choose a numeric outcome. A lower test RMSE is better.',rl:'Use discrete states with consistent numeric observations. Every block must cover each state.',raw:'No outcome required. Similarity and geometry cannot measure control quality.'};
function dirty(){
 result=null;active++;$('save').disabled=true;$('error').textContent='';
 $('results').innerHTML='<div class="card empty"><small>CONFIGURATION CHANGED</small><h2>Ready to analyze '+esc(fileName)+'</h2><p>Confirm the column mapping, then select Run experiment.</p></div>'+profile()
}
function table(head,rows){return '<div class="scroll"><table><thead><tr>'+head.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'}
function profile(){return '<div class="card"><h2>Dataset preview</h2>'+table(data.cols,data.rows.slice(0,6))+'</div>'}
function fail(e){$('error').textContent=e.message;$('results').innerHTML='<div class="card warn">'+esc(e.message)+'</div>'+profile();$('save').disabled=true}
function find(re){return data.cols.findIndex(x=>re.test(x.toLowerCase()))}
function load(text,name,kind){
 let parsed=Lab.parse(text);data=parsed;fileName=name;
 $('name').innerHTML=esc(name)+'<p>'+data.rows.length.toLocaleString()+' rows · '+data.cols.length+' columns</p>';
 let y=find(/^(label|class|target|outcome|y|demand|reward|price)$/);
 $('task').value=kind||((find(/^action$/)>=0&&find(/^next_state$/)>=0&&find(/^reward$/)>=0)?'rl':y<0?'raw':new Set(data.rows.map(a=>a[y])).size>12?'reg':'class');
 setTask();dirty()
}
function setTask(){
 let task=$('task').value,rl=task==='rl',raw=task==='raw';
 let patterns={target:rl?/^action$/:/^(label|target|class|y|outcome|demand|reward|price)$/,state:/^(state|state_id)$/,next:/^next[_ ]?state(_id)?$/,reward:/^reward$/};
 $('roles').innerHTML=Object.entries(roleMap[task]).map(([k,n])=>'<label>'+n+'<select id="r'+k+'">'+data.cols.map((v,i)=>opt(i,v)).join('')+'</select></label>').join('');
 Object.keys(roleMap[task]).forEach(k=>{let i=find(patterns[k]);$('r'+k).value=i<0?data.cols.length-1:i});
 $('roles').onchange=features;$('note').textContent=hint[task];
 $('method').innerHTML=Object.entries(Lab.methods).filter(([m])=>raw?m==='geom':m!=='geom'&&(!rl||!['random','periodic'].includes(m))).map(([m,a])=>opt(m,a[0])).join('');
 $('batch').hidden=raw;$('method').value=raw?'geom':rl?'e':'compare';$('shuffle').checked=false;$('shuffleLabel').hidden=rl;
 features();describe()
}
function roles(){return Object.fromEntries(Object.keys(roleMap[$('task').value]).map(k=>[k,+$('r'+k).value]))}
function features(){
 let used=Object.values(roles()),count=0;
 $('checks').innerHTML=data.cols.map((v,i)=>{
 if(used.includes(i))return '';
 let a=data.rows.slice(0,500).map(r=>r[i]).filter(Boolean),num=a.length&&a.filter(t=>Number.isFinite(+t)).length/a.length>.8;
 let ok=num&&!/^(id|index|timestamp|time|episode|step|next_|action$|reward$|state$|label$|target$)/i.test(v)&&count++<4;
 return '<label><input type="checkbox" value="'+i+'" '+(ok?'checked':'')+(num?'':' disabled')+'> '+esc(v)+(num?'':' · nonnumeric')+'</label>'}).join('');
 countFeatures()
}
function inputs(){return [...$('checks').querySelectorAll(':checked')].map(x=>+x.value)}
function countFeatures(){$('features').querySelector('summary').textContent='Input features · '+inputs().length+' / 4'}
function describe(){let m=$('method').value;$('explain').innerHTML=Lab.methods[m][1]+(m==='fixed'?'<select id="map" aria-label="Encoding">'+Lab.maps.map(x=>opt(x,x)).join('')+'</select>':'')}
function demo(){let k=$('demo').value;load(Lab.sample(k),(k==='binary'?'class':k)+'.csv',k==='binary'?'class':k);run()}
async function upload(file){if(!file)return;try{if(file.size>10485760)throw Error('Use a CSV no larger than 10 MB.');load(await file.text(),file.name);$('demo').value='custom';$('features').open=true}catch(e){dirty();fail(e)}finally{$('file').value=''}}
function run(batch=false){
 let c={file:fileName,task:$('task').value,method:$('method').value,features:inputs(),roles:roles(),share:+$('share').value,seed:+$('seed').value,shuffle:$('shuffle').checked,map:$('map')?.value};
 let id=++active;$('error').textContent='';$('save').disabled=true;$('run').disabled=true;$('run').textContent='Computing…';
 setTimeout(()=>{try{if(id!==active)return;
 if(!$('share').checkValidity()||!$('seed').checkValidity()||!c.seed||!c.share)throw Error('Use a source share of 20–65 and seed of 1–99,999.');
 if(new Set(Object.values(c.roles)).size!==Object.keys(c.roles).length)throw Error('Choose a different column for each role.');
 result=Lab.run(data,c);
 if(batch===true){
 result.comparison=[];
 for(let key of Object.keys(Lab.methods)){
 if(['geom','fixed'].includes(key)||(c.task==='rl'&&['random','periodic'].includes(key)))continue;
 let test=key===c.method?result:Lab.run(data,{...c,method:key});
 result.comparison.push({method:Lab.methods[key][0],choice:test.selected,score:test.score,gain:test.gain});
 }}
 render(result);$('save').disabled=false
 }catch(e){fail(e)}finally{$('run').disabled=false;$('run').textContent='Run experiment  →'}},30)
}
function legend(names){return '<div class="legend">'+names.map((v,i)=>'<span style="--col:'+['#6251cb','#26a594','#a9b5d1'][i]+'">'+esc(v)+'</span>').join('')+'</div>'}
function line(curve,acc){
 let lo=Math.min(0,...curve.flat()),hi=Math.max(acc?1:.01,...curve.flat()),Y=v=>130-109*(v-lo)/(hi-lo),X=i=>42+309*i/(curve.length-1);
 return '<svg class="chart" viewBox="0 0 370 157" role="img" aria-label="Held-out scores by consecutive block">'+[0,.25,.5,.75,1].map(t=>{let v=lo+(hi-lo)*t;return '<path d="M42 '+Y(v)+'H351" stroke="#e5e9f1"/><text x="35" y="'+(Y(v)+4)+'" text-anchor="end" fill="#647287" font-size="10">'+(acc?Math.round(v*100)+'%':v.toPrecision(2))+'</text>'}).join('')+curve.map((_,i)=>'<text x="'+X(i)+'" y="150" text-anchor="middle" fill="#647287" font-size="10">'+(i+1)+'</text>').join('')+
 [1,0].map(j=>{let col=j?'#26a594':'#6251cb';return '<polyline fill="none" stroke="'+col+'" stroke-width="2.5" '+(j?'':'stroke-dasharray="5 2"')+' points="'+curve.map((a,i)=>X(i)+','+Y(a[j])).join(' ')+'"/>'+curve.map((a,i)=>'<circle cx="'+X(i)+'" cy="'+Y(a[j])+'" r="3" fill="'+col+'"><title>'+f(a[j])+'</title></circle>').join('')}).join('')+'</svg>'
}
function matrix(r){let names=r.labels.map((v,i)=>'<div class="axis" title="'+esc(v)+'">F'+(i+1)+'</div>');
 return '<div class="matrix" style="grid-template-columns:24px repeat('+names.length+',1fr)"><div></div>'+names.join('')+r.base.C.map((a,i)=>names[i]+a.map(v=>'<div class="cell" style="background:rgba('+(v<0?'220,104,64':'98,81,203')+','+(.06+.9*Math.abs(v))+');color:'+(Math.abs(v)>.65?'white':'#243759')+'">'+v.toFixed(2)+'</div>').join('')).join('')+'</div><p class="dim">'+r.labels.map((x,i)=>'F'+(i+1)+' '+esc(x)).join(' · ')+'</p>'}
function render(r){
 let {task,method}=r.config,raw=task==='raw',reg=task==='reg',rl=task==='rl',acc=task==='class',fmt=acc?pct:f;
 let order=r.scores.slice().sort((a,b)=>(a.score-b.score)*(reg?1:-1)),high=Math.max(.00001,...order.map(a=>Math.abs(a.score))),lo=Math.min(0,...order.map(a=>a.score)),hi=Math.max(0,...order.map(a=>a.score)),span=hi-lo||1;
 let selected=raw?order[0].name:r.selected;
 let stats=[['Usable rows',r.used.toLocaleString(),r.removed+' excluded · '+r.labels.length+' features'],[raw?'Highest alignment':r.metric,raw?f(order[0].score):fmt(r.score),selected],[raw?'Effective rank':reg?'RMSE reduction':'Gain vs frozen',raw?order[0].rank.toFixed(2):(r.gain>0?'+':'')+(acc?(100*r.gain).toFixed(1)+' pp':f(r.gain)),raw?'For highest alignment':'Same held-out rows']];
 let shift=r.drift.s.some(v=>v>1.5||v<.67)||r.drift.mu.some(v=>Math.abs(v)>.6);
 let next=raw?null:method==='compare'?(shift?'b':'e'):'compare';
 let insight=raw?'Distance alignment measures how closely quantum distances track standardized input distances. It cannot establish prediction accuracy or policy quality.':(method==='compare'?'Validation selected '+esc(selected)+'. ':'')+(r.gain>1e-8?'The selected approach improved on the frozen amplitude baseline. ':r.gain< -1e-8?'The frozen amplitude baseline performed better. ':'The score matched the frozen amplitude baseline. ')+(order[0].name==='Raw ridge'?'The classical control achieved the best displayed score. ':'')+(shift?'The screening block differs in scale or location from the source. ':'No large feature scale or mean change was detected. ')+(rl?'Return is estimated from logged transitions and assumes a continuing process. ':'');
 let bars=order.map(a=>'<div class="row"><span>'+esc(a.name)+'</span><div class="track" style="position:relative"><div class="bar '+(a.name===selected?'lead':a.name==='Raw ridge'?'control':'')+'" style="position:absolute;left:'+100*(Math.min(0,a.score)-lo)/span+'%;width:'+100*Math.abs(a.score)/span+'%"></div><div style="position:absolute;left:'+(-100*lo/span)+'%;height:100%;border-left:1px solid #758197"></div></div><strong>'+fmt(a.score)+'</strong></div>').join('');
 let html='<div class="between"><h2>'+esc(Lab.methods[method][0])+'</h2><span class="badge">'+($('demo').value!=='custom'?'Example data':'Your data')+'</span></div><div class="stats">'+stats.map(a=>'<div class="card"><b>'+esc(a[0])+'</b><div class="metric">'+esc(a[1])+'</div><p class="dim">'+esc(a[2])+'</p></div>').join('')+'</div>';
 if(r.comparison){
 let all=r.comparison,limit=Math.max(...all.map(a=>Math.abs(a.gain)),.00001);
 html+='<div class="card"><h2>Algorithm comparison</h2><p class="dim">Change relative to frozen amplitude · positive values are better</p>'+all.map(a=>'<div class="row"><span>'+esc(a.method.split(' · ')[0])+'</span><div class="track" style="position:relative"><div class="bar" style="position:absolute;left:'+(50+Math.min(a.gain,0)*50/limit)+'%;width:'+Math.abs(a.gain)*50/limit+'%;background:'+(a.gain>=0?'#087869':'#cb643c')+'"></div><div style="width:1px;background:#8393ae;position:absolute;left:50%;height:100%"></div></div><strong>'+(acc?(100*a.gain).toFixed(1)+' pp':f(a.gain))+'</strong></div>').join('')+table(['Algorithm','Choice',r.metric],all.map(a=>[a.method,a.choice,fmt(a.score)]))+'<p class="dim">Same test rows for all methods. The top cards and details below describe the currently selected method. Use a new test set after comparing.</p></div>'}
 html+='<div class="card"><div class="between"><h2>'+(raw?'Map geometry':'Held-out comparison')+'</h2><span class="dim">'+esc(r.metric)+' · '+(reg?'lower':'higher')+' is better</span></div>'+legend([raw?'Highest alignment':'Selected',...raw?[]:['Raw ridge']])+bars+'<div class="insight"><b>What the results suggest</b><br>'+insight+(next?'<br><button class="link" id="next">Try '+esc(Lab.methods[next][0])+' →</button>':'')+'</div></div>';
 html+='<div class="split"><div class="card">'+(r.curve?'<h2>Test blocks</h2>'+legend(['Selected','Frozen amplitude'])+line(r.curve,acc)+'<p class="dim">Consecutive test groups · no training updates</p>':rl?'<h2>Transition coverage</h2>'+table(['Block','Pairs','Coverage'],r.coverage.map(([a,b],i)=>[['Source','Screen','Validate','Audit','Test'][i],a+'/'+b,pct(a/b)]))+'<p>Estimated test-model optimum '+f(r.optimal)+'</p>':'<h2>State diversity</h2>'+table(['Encoding','Rank','Fidelity'],r.geometry.map(g=>[g.name,f(g.rank),f(g.overlap)])))+'</div><div class="card"><h2>Source correlation</h2>'+matrix(r)+'</div></div>';
 html+='<div class="card"><h2>Feature shift</h2>'+table(['Feature','Source mean','Source SD¹','Mean shift (SD)','Scale ratio¹'],r.labels.map((x,i)=>[x,f(r.base.mu[i]),f(r.base.s[i]),f(r.drift.mu[i]),f(r.drift.s[i])]))+'<p class="dim">Screening versus source. ¹ Constant features use a scale divisor of 1.</p></div>';
 if(!raw)html+='<div class="card"><h2>Evaluation details</h2><p>Source / screen / validation / audit / test &nbsp; '+r.sizes.join(' / ')+'</p><p>Frozen amplitude on test · '+fmt(r.baseline)+'</p>'+(r.screened?'<p>Screened '+r.screened+' candidates</p>':'')+(r.probes?table(['Screening probe',r.metric],r.probes.map(a=>[a.name,fmt(a.score)])):'')+r.logs.map(a=>'<div class="insight">'+Object.entries(a).map(([k,v])=>esc(k.replace(/[A-Z]/g,l=>' '+l.toLowerCase()))+' <b>'+esc(typeof v==='number'?f(v):v)+'</b>').join(' · ')+'</div>').join('')+(rl?'<details><summary>Selected actions</summary>'+table(['State ID','Action'],r.states.map((s,i)=>[s,r.actions[i]]))+'</details>':'<details><summary>First 20 test predictions</summary>'+table(['Actual','Predicted'],r.observations.slice(0,20))+'</details>')+'</div>';
 html+='<div class="card"><h2>Quantum geometry</h2>'+table(['Encoding','Alignment','Effective rank','Mean fidelity','Collision rate'],r.geometry.map(a=>[a.name,f(a.score),f(a.rank),f(a.overlap),pct(a.collisions)]))+'<p class="dim">Up to 64 screening rows. A collision means fidelity above 0.99 at standardized distance above 1.</p></div><p class="dim">Offline prototype · four simulated qubits with fixed circuit angles and ridge readout. See Method guide for differences from the paper. Reusing test results to tune settings makes comparisons exploratory.</p>';
 $('results').innerHTML=html;if(next)$('next').onclick=()=>{$('method').value=next;describe();run()}
}
function modal(html){$('content').innerHTML=html;$('modal').showModal()}
$('preview').onclick=()=>modal(profile());
$('close').onclick=()=>$('modal').close();
function download(name,bytes,type){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([bytes],{type}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)}
$('save').onclick=()=>{
 modal('<h2>Export results</h2><p>JSON includes settings, column names, scores and test predictions or actions. Keep it private if your data is sensitive.</p><br><button id="json">Full JSON</button> <button id="csv">Score table CSV</button> <button id="print">Print / PDF</button>');
 $('json').onclick=()=>download('experiment.json',JSON.stringify(result,null,2),'application/json');
 $('csv').onclick=()=>download('scores.csv','Method,'+result.metric+'\n'+(result.comparison||result.scores).map(a=>'"'+(a.method||a.name)+'",'+a.score).join('\n'),'text/csv');
 $('print').onclick=()=>{$('modal').close();window.print()}
};
$('file').onchange=e=>upload(e.target.files[0]);$('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('drag')};
$('drop').ondragleave=()=>$('drop').classList.remove('drag');$('drop').ondrop=e=>{e.preventDefault();$('drop').classList.remove('drag');upload(e.dataTransfer.files[0])};
$('task').onchange=setTask;$('method').onchange=describe;$('checks').onchange=countFeatures;
document.querySelector('aside').addEventListener('change',e=>{if(!['file','demo'].includes(e.target.id))dirty()});
$('batch').onclick=()=>run(true);$('run').onclick=()=>run();$('demo').onchange=demo;
$('manual').innerHTML='<h1>Method guide</h1><p>Choose the question your data can answer.</p><div class="card"><h2>Choose a task</h2>'+Object.entries(hint).map(([k,v])=>'<p><b>'+({class:'Classification',reg:'Regression',raw:'Geometry',rl:'Finite-state RL'})[k]+'</b> · '+v+'</p>').join('')+'<p>Use 1–4 numeric features. The first 40% of rows fit the source. Remaining rows form equal screening, validation, audit and test blocks. No shuffling by default. Place healthy data first and changed data after it. Use independent trajectories for RL and avoid crossing episodes at split boundaries.</p></div><div class="card"><h2>What runs here</h2><p>These are offline teaching implementations. The website uses an exact four-qubit statevector, two fixed rotation and CNOT layers, and a ridge readout. The original V5-E Python studies, with learned gates and benchmark protocols, are included in the research folder. No PPO training, physical-device execution or guaranteed policy recovery takes place in this browser.</p></div>'+Object.values(Lab.methods).map(([a,b])=>'<div class="card"><h2>'+a+'</h2><p>'+b+'</p></div>').join('')+'<div class="card"><h2>Interpreting results</h2><p>Higher accuracy, lower RMSE and higher model-estimated discounted return are preferable. Logged data may miss actions, so estimates can be biased. Missing pairs receive the lowest observed reward and a self-loop. Compare against raw ridge before attributing any gain to the encoding. Distance alignment is descriptive only.</p></div>';
for(let k of ['work','guide'])$(k).onclick=()=>{$('desk').hidden=k!=='work';$('manual').hidden=k==='work';$('guide').classList.toggle('on',k==='guide');$('work').classList.toggle('on',k==='work');window.scrollTo(0,0)};
demo();
