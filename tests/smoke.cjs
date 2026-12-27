const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const lab=require('../engine.js');
let total=0;
for (const task of ['class','reg','raw','rl']) {
 const input=lab.parse(fs.readFileSync(path.join(__dirname,'../examples/'+task+'.csv'),'utf8'));
 const config={
   seed:42,share:40,task,map:'Angle',
   roles:task==='rl'?{state:0,target:1,reward:2,next:3}:task==='raw'?{}:{target:4},
   features:task==='rl'?[4,5]:[0,1,2,3]
 };
 for(const method of Object.keys(lab.methods)) {
   if((task==='raw')!==(method==='geom'))continue;
   if(task==='rl'&&['random','periodic'].includes(method))continue;
   const result=lab.run(input,{...config,method});
   assert.equal(result.used,1200);
   assert.deepEqual(result.sizes,[480,180,180,180,180]);
   assert.ok(result.scores.every(a=>Number.isFinite(a.score)));
   assert.ok(result.geometry.every(a=>a.rank>=.9999&&a.rank<=16.001));
   if(task==='rl'){
     assert.ok(result.score<=result.optimal+.0001);
     assert.ok(result.coverage.every(([n,k])=>n===k));
   }
   if(method==='e'&&task==='class'){
     assert.equal(result.score,143/180);
     // Hold out labels in the last block. Selection and audit must be unchanged.
     const other=structuredClone(input);
     other.rows.slice(-180).forEach(row=>row[4]=String(1-Number(row[4])));
     const repeat=lab.run(other,{...config,method});
     assert.deepEqual(repeat.logs,result.logs);
     assert.equal(repeat.selected,result.selected);
     assert.ok(Math.abs(repeat.score+result.score-1)<1e-10);
   }
   total++;
 }
}
for(const name of lab.maps){
 const s=lab.state([.2,-1,.7,2],name);
 assert.ok(Math.abs(lab.fidelity(s,s)-1)<1e-10);
 assert.ok(lab.measure(s).every(v=>Math.abs(v)<=1.00001));
}
assert.throws(()=>lab.parse('x,x\n0,1'),/unique/);
assert.throws(()=>lab.parse('x,y\n0,1,2'),/unequal/);
assert.equal(lab.parse('a;b\r\n'+Array(100).fill('"a;b";2').join('\r\n')).rows[0][0],'a;b');
console.log(total+' task/method combinations passed, including held-out isolation, state normalization, coverage and CSV checks.');
