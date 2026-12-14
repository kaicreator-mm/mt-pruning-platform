/* Synthetic toy diagnostic, no model training or external data. Run with node. */
function run(){
 const D=4, F=12, seeds=[17,29,43], ridge=.01;
 function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return (s+.5)/4294967296}}
 function dataset(seed,n,shift){let r=rng(seed);const noise=()=> (r()+r()+r()+r()-2)*1.73205;return Array.from({length:n},()=>{const y=Array.from({length:D},()=>r()<.5?-1:1), a=y.map(v=>v+.85*noise()), b=y.map(v=>v+.40*noise()), c=y.map(v=>shift?-v+.35*noise():v+.35*noise());const h=a.concat(b,c);const delta=a.map((v,i)=>.65*b[i]+.35*c[i]-1.15*v);return {y,a,h,delta,loop:a.map((v,i)=>v+.5*delta[i])}})}
 function solve(A,b){const m=A.map((x,i)=>x.slice().concat(b[i]));for(let i=0;i<m.length;i++){let k=i;for(let j=i+1;j<m.length;j++)if(Math.abs(m[j][i])>Math.abs(m[k][i]))k=j;[m[i],m[k]]=[m[k],m[i]];const p=m[i][i];if(Math.abs(p)<1e-12)throw Error("singular");m[i]=m[i].map(v=>v/p);for(let j=0;j<m.length;j++)if(j!==i){let q=m[j][i];m[j]=m[j].map((v,k)=>v-q*m[i][k]);}}return m.map(x=>x.at(-1))}
 function fit(rows,fn){let k=fn(rows[0]).length;let a=Array.from({length:k},(_,i)=>Array.from({length:k},(_,j)=>rows.reduce((s,r)=>s+fn(r)[i]*fn(r)[j],0)/rows.length+(i===j?ridge:0)));return Array.from({length:D},(_,i)=>solve(a,Array.from({length:k},(_,j)=>rows.reduce((s,r)=>s+fn(r)[j]*(r.y[i]-r.a[i]),0)/rows.length)))}
 const predict=(r,w,fn)=>r.a.map((v,i)=>v+w[i].reduce((s,x,j)=>s+x*fn(r)[j],0));
 function metric(rows,fn){let err=0,ok=0,all=0;for(let r of rows){let p=fn(r);let hits=p.map((v,i)=>Math.sign(v)===r.y[i]);ok+=hits.filter(Boolean).length;all+=hits.every(Boolean);err+=p.reduce((s,v,i)=>s+(v-r.y[i])**2,0)}return {mse:err/(rows.length*D),bit_accuracy:ok/(rows.length*D),exact:all/rows.length}}
 let results=[];
 for(let seed of seeds){let train=dataset(seed,512,false),test=dataset(seed+1000,256,false),shift=dataset(seed+2000,256,true);let d=r=>r.delta,h=r=>r.h,w=fit(train,d),v=fit(train,h);const zero=Array.from({length:D},()=>Array(D).fill(0));if(!test.every(r=>predict(r,zero,d).every((x,i)=>Object.is(x,r.a[i]))))throw Error("zero parity");for(let [split,rows] of [["iid",test],["shift",shift]])for(let [arm,fn] of [["base",r=>r.a],["fixed_half",r=>r.loop],["delta_adapter",r=>predict(r,w,d)],["state_adapter",r=>predict(r,v,h)]])results.push({seed,split,arm,...metric(rows,fn)});}
 return {scope:"synthetic linear state-correction toy only; no Hy-MT3 weights or text or real model training",seeds,train_per_seed:512,eval_per_split:256,ridge,zero_initial_identity:true,results};
}
console.log(JSON.stringify(run(),null,2));
