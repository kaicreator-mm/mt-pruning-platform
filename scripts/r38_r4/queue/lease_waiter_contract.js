// CPU-only contract tests for a proposed shared lease controller classification.
// NOT a live lease manager, not an execution authorization or a replacement for real resource checks.
// Registry is assumed to originate from a trusted lease-manager-owned registration.
// In deployment identity fields must be collected by the lease manager itself, not accepted from a requester.
function classify(p,registration){
 if(!registration)return "UNKNOWN_COMPUTE";
 const keys=["pid","startTicks","uid","parentPid","parentStartTicks","cgroup","sourcePath","sourceSha256","argvSha256","invocation"];
 if(keys.some(k=>p[k]===undefined||registration[k]===undefined||p[k]!==registration[k]))return "UNKNOWN_COMPUTE";
 if(p.role!=="controller"||registration.role!=="controller"||p.state!=="WAITING_RESOURCE"||p.live!==true||p.hasComputeChild!==false)return "UNKNOWN_COMPUTE";
 return "REGISTERED_WAITING_CONTROLLER";
}
function assess(s,registry){
 if(!Array.isArray(s.processes)||s.processInventoryComplete!==true)return "HOLD_INVENTORY";
 if(s.lease!==null||s.locksAllFree!==true||s.gpuUsedMiB!==0||s.gpuApps!==0||s.activeComputeUnits!==0)return "HOLD_RESOURCE";
 if(!Number.isFinite(s.freeBytes)||s.freeBytes<12*2**30||!Number.isFinite(s.load1)||s.load1>=6)return "HOLD_CAPACITY";
 for(const p of s.processes){
  const r=registry.find(x=>x.pid===p.pid);
  if(classify(p,r)!=="REGISTERED_WAITING_CONTROLLER")return "HOLD_PROCESS";
 }
 return "ELIGIBLE_FOR_EXISTING_ATOMIC_LEASE_ACQUISITION";
}
const p={pid:265148,startTicks:1000,uid:1000,parentPid:214622,parentStartTicks:900,cgroup:"/registered-queue",sourcePath:"/registered/numeric.py",sourceSha256:"pinned",argvSha256:"exact-controller-argv",invocation:"exact-invocation",role:"controller",state:"WAITING_RESOURCE",live:true,hasComputeChild:false};
const reg={...p};
const base={processes:[p],processInventoryComplete:true,lease:null,locksAllFree:true,gpuUsedMiB:0,gpuApps:0,activeComputeUnits:0,freeBytes:134677966848,load1:.02};
const eligible="ELIGIBLE_FOR_EXISTING_ATOMIC_LEASE_ACQUISITION";
const fixtures=[
 ["registered_waiter",{},[reg],eligible],
 ["empty_process_inventory",{processes:[]},[],eligible],
 ["unregistered_waiter",{},[],"HOLD_PROCESS"],
 ["pid_reuse",{processes:[{...p,startTicks:1001}]},[reg],"HOLD_PROCESS"],
 ["wrong_parent",{processes:[{...p,parentPid:9}]},[reg],"HOLD_PROCESS"],
 ["parent_reused",{processes:[{...p,parentStartTicks:901}]},[reg],"HOLD_PROCESS"],
 ["changed_source",{processes:[{...p,sourceSha256:"changed"}]},[reg],"HOLD_PROCESS"],
 ["wrong_invocation",{processes:[{...p,invocation:"other"}]},[reg],"HOLD_PROCESS"],
 ["wrong_cgroup",{processes:[{...p,cgroup:"/other"}]},[reg],"HOLD_PROCESS"],
 ["worker_argument",{processes:[{...p,role:"worker",argvSha256:"worker-argv"}]},[reg],"HOLD_PROCESS"],
 ["controller_submitting",{processes:[{...p,state:"SUBMITTING_ONCE"}]},[reg],"HOLD_PROCESS"],
 ["compute_child",{processes:[{...p,hasComputeChild:true}]},[reg],"HOLD_PROCESS"],
 ["extra_unknown_process",{processes:[p,{...p,pid:999,role:"worker"}]},[reg],"HOLD_PROCESS"],
 ["missing_identity",{processes:[{...p,argvSha256:undefined}]},[reg],"HOLD_PROCESS"],
 ["incomplete_inventory",{processInventoryComplete:false},[reg],"HOLD_INVENTORY"],
 ["gpu_memory",{gpuUsedMiB:32},[reg],"HOLD_RESOURCE"],
 ["gpu_app",{gpuApps:1},[reg],"HOLD_RESOURCE"],
 ["held_lock",{locksAllFree:false},[reg],"HOLD_RESOURCE"],
 ["active_lease",{lease:{holder:"other"}},[reg],"HOLD_RESOURCE"],
 ["active_compute_unit",{activeComputeUnits:1},[reg],"HOLD_RESOURCE"],
 ["low_disk",{freeBytes:11*2**30},[reg],"HOLD_CAPACITY"],
 ["busy_cpu",{load1:6},[reg],"HOLD_CAPACITY"],
 ["unknown_gpu",{gpuUsedMiB:null},[reg],"HOLD_RESOURCE"],
 ["stale_controller",{processes:[{...p,live:false}]},[reg],"HOLD_PROCESS"]
];
const rows=fixtures.map(([id,delta,registry,expected])=>({id,expected,actual:assess({...base,...delta},registry)}));
console.log(JSON.stringify({scope:"PROPOSED_LEASE_CLASSIFICATION_CONTRACT_CPU_ONLY",rows,pass:rows.filter(x=>x.actual===x.expected).length}));
