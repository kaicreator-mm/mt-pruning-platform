"""Synthetic contract tests only, no corpus or runtime access."""
import copy,launch,admission,selector
def reject(f):
 try:f()
 except (ValueError,KeyError):return
 raise AssertionError("negative accepted")
plan=dict(status="R27_INDEPENDENTLY_REVIEWED_DIAGNOSTIC_CONTROL_ADMISSION",review_receipt_sha256="a"*64,panel_sha256="b"*64,name="128",phase="r27-main-calibration",expected_model_sha256=launch.MODELS["128"][0],model_bytes=launch.MODELS["128"][1],driver_sha256=launch.PINS["driver"],protocol_sha256=launch.PINS["protocol"],destination="/new")
plan["execution_contract_sha256"]=launch.contract_hash(plan)
r=dict(result="ACCEPT_SCOPED_DIAGNOSTIC_CONTROL_ONLY",panel_sha256=plan["panel_sha256"],execution_contract_sha256=plan["execution_contract_sha256"])
launch.validate_contract(plan,r,"a"*64)
for k,v in (("destination","/different"),("model_bytes",1),("driver_sha256","x"*64),("panel_sha256","c"*64),("name","r26e1")):
 x=dict(plan,**{k:v});reject(lambda:launch.validate_contract(x,r,"a"*64))
 x["execution_contract_sha256"]=launch.contract_hash(x);reject(lambda:launch.validate_contract(x,r,"a"*64))
reject(lambda:launch.validate_contract(plan,dict(r,result="REMEDIATE"),"a"*64))
reject(lambda:launch.validate_contract(plan,r,"d"*64))
selector.selftest();admission.selftest()
print("PASS_SYNTHETIC_CONTRACT_NEGATIVES; no live server spawn, no custody or mechanism qualification")
