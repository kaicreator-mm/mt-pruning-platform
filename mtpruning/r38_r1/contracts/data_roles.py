"""Fail-closed data binding shared by R38-R1 tasks.
Candidate reservation is not admission. This validator checks submitted receipts and
structural identity, not the truth of legal, linguistic, or custody attestations.
"""
from __future__ import annotations
from collections import Counter
import re

DIRECTIONS = frozenset(("zh-my", "my-zh"))
ROLES = frozenset(("fit", "calibration", "selection", "screen", "pilot", "fresh", "retention"))
CORE_EVAL = {"pilot":8,"fresh":32,"retention":16}
SHA = re.compile(r"^[a-f0-9]{64}$")
RECEIPTS=("provenance_ref","independent_review_ref","history_clearance_ref","custody_exclusion_ref","binding_ref")

class ContractError(ValueError):
    pass

def fail(msg):
    raise ContractError(msg)

def valid_hash(v):
    return isinstance(v,str) and SHA.fullmatch(v) is not None

def _required(rows):
    counts=Counter((r["phase"],r["role"],r["direction"]) for r in rows)
    for d in DIRECTIONS:
        n=counts[("core","fit",d)]
        if not 32<=n<=128:
            fail(f"core fit {d} count {n} outside 32..128")
        for role,n in CORE_EVAL.items():
            if counts[("core",role,d)]!=n:
                fail(f"core {role} {d} count mismatch")
        for role in ("calibration","selection"):
            if counts[("core",role,d)]==0:
                fail(f"core {role} {d} must be explicitly bound")
    return counts

def validate_frozen_roles(rows, *, optional_requirements=None):
    """Validate exact fully admitted bindings across all phases. No candidate may pass.
    optional_requirements maps (phase,role,direction) to pre-frozen exact counts.
    It must be provided by a caller if an optional phase is present. This is not a
    cryptographic verifier of referenced receipts; verify authority/content/currentness upstream.
    """
    rows=list(rows)
    if not rows:fail("no role bindings")
    groups=set(); identities={}; texts={}
    for r in rows:
        if r.get("status")!="ADMITTED_RESEARCH":
            fail("unadmitted row")
        if r.get("role") not in ROLES or r.get("direction") not in DIRECTIONS:
            fail("invalid role/direction")
        for k in ("group","source_id","phase"):
            if not isinstance(r.get(k),str) or not r[k].strip():fail("missing "+k)
        if r["group"] in groups:fail("source group reused: "+r["group"])
        groups.add(r["group"])
        if r["source_id"] in identities:fail("source identity reused: "+r["source_id"])
        identities[r["source_id"]]=r["group"]
        if r.get("protected") is not False:fail("protected or unknown source")
        if r.get("role")!="fit" and r.get("train_allowed") is not False:
            fail("non-fit cannot train")
        if r.get("role")=="fit" and r.get("train_allowed") is not True:
            fail("fit missing training permission")
        for k in RECEIPTS:
            if not isinstance(r.get(k),str) or not r[k].strip():fail("missing "+k)
        # Include source, reference and actual target where applicable. Both source
        # and target are checked across all roles and both directions.
        for k in ("source_sha256","reference_sha256","source_normalized_sha256","reference_normalized_sha256"):
            if not valid_hash(r.get(k)):fail("invalid "+k)
        if r["role"]=="fit":
            for k in ("target_sha256","target_normalized_sha256"):
                if not valid_hash(r.get(k)):fail("invalid "+k)
        for k,v in r.items():
            if k in {"source_sha256","reference_sha256","source_normalized_sha256","reference_normalized_sha256","target_sha256","target_normalized_sha256"}:
                if not valid_hash(v):fail("invalid "+k)
                existing=texts.setdefault(v,r["group"])
                if existing!=r["group"]:fail("exact/reverse/normalized text reuse")
    counts=_required(rows)
    extra={k:v for k,v in counts.items() if k[0]!="core"}
    req={} if optional_requirements is None else dict(optional_requirements)
    if extra!=req:fail("optional roles missing exact JIT requirements or count mismatch")
    return {"groups":len(groups),"counts":[{"phase":k[0],"role":k[1],"direction":k[2],"count":v} for k,v in sorted(counts.items())]}

def validate_public_reservation(p):
    """Validate only candidate roles. Deliberately never promotes rows."""
    if p.get("status")!="ACTUAL_CANDIDATE_POOL_NOT_QUALIFIED" or p.get("counts",{}).get("admitted")!=0:
        fail("candidate pool cannot be qualified")
    rows=list(p["candidates"])+list(p["reserve"])
    groups={g["group"]:set(g["rows"]) for g in p["groups"]}
    if len(groups)!=len(p["groups"]):fail("duplicate group")
    allmembers=[row for g in p["groups"] for row in g["rows"]]
    if len(set(allmembers))!=len(allmembers):fail("duplicate component member")
    if len(rows)!=len(groups) or set(r["group"] for r in rows)!=set(groups):
        fail("groups missing or assigned twice")
    if len({r["group"] for r in rows})!=len(rows):fail("role collision")
    for r in rows:
        if r["row"] not in groups[r["group"]]:fail("representative not in component")
        if r.get("status") not in ("CANDIDATE_ONLY","UNASSIGNED_EVALUATION_ONLY_CANDIDATE"):
            fail("candidate unexpectedly admitted")
        for key in ("my_sha256","zh_sha256","my_normalized_sha256","zh_normalized_sha256"):
            if not valid_hash(r.get(key)):fail("invalid "+key)
    rawnorm={}
    for r in rows:
        for key in ("my_normalized_sha256","zh_normalized_sha256"):
            old=rawnorm.setdefault(r[key],r["group"])
            if old!=r["group"]:fail("normalized exact collision across groups")
    actual=Counter((r["phase"],r["role"],r["direction"]) for r in p["candidates"])
    wanted={(r["phase"],r["role"],r["direction"]):r["count"] for r in p["plans"]}
    if len(wanted)!=len(p["plans"]) or actual!=wanted:
        fail("role quota mismatch")
    if any(role=="fit" for _,role,_ in wanted):
        fail("evaluation candidate source cannot be allocated to fit")
    return {"candidate_groups":len(groups),"assigned":len(p["candidates"]),"reserve":len(p["reserve"]),"admitted":0}

# The activation changes timing of actual private custody, not the public
# research role isolation gate. This is a separate, explicitly pending
# structural validation entry. It never admits data or asserts private proof.
PENDING_RESEARCH_STATUS = "FINAL_RESEARCH_BINDING_PENDING_INDEPENDENT_A01_ACCEPTANCE"
CUSTODY_DEFERRED = "DEFERRED_TO_Q02_NOT_ESTABLISHED"

def validate_pending_research_roles(rows, *, authority_ref, optional_requirements=None):
    if not isinstance(authority_ref,str) or not authority_ref.strip():
        fail("missing active qualification authority")
    rows=list(rows)
    for r in rows:
        if r.get("status")!=PENDING_RESEARCH_STATUS:
            fail("invalid pending research status")
        if r.get("qualification_authority_ref")!=authority_ref:
            fail("unbound qualification authority")
        if r.get("private_custody_status")!=CUSTODY_DEFERRED:
            fail("private custody must not be falsely established")
        if r.get("protected_classification")!="KNOWN_NONPRIVATE_RESEARCH_SOURCE":
            fail("unknown/known protected research source")
        if r.get("custody_exclusion_ref")!=authority_ref:
            fail("missing scoped deferral ref")
        if r.get("source_corpus")=="OmniL2L":
            if r.get("role")=="fit" or r.get("train_allowed") is not False:
                fail("OmniL2L evaluation-only")
            if r.get("allowed_use")!="INTERNAL_NONTRAINING_RESEARCH_EVALUATION":
                fail("OmniL2L use restriction")
            if r.get("raw_redistribution_allowed") is not False:
                fail("OmniL2L raw redistribution forbidden")
    # Call the existing structural checker on ephemeral copies only; the
    # status translation is not a data admission and cannot change input.
    result=validate_frozen_roles([dict(r,status="ADMITTED_RESEARCH") for r in rows],
                                 optional_requirements=optional_requirements)
    return dict(result,status="STRUCTURAL_BINDING_PASS_PENDING_INDEPENDENT_ACCEPTANCE",
                new_admitted=0,private_custody_status=CUSTODY_DEFERRED)
