"""CPU-only release preparation; never creates qualification receipts or assigns roles."""
from poi_lookup import LANGS, ROLES, PoiLookup, digest, norm

def prepare_release(candidates, trusted_receipts, historical_groups, historical_entities, *, role):
    """Trusted receipts and historical maps must come from independently verified manifests.
    historical_entities maps entity_id to (group_id, role). Returns a role-only lookup
    and a proposed next ledger; does not mutate or certify any input.
    """
    if role not in ROLES:
        raise ValueError("invalid release role")
    groups=dict(historical_groups)
    entities=dict(historical_entities)
    for eid,(gid,old_role) in entities.items():
        if not eid or not gid or old_role not in ROLES or groups.get(gid)!=old_role:
            raise ValueError("inconsistent historical ledger")
    if any(not gid or r not in ROLES for gid,r in groups.items()):
        raise ValueError("invalid historical group")
    rows=[]; receipts={}; quarantine=set(); seen=set()
    for row in candidates:
        eid=row["entity_id"]
        if not isinstance(eid,str) or not eid.strip() or eid in seen:
            raise ValueError("duplicate or missing candidate identity")
        seen.add(eid)
        receipt=trusted_receipts.get(eid)
        if receipt is None or receipt.get("status")!="ACCEPT_EXACT":
            # Unresolved names block exact matches, including qualified aliases.
            for lang,value in row.get("names",{}).items():
                if lang not in LANGS: raise ValueError("unknown language")
                quarantine.add((lang,norm(value,lang)))
            for lang,values in row.get("aliases",{}).items():
                if lang not in LANGS or not isinstance(values,list): raise ValueError("invalid aliases")
                for value in values: quarantine.add((lang,norm(value,lang)))
            continue
        gid=row["group_id"]; rr=row["role"]
        # Validate every purported admitted row, including rows for another role.
        PoiLookup([row],{eid:receipt},release_role=rr)
        if groups.setdefault(gid,rr)!=rr or entities.setdefault(eid,(gid,rr))!=(gid,rr):
            raise ValueError("historical or cross-role leakage")
        if rr==role:
            rows.append(row);receipts[eid]=receipt
    return PoiLookup(rows,receipts,sorted(quarantine),release_role=role), {
        "groups":groups,"entities":entities,"indexed_count":len(rows),
        "quarantine_alias_count":len(quarantine)
    }
