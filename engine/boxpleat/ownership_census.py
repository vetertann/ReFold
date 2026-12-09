from __future__ import annotations

from collections import Counter

from typing import Any

OTHER_OWNER_TOKENS = {"", "body", "carrier", "filler", "none", "other", "ownerless", "unknown"}

def owner_atoms(raw_owner: Any) -> list[str]:
    if raw_owner is None:
        return ["other"]
    atoms = [str(part).strip() for part in str(raw_owner).split("+")]
    atoms = [atom for atom in atoms if atom]
    return atoms or ["other"]

def owner_atom_kind(atom: str) -> str:
    text = str(atom or "").strip().lower()
    if text in OTHER_OWNER_TOKENS:
        return "other"
    if text.startswith("filler") or text.startswith("carrier"):
        return "other"
    if text.startswith("river") or ":river" in text:
        return "river"
    if ":" in text:
        return "flap"
    if text.startswith("flap") or text.startswith("leaf"):
        return "flap"
    return "other"

def owner_record(raw_owner: Any) -> dict[str, Any]:
    atoms = owner_atoms(raw_owner)
    atom_kinds = [owner_atom_kind(atom) for atom in atoms]
    kind_set = sorted(set(atom_kinds))
    has_other = "other" in kind_set
    if has_other:
        coarse_kind = "other"
    elif kind_set == ["flap"]:
        coarse_kind = "flap"
    elif kind_set == ["river"]:
        coarse_kind = "river"
    else:
        coarse_kind = "mixed_owned"
    return {
        "raw": str(raw_owner if raw_owner is not None else "other"),
        "atoms": atoms,
        "atom_kinds": atom_kinds,
        "kind": coarse_kind,
        "owned": not has_other,
        "has_other": has_other,
    }

def summarize_cycle_ownership(cycle: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(cycle, dict):
        return {
            "member_owners": [],
            "mediator_owners": [],
            "member_has_other": False,
            "mediator_has_other": False,
            "owned_only_members_and_mediators": False,
            "mediator_trace_source": "missing",
        }

    member_owners = _cycle_member_owners(cycle)
    step_owners = _cycle_step_owners(cycle)
    mediator_source = "steps"
    if not step_owners:
        step_owners = list(member_owners)
        mediator_source = "member_sequence_fallback" if member_owners else "missing"

    member_records = [owner_record(owner) for owner in member_owners]
    mediator_records = [owner_record(owner) for owner in step_owners]
    member_has_other = any(record["has_other"] for record in member_records)
    mediator_has_other = any(record["has_other"] for record in mediator_records)
    owned_only = bool(member_records or mediator_records) and not member_has_other and not mediator_has_other

    return {
        "member_owners": member_owners,
        "member_owner_records": member_records,
        "member_kind_counts": dict(Counter(record["kind"] for record in member_records)),
        "mediator_owners": step_owners,
        "mediator_owner_records": mediator_records,
        "mediator_kind_counts": dict(Counter(record["kind"] for record in mediator_records)),
        "member_has_other": member_has_other,
        "mediator_has_other": mediator_has_other,
        "includes_or_mediated_by_other": bool(member_has_other or mediator_has_other),
        "owned_only_members_and_mediators": owned_only,
        "mediator_trace_source": mediator_source,
    }

def cycle_facet_owner_map(cycle: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(cycle, dict):
        return {}
    result: dict[str, Any] = {}
    for item in cycle.get("faces") or []:
        if not isinstance(item, dict) or "face" not in item:
            continue
        face_id = str(item.get("face"))
        result[face_id] = owner_record(item.get("owner"))
    return result

def _cycle_member_owners(cycle: dict[str, Any]) -> list[str]:
    owners = cycle.get("owner_sequence")
    if isinstance(owners, list) and owners:
        return [str(owner) for owner in owners]
    result: list[str] = []
    for item in cycle.get("faces") or []:
        if isinstance(item, dict) and "owner" in item:
            result.append(str(item.get("owner")))
    return result

def _cycle_step_owners(cycle: dict[str, Any]) -> list[str]:
    result: list[str] = []
    for step in cycle.get("steps") or []:
        if not isinstance(step, dict):
            continue
        if "from_owner" in step:
            result.append(str(step.get("from_owner")))
        if "to_owner" in step:
            result.append(str(step.get("to_owner")))
    return result
