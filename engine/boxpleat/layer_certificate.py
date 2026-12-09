from __future__ import annotations

from typing import Any, Iterable

from .fold_coherence import active_mv_face_coherence

PAIR_MAPS = {
    "taco_taco": ((0, 2), (1, 3), (1, 2), (0, 3), (0, 1), (2, 3)),
    "taco_tortilla": ((0, 2), (0, 1), (1, 2)),
    "tortilla_tortilla": ((0, 2), (1, 3)),
    "transitivity": ((0, 1), (1, 2), (2, 0)),
}

VALID_STATES = {
    "taco_taco": {
        "111112", "111121", "111222", "112111", "121112", "121222", "122111", "122212",
        "211121", "211222", "212111", "212221", "221222", "222111", "222212", "222221",
    },
    "taco_tortilla": {"112", "121", "212", "221"},
    "tortilla_tortilla": {"11", "22"},
    "transitivity": {"112", "121", "122", "211", "212", "221"},
}

def check_layer_order_certificate(
    payload: dict[str, Any],
    layer_order: Iterable[int],
    *,
    pair_orders: Iterable[dict[str, Any]] = (),
    constraints: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Verify an emitted total order without invoking the layer solver."""

    faces = payload.get("faces_vertices", [])
    face_count = len(faces) if isinstance(faces, list) else 0
    order = [int(face) for face in layer_order]
    errors: list[dict[str, Any]] = []
    if len(order) != face_count or set(order) != set(range(face_count)):
        errors.append(
            {
                "type": "invalid_face_permutation",
                "face_count": face_count,
                "order_count": len(order),
            }
        )
        rank = {}
    else:
        rank = {face: index for index, face in enumerate(order)}

    coherence = active_mv_face_coherence(payload)
    if not coherence["valid"]:
        errors.append(
            {
                "type": "incoherent_active_mv_face_complex",
                "invalid_active_mv_edge_count": coherence["invalid_active_mv_edge_count"],
            }
        )

    checked_pairs = 0
    for item in pair_orders:
        pair = item.get("faces", [])
        assignment = item.get("assignment")
        if not _valid_faces(pair, 2, face_count) or assignment not in {1, 2}:
            errors.append({"type": "invalid_pair_order", "pair_order": item})
            continue
        checked_pairs += 1
        actual = _relative_order(rank, int(pair[0]), int(pair[1]))
        if actual != int(assignment):
            errors.append(
                {
                    "type": "pair_order_violation",
                    "faces": [int(pair[0]), int(pair[1])],
                    "expected": int(assignment),
                    "actual": actual,
                }
            )

    counts = {name: 0 for name in PAIR_MAPS}
    for item in constraints:
        kind = str(item.get("type"))
        members = item.get("faces", [])
        pair_map = PAIR_MAPS.get(kind)
        if pair_map is None or not _valid_faces(members, 1 + max(max(pair) for pair in pair_map), face_count):
            errors.append({"type": "invalid_layer_constraint", "constraint": item})
            continue
        counts[kind] += 1
        state = "".join(
            str(_relative_order(rank, int(members[left]), int(members[right])))
            for left, right in pair_map
        )
        if state not in VALID_STATES[kind]:
            errors.append(
                {
                    "type": "layer_constraint_violation",
                    "constraint_type": kind,
                    "faces": [int(face) for face in members],
                    "state": state,
                }
            )

    return {
        "valid": not errors,
        "checker": "independent_total_order_valid_state_checker",
        "face_count": face_count,
        "checked_pair_order_count": checked_pairs,
        "constraint_counts": counts,
        "error_count": len(errors),
        "errors": errors[:16],
    }

def _valid_faces(raw: Any, count: int, face_count: int) -> bool:
    return (
        isinstance(raw, (list, tuple))
        and len(raw) == count
        and all(isinstance(face, int) and 0 <= face < face_count for face in raw)
    )

def _relative_order(rank: dict[int, int], left: int, right: int) -> int:
    if left not in rank or right not in rank or left == right:
        return 0
    return 1 if rank[left] > rank[right] else 2

LAYER_CERTIFICATE_SCHEMA = "p57.layer_certificate.v2"

def _certificate_bytes(value: Any) -> bytes:
    import json
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

def _certificate_sha256(value: Any) -> str:
    from hashlib import sha256
    return sha256(_certificate_bytes(value)).hexdigest()

def certificate_ledger(
    payload: dict[str, Any], provenance: Any = None, *, overlap_pairs: Iterable,
    fixed_orders: Iterable, constraints: Iterable,
) -> dict[str, Any]:
    """Snapshot the COMPLETE fresh geometry inputs, before writing any proof.

    The caller owns completeness: generate these inputs with uncapped geometry,
    resolved hazards and all source orders. Keep this ledger outside the artifact.
    An artifact's own copy of a ledger is not an independent trust anchor.
    """
    import json
    rows = dict(
        face_count=len(payload["faces_vertices"]),
        binding=dict(signed_fold_sha256=_certificate_sha256(payload),
                     provenance_sha256=_certificate_sha256(provenance)),
        overlap_pairs=[list(pair) for pair in overlap_pairs],
        fixed_orders=[list(row) for row in fixed_orders],
        constraints=[row.to_dict() if hasattr(row, "to_dict") else row for row in constraints],
    )
    # JSON normalization also detaches mutable lists and rejects NaNs.
    return json.loads(_certificate_bytes(rows))

def make_layer_certificate(
    payload: dict[str, Any], provenance: Any = None, *, order: Iterable[int],
    overlap_pairs: Iterable, fixed_orders: Iterable, constraints: Iterable,
    input_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build the versioned proof; admission still requires independent replay."""
    result = dict(schema=LAYER_CERTIFICATE_SCHEMA,
                  **certificate_ledger(payload, provenance, overlap_pairs=overlap_pairs,
                                       fixed_orders=fixed_orders, constraints=constraints),
                  order=list(order))
    if input_hashes is not None:
        result["input_hashes"] = dict(input_hashes)
    return result

def _proof_failure(kind: str, **details: Any) -> dict[str, Any]:
    return dict(valid=False, checker="independent_compact_total_order_v2", face_count=0,
                checked_pair_order_count=0, constraint_counts={}, error_count=1,
                errors=[dict(type=kind, **details)])

def verify_layer_certificate(
    payload: dict[str, Any], certificate: Any, *, provenance: Any = None,
    expected_ledger: dict[str, Any] | None = None,
    expected_certificate_sha256: str | None = None,
    expected_input_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Replay V2 without a solver, failing closed on missing or stale evidence.

    Completeness is anchored to a trusted fresh-input ledger or the exact digest
    of a proof already validated against that ledger, supplied OUTSIDE the file.
    A strict permutation entails canonical transitivity for every face triple.
    Explicit supplemental tables (including transitivity) are always replayed.
    """
    try:
        if not isinstance(certificate, dict):
            return _proof_failure("malformed_certificate")
        if certificate.get("schema") != LAYER_CERTIFICATE_SCHEMA:
            return _proof_failure("unknown_certificate_version")
        required = {"schema", "face_count", "binding", "order", "overlap_pairs", "fixed_orders", "constraints"}
        if not required <= certificate.keys():
            return _proof_failure("missing_certificate_fields")
        if expected_ledger is None and expected_certificate_sha256 is None:
            return _proof_failure("missing_trusted_completeness_anchor")
        if expected_certificate_sha256 is not None and _certificate_sha256(certificate) != expected_certificate_sha256:
            return _proof_failure("certificate_digest_mismatch")
        n = len(payload["faces_vertices"])
        binding = dict(signed_fold_sha256=_certificate_sha256(payload),
                       provenance_sha256=_certificate_sha256(provenance))
        if certificate["binding"] != binding:
            return _proof_failure("stale_certificate_binding")
        if expected_input_hashes is not None and certificate.get("input_hashes") != expected_input_hashes:
            return _proof_failure("stale_input_file_binding")
        if expected_ledger is not None:
            keys = ("face_count", "binding", "overlap_pairs", "fixed_orders", "constraints")
            if any(key not in expected_ledger or certificate[key] != expected_ledger[key] for key in keys):
                return _proof_failure("incomplete_or_altered_ledger")
        if type(certificate["face_count"]) is not int or certificate["face_count"] != n:
            return _proof_failure("invalid_face_count")
        order = certificate["order"]
        if (not isinstance(order, list) or any(type(f) is not int for f in order)
                or len(order) != n or set(order) != set(range(n))):
            return _proof_failure("invalid_face_permutation")
        rank = {face: index for index, face in enumerate(order)}
        pairs, fixed, constraints = (certificate[key] for key in ("overlap_pairs", "fixed_orders", "constraints"))
        if not all(isinstance(rows, list) for rows in (pairs, fixed, constraints)):
            return _proof_failure("malformed_certificate_rows")
        def faces_valid(faces, count):
            return (isinstance(faces, list) and len(faces) == count
                    and all(type(f) is int and 0 <= f < n for f in faces))
        seen = set()
        for pair in pairs:
            if not faces_valid(pair, 2) or pair[0] >= pair[1] or tuple(pair) in seen:
                return _proof_failure("invalid_overlap_pair")
            seen.add(tuple(pair))
        for row in fixed:
            if (not isinstance(row, list) or len(row) != 3 or not faces_valid(row[:2], 2)
                    or row[0] == row[1] or type(row[2]) is not int or row[2] not in (1, 2)):
                return _proof_failure("invalid_fixed_order")
            if _relative_order(rank, row[0], row[1]) != row[2]:
                return _proof_failure("pair_order_violation", faces=row[:2])
        counts = {kind: 0 for kind in PAIR_MAPS}
        for row in constraints:
            if not isinstance(row, dict):
                return _proof_failure("invalid_layer_constraint")
            kind, faces = row.get("type"), row.get("faces")
            custom = row.get("valid_states")
            if kind in PAIR_MAPS:
                pair_map = PAIR_MAPS[kind]
                if not faces_valid(faces, 1 + max(max(pair) for pair in pair_map)):
                    return _proof_failure("invalid_layer_constraint")
                local_pairs = [(faces[a], faces[b]) for a, b in pair_map]
            elif kind in ("vertex_local", "packet_side"):
                minimum = 8 if kind == "vertex_local" else 4
                if (not isinstance(faces, list) or len(faces) < minimum or len(faces) % 2
                        or not faces_valid(faces, len(faces)) or custom is None):
                    return _proof_failure("invalid_layer_constraint")
                local_pairs = list(zip(faces[::2], faces[1::2]))
            else:
                return _proof_failure("unknown_layer_constraint")
            if any(a == b for a, b in local_pairs):
                return _proof_failure("invalid_constraint_pair")
            if custom is None:
                states = {tuple(map(int, s)) for s in VALID_STATES[kind]}
            else:
                if (not isinstance(custom, list) or not custom or any(
                        not isinstance(s, list) or len(s) != len(local_pairs)
                        or any(type(v) is not int or v not in (1, 2) for v in s) for s in custom)):
                    return _proof_failure("invalid_constraint_states")
                states = {tuple(s) for s in custom}
            if tuple(_relative_order(rank, a, b) for a, b in local_pairs) not in states:
                return _proof_failure("layer_constraint_violation", constraint_type=kind, faces=faces)
            counts[kind] = counts.get(kind, 0) + 1
        coherence = active_mv_face_coherence(payload)
        if not coherence["valid"]:
            return _proof_failure("incoherent_active_mv_face_complex")
        return dict(valid=True, checker="independent_compact_total_order_v2", face_count=n,
                    overlap_pair_count=len(pairs), checked_pair_order_count=len(fixed),
                    constraint_counts=counts, universal_canonical_transitivity=True,
                    error_count=0, errors=[])
    except (KeyError, TypeError, ValueError, IndexError, OverflowError, RecursionError):
        return _proof_failure("malformed_certificate")

def write_layer_certificate(path: Any, certificate: dict[str, Any]) -> dict[str, Any]:
    """Atomically publish without overwriting an existing different proof.

    A hard link is the no-clobber commit: two concurrent writers cannot replace
    each other's evidence. Identical prior bytes are an idempotent success.
    """
    from hashlib import sha256
    import os
    from pathlib import Path
    import tempfile
    path = Path(path)
    data = _certificate_bytes(certificate)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".layer-proof-", delete=False) as stream:
            temporary = stream.name
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError("refusing to replace a conflicting layer certificate")
    finally:
        if temporary is not None:
            os.unlink(temporary)
    return dict(path=str(path), bytes=len(data), sha256=sha256(data).hexdigest())

def read_layer_certificate(
    path: Any, payload: dict[str, Any], *, provenance: Any = None,
    expected_ledger: dict[str, Any] | None = None,
    expected_certificate_sha256: str | None = None,
    expected_input_hashes: dict[str, str] | None = None,
    expected_legacy_payload_sha256: str | None = None,
) -> dict[str, Any]:
    """Reopen V2 with exact byte binding or a trusted historical explicit proof.

    Legacy replay requires an external canonical payload digest as those old
    files did not bind their own source geometry. It checks the old explicit
    tables only; it does not add provenance claims absent from the old format.
    """
    from hashlib import sha256
    import json
    from pathlib import Path
    import time
    started = time.perf_counter()
    data = b""
    def unique_object(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    try:
        data = Path(path).read_bytes()
        actual_digest = sha256(data).hexdigest()
        if expected_certificate_sha256 is not None and actual_digest != expected_certificate_sha256:
            return dict(path=str(path), bytes=len(data), sha256=actual_digest, certificate=None,
                        replay=_proof_failure("certificate_digest_mismatch"),
                        read_wall_seconds=time.perf_counter() - started, replay_wall_seconds=0.0)
        certificate = json.loads(data, object_pairs_hook=unique_object,
                                 parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        read_seconds = time.perf_counter() - started
        replay_started = time.perf_counter()
        if isinstance(certificate, dict) and "schema" not in certificate:
            # Historical explicit reports had no version tag. They are accepted
            # only when a trusted external digest pins their complete old bytes.
            if expected_certificate_sha256 is None:
                replay = _proof_failure("missing_or_stale_legacy_digest")
            elif expected_legacy_payload_sha256 != _certificate_sha256(payload):
                replay = _proof_failure("missing_or_stale_legacy_geometry_binding")
            else:
                raw = certificate.get("global", certificate)
                metrics = raw.get("metrics", raw)
                order = raw.get("layer_order")
                pair_orders = metrics.get("certificate_pair_orders", raw.get("pair_orders"))
                constraints = metrics.get("certificate_constraints", raw.get("constraints"))
                if not isinstance(order, list) or not isinstance(pair_orders, list) or not isinstance(constraints, list):
                    replay = _proof_failure("malformed_legacy_certificate")
                else:
                    replay = check_layer_order_certificate(payload, order, pair_orders=pair_orders, constraints=constraints)
                    replay["legacy_explicit_certificate"] = True
        else:
            replay = verify_layer_certificate(payload, certificate, provenance=provenance,
                                              expected_ledger=expected_ledger,
                                              # Raw bytes have already been pinned above;
                                              # the in-memory API hashes normalized JSON.
                                              expected_certificate_sha256=(
                                                  _certificate_sha256(certificate)
                                                  if expected_certificate_sha256 is not None else None),
                                              expected_input_hashes=expected_input_hashes)
        return dict(path=str(path), bytes=len(data), sha256=sha256(data).hexdigest(), certificate=certificate,
                    replay=replay, read_wall_seconds=read_seconds,
                    replay_wall_seconds=time.perf_counter() - replay_started)
    except (OSError, UnicodeError, ValueError, TypeError, KeyError, IndexError, RecursionError):
        return dict(path=str(path), bytes=len(data), sha256=sha256(data).hexdigest(), certificate=None,
                    replay=_proof_failure("unreadable_or_malformed_certificate"),
                    read_wall_seconds=time.perf_counter() - started, replay_wall_seconds=0.0)
