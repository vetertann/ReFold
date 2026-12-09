"""Validated semantic facade for the project-owned COrigami-derived shaping toolbox.

The VLM chooses named elements, branch directions and qualitative recipes. Only
this module constructs cut lines, crease polarity and fold amounts. Successful
upstream execution is a candidate, not a paper/layer/pose validity certificate.
This module runs in the vendor Python environment and makes no model/API calls.
"""
from __future__ import annotations

import copy
import math
from typing import Any

from . import engine as bp
from .shaper_vlm_catalog import compact_catalog, photo_catalog, validate_photo_arguments
from .shaper_vlm_tools_validation import validate_arguments as _validate
from .engine.shaping import folded_region_fold
from .engine.packing import shaping_flap_templates
from .engine.shaping import state as state_lib

# Angles below describe deterministic recipes, never model-authored crease data.
_TURNS = {"gentle_left": 30.0, "left": 60.0, "sharp_left": 90.0,
          "gentle_right": -30.0, "right": -60.0, "sharp_right": -90.0}
_OPENINGS = {"flat": 1.0, "slightly_open": .8, "half_open": .5, "wide_open": .35}
_STATIONS = {"base": .1, "quarter": .25, "middle": .5, "three_quarters": .75, "tip": .9}
_SYMMETRIC = ("simple_fold", "crimp_fold", "reverse_fold", "clip_pattern_fold",
              "narrow_central_flap", "fan_out_fold", "squash_fold", "inscribed_flap",
              "open_flap", "rotation_3d", "bend_to_direction", "thin_limbs_3d",
              "curve_flap", "level_shifter")
_DESCRIPTIONS = {
    "simple_fold": "Turns the outer part of a flap left or right and can fold the flap to half its width. Use when one tip points the wrong way or a flap is too wide.",
    "crimp_fold": "Bends and shifts a branch with two nearby folds. Use to move one finger sideways to clear another, then check its direction.",
    "reverse_fold": "Turns a branch tip by reversing the folds through its layers. Use for a local change of direction inside a folded flap.",
    "geometric_simple_fold": "Folds a branch at a chosen point on its current folded shape. Use for a local turn after earlier edits have moved the paper.",
    "clip_pattern_fold": "Turns, narrows or bends a flap with a preset fold pattern, or tucks excess length into a pleat. Use to combine these changes or shorten its visible length.",
    "narrow_central_flap": "Folds both sides inward to make a flap narrower toward its tip. Use for a broad flap crossing the body's center line.",
    "fan_out_fold": "Spreads the existing folds along a flap's paper edge into a wider fan. Use to flare a single pleated flap.",
    "squash_fold": "Opens an existing diagonal ridge into a wider, flatter area. Use when a narrow raised ridge should become a broad flap surface.",
    "inscribed_flap": "Adds rectangular folds nested inside one another to make steps in the paper. Use for a stepped surface on a broad flap or body strip.",
    "open_flap": "Partly opens existing inner folds to give a flap or body strip volume or a raised surface. Use when flat paper should look fuller.",
    "fold_spine": "Folds along the body's existing center hinge to make a tent or arch. Use when the body should rise along its middle.",
    "rotation_3d": "Aims one or more branches toward their target directions, with optional narrowing. Use to place major limbs or branches that point the wrong way.",
    "bend_to_direction": "Tries several local bends and measures which best aims a branch at its target. Use when a direct rotation fails or leaves it pointing incorrectly.",
    "thin_limbs_3d": "Narrows and aims limbs that are one grid unit wide, optionally bending a connected outer segment too. Use for a thin limb with a joint.",
    "curve_flap": "Makes several bends along a branch to form a curve. Use when it should curl or arc along its length.",
    "spread_fork": "Tries opposing bends to separate two neighboring flap tips. Use for overlapping fingers or branches. Their sides may still overlap even when their tips separate.",
    "radial_fan": "Aims several branches in their tree directions or spreads them around an arc, optionally raising the middle. Use for a fan made of separate branches.",
    "apply_symmetric": "Applies the same shaping tool to matching left and right branches with mirrored settings. Use when both sides need the same change together.",
    "tree_edit": "Folds the same length of paper into sections that can have different directions or widths. Use when one limb needs several joints and must still reach its original pose.",
    "level_shifter": "Moves the point where a branch steps up or down using paper set aside in a pocket. Use when the height change is in the wrong place and the packing has that pocket.",
    "shape_flap_template": "Opens, tapers or tucks reserved shaping pockets around a tail or knee. Use to change those extra paper shapes without aiming the main limbs.",
}
_CONDITIONS = {
    "simple_fold": "Flap/river with a legal zig-zag construction; zero heuristic direction needs a named turn.",
    "crimp_fold": "Non-root flap/river permitting a paired cut; spacing selects 3D mode.",
    "reverse_fold": "Non-root flap/river permitting a reversal cut.",
    "geometric_simple_fold": "A current folded footprint with an orientable axis; restricted to the named material.",
    "clip_pattern_fold": "Flap/river compatible with the requested deterministic template.",
    "narrow_central_flap": "Central-axis flap of at least two grid units, with intact symmetric material.",
    "fan_out_fold": "Flap with accordion pleats reaching a usable paper border.",
    "squash_fold": "Flap with suitable existing diagonal ridges; auto chooses ridge candidates.",
    "inscribed_flap": "Flap/river large enough for the requested integral inset depths.",
    "open_flap": "Existing interior pleats or diagonal ridges; no new unsupported hinge is assumed.",
    "fold_spine": "Existing connected central hinge; upstream may use the whole spine.",
    "rotation_3d": "Non-root branches with an upstream-supported mapped material region.",
    "bend_to_direction": "Non-root element with a measurable branch direction and legal local cut.",
    "thin_limbs_3d": "Width-one proximal limbs and optional connected distal branches.",
    "curve_flap": "Branch with enough material for stations, or integral subdivision preserving its length.",
    "spread_fork": "Two distinct named flaps with bendable local material.",
    "radial_fan": "At least two distinct named rays; measured results may differ from the requested arc.",
    "apply_symmetric": "Declared/inferred mirror partner and an applicable inner actuator on both sides.",
    "tree_edit": "Positive integral subdivisions sum to the original branch length; upstream packing equivalence must pass.",
    "level_shifter": "Sacrificial level-shifter pockets and a pre-shift template when the base was already widened.",
    "shape_flap_template": "Auxiliary shaping_flap pockets recognized by upstream tail/knee template discovery.",
}


def _enum(values, description=""):
    return {"type": "string", "enum": list(values), "description": description}


def _num(lo=None, hi=None, description="", *, exclusive_lo=False, exclusive_hi=False, integer=False):
    s = {"type": "integer" if integer else "number", "description": description}
    if lo is not None:
        s["exclusiveMinimum" if exclusive_lo else "minimum"] = lo
    if hi is not None:
        s["exclusiveMaximum" if exclusive_hi else "maximum"] = hi
    return s


def _obj(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


def _array(items, minimum=1, maximum=64, unique=False):
    return {"type": "array", "items": items, "minItems": minimum, "maxItems": maximum, "uniqueItems": unique}


def _map(values):
    return {"type": "object", "additionalProperties": values, "minProperties": 1, "maxProperties": 64}


def _schemas(state):
    names = sorted({s.name for s in state.tree.children} | set(state.element_names()))
    elem = _enum(names, "Existing semantic paper element name from the observation.")
    boolean = {"type": "boolean"}
    depth = _num(0, 1, "Fraction of branch span from its base; upstream may adjust to avoid hinges.", exclusive_hi=True)
    opening = _enum(_OPENINGS, "Qualitative opening; deterministic code chooses crease fold amounts.")
    turn = _enum(_TURNS, "Named signed branch-turn recipe; deterministic code chooses angles and crease polarity.")
    pose = _enum(("original", "current"), "Use original requested branch direction (default), or current edited tree target.")
    az = _num(-180, 180, "Semantic branch target azimuth in the figure frame; not a crease angle.")
    el = _num(-90, 90, "Semantic branch target elevation in the figure frame; not a crease angle.")
    mode = _enum(("auto", "2d", "3d"), "Keep upstream mode dispatch: auto tries 2D then 3D.")
    common = {"element_name": elem}
    def single(extra, required=()):
        return _obj({**common, **extra}, ("element_name", *required))
    schemas = {
        "simple_fold": single({"turn": turn, "depth": depth, "narrow": boolean, "opening": opening}),
        "crimp_fold": single({"turn": turn, "depth": _num(0, 1, exclusive_lo=True, exclusive_hi=True), "gap": _num(0, None, "Positive cut separation in upstream folded units; selects 3D.", exclusive_lo=True), "opening": opening, "mode": mode}, ("turn",)),
        "reverse_fold": single({"turn": turn, "depth": depth, "orientation": _enum(("horizontal", "vertical")), "opening": opening, "mode": mode}, ("turn",)),
        "geometric_simple_fold": single({"station": _enum(_STATIONS, "Named position along the current measured folded branch axis."), "turn": turn}, ("station", "turn")),
        "clip_pattern_fold": single({"template_name": _enum(("fold", "turn_and_narrow", "bend_when_turn_and_narrow", "pleat_to_hide")), "step": _num(0, None, "Grid-unit offset into the element."), "bend": turn, "turn": turn, "enable_narrow": boolean, "narrow_n_times": _num(1, 8, integer=True), "narrow_symmetric": boolean, "pleat_distance": _num(0, None, exclusive_lo=True), "length": _num(0, None, "Visible length after hiding excess paper; paper remains in the pleat.", exclusive_lo=True), "global_refine": boolean}),
        "narrow_central_flap": single({"tip_width": _num(0, 1, "Target fraction of tip width.", exclusive_hi=True), "start_offset": _num(0, .9, exclusive_hi=True), "require_symmetric": boolean}),
        "fan_out_fold": single({"move_delta": _num(None, None, "Signed shift in grid units along the border."), "orientation": _enum(("horizontal", "vertical")), "spread": boolean, "opening": opening}),
        "squash_fold": single({"ridge_index": _num(0, None, integer=True), "starting_position_index": _num(0, None, integer=True), "ending_position_index": _num(0, None, integer=True), "opening": opening}),
        "inscribed_flap": single({"depths": {"anyOf": [_num(1, None, integer=True), _array(_num(1, None, integer=True), unique=True)]}, "opening": opening}),
        "open_flap": single({"opening": _enum(("slightly_open", "half_open", "wide_open")), "ridge_only": boolean}),
        "fold_spine": _obj({"element_name": elem, "opening": opening}),
        "rotation_3d": _obj({"rotations": _array(single({"target": pose, "az": az, "el": el, "depth": depth, "narrow": boolean})), "require_all": boolean, "allow_narrowed": boolean, "include_unlisted": boolean}, ("rotations",)),
        "bend_to_direction": single({"target": pose, "az": az, "el": el, "depth": depth, "measure": elem, "tolerance": _num(0, 180, "Maximum angular branch-direction error for upstream search.", exclusive_lo=True), "max_candidates": _num(1, 32, integer=True)}),
        "thin_limbs_3d": _obj({"limbs": _array(_obj({"proximal": elem, "distal": elem}, ("proximal",)))}, ("limbs",)),
        "curve_flap": single({"n_segments": _num(2, 16, integer=True), "bend": _enum(("gentle", "medium", "strong"), "Total curvature recipe."), "direction": _enum(("up", "down", "left", "right", "forward", "backward", "positive", "negative")), "method": _enum(("auto", "crimp", "reverse", "tree_edit")), "opening": opening}),
        "spread_fork": _obj({"element_a": elem, "element_b": elem, "spread": _enum(("gentle", "medium", "wide")), "depth": depth, "opening": opening, "out_of_plane": boolean}, ("element_a", "element_b")),
        "radial_fan": _obj({"elements": _array(elem, 2, unique=True), "arc": _enum(("original", "narrow", "half_circle", "full_circle")), "center_az": az, "base_el": el, "dome": _enum(("flat", "gentle", "high")), "fan_wide": boolean, "opening": opening}, ("elements",)),
        "tree_edit": _obj({"subdivisions": _map(_array(_num(1, None, integer=True), 2, 16)), "azimuths": _map(az), "elevations": _map(el), "widths": _map(_num(0, None, "Semantic width target; must remain packing-equivalent.", exclusive_lo=True)), "narrow": boolean, "only_edited": boolean}),
        "level_shifter": single({"position_percent": _num(0, 1, "Relative existing pocket slot."), "direction": _enum(("auto", "up", "down"))}),
        "shape_flap_template": _obj({"element_name": _enum(["", *names], "Empty selects all recognized auxiliary templates."), "style": _enum(("armor", "taper", "tuck")), "opening": _enum(("slightly_open", "half_open", "wide_open"))}),
    }
    # Each symmetric variant has its own strict nested argument object. There is
    # no generic kwargs escape hatch, replay token, callable or recursive wrapper.
    variants = []
    for inner in _SYMMETRIC:
        if inner == "rotation_3d":
            inner_schema = copy.deepcopy(schemas[inner]["properties"]["rotations"]["items"])
        elif inner == "thin_limbs_3d":
            inner_schema = _obj({"distal": elem})
        else:
            inner_schema = copy.deepcopy(schemas[inner])
        inner_schema["properties"].pop("element_name", None)
        inner_schema["required"] = [x for x in inner_schema["required"] if x != "element_name"]
        props = {"tool": {"type": "string", "const": inner}, "element_name": elem,
                 "partner_name": elem, "arguments": inner_schema,
                 "left_arguments": inner_schema, "right_arguments": inner_schema,
                 "min_symmetry": _num(0, 1)}
        variants.append(_obj(props, ("tool", "element_name")))
    schemas["apply_symmetric"] = {"oneOf": variants}
    return schemas


def _direction(state, name, item):
    source = state.base_tree if item.pop("target", "original") == "original" else state.tree
    if source is None or name not in source:
        source = state.tree
    stick = source[name]
    item.setdefault("az", float(stick.azimuth_angle))
    item.setdefault("el", float(stick.elevation_angle))
    return item


def _compile(state, name, arguments):
    args = copy.deepcopy(arguments)
    if name == "apply_symmetric":
        inner = args["tool"]
        left = args["element_name"]
        partner = args.get("partner_name") or state_lib.resolve_symmetric_element(state, left)
        if not partner or partner == left:
            raise ValueError("apply_symmetric requires a distinct existing bilateral partner")
        args["partner_name"] = partner
        if ("left_arguments" in args) != ("right_arguments" in args):
            raise ValueError("Supply both left_arguments and right_arguments, or neither")
        if inner == "thin_limbs_3d":
            if "left_arguments" in args:
                raise ValueError("thin_limbs_3d uses shared arguments; upstream infers the distal mirror")
            distal = args.get("arguments", {}).get("distal")
            if distal and not state_lib.resolve_symmetric_element(state, distal):
                raise ValueError("distal branch needs an inferred bilateral partner")
            return args
        def convert(target, value):
            if inner == "rotation_3d":
                return _direction(state, target, copy.deepcopy(value))
            _validate({"element_name": target, **value}, _schemas(state)[inner])
            result = _compile(state, inner, {"element_name": target, **value})
            result.pop("element_name", None)
            return result
        if "left_arguments" in args:
            args["left_arguments"] = convert(left, args["left_arguments"])
            args["right_arguments"] = convert(partner, args["right_arguments"])
        else:
            args["arguments"] = convert(left, args.get("arguments", {}))
        return args
    if name == "geometric_simple_fold":
        element = args["element_name"]
        graph = state.graph_data
        polygon = state.element_polygon(element)
        axis = folded_region_fold.get_element_folded_axis(graph, polygon, state.reference_point(element, graph))
        start, end = folded_region_fold.reverse_fold_cut_line(axis, angle=_TURNS[args["turn"]], depth=_STATIONS[args["station"]])
        return {"folds": [{"start_x": float(start[0]), "start_y": float(start[1]),
                           "end_x": float(end[0]), "end_y": float(end[1]),
                           "fold_type": "valley", "element_names": [element]}], "verify_fold": True}
    if name == "rotation_3d":
        names = [r["element_name"] for r in args["rotations"]]
        if len(names) != len(set(names)):
            raise ValueError("rotation_3d needs distinct branches")
        args["rotations"] = [_direction(state, item["element_name"], item) for item in args["rotations"]]
        args.setdefault("require_all", True)
    if name == "bend_to_direction":
        args = _direction(state, args["element_name"], args)
    if name == "tree_edit":
        subdivisions = args.get("subdivisions", {})
        for branch, parts in subdivisions.items():
            if branch not in state.tree or state.tree[branch].is_river:
                raise ValueError(f"Cannot subdivide non-flap {branch!r}")
            if sum(parts) != state.tree[branch].length:
                raise ValueError(f"subdivisions[{branch!r}] must preserve original length {state.tree[branch].length}")
        # Upstream deterministic subdivision supplies names; model cannot supply
        # a raw replacement tree or arbitrary material mapping.
        edited, _ = state.tree.subdivide_sticks(subdivisions)
        for key in ("azimuths", "elevations", "widths"):
            unknown = set(args.get(key, {})) - {s.name for s in edited.children}
            if unknown:
                raise ValueError(f"{key}: unknown edited branches {sorted(unknown)}")
        if not any(args.get(k) for k in ("subdivisions", "azimuths", "elevations", "widths")):
            raise ValueError("tree_edit requires a subdivision or semantic direction/width edit")
    if name == "spread_fork":
        if args["element_a"] == args["element_b"]:
            raise ValueError("spread_fork needs two distinct elements")
        if "spread" in args:
            args["spread_angle"] = {"gentle": 20., "medium": 35., "wide": 60.}[args.pop("spread")]
    if name == "curve_flap" and "bend" in args:
        args["total_bend_deg"] = {"gentle": 45., "medium": 90., "strong": 135.}[args.pop("bend")]
    if name == "radial_fan":
        arc = args.pop("arc", "original")
        if arc != "original":
            args["arc_deg"] = {"narrow": 60., "half_circle": 180., "full_circle": 360.}[arc]
        if "dome" in args:
            args["dome_el"] = {"flat": 0., "gentle": 15., "high": 35.}[args.pop("dome")]
    if "turn" in args:
        args["rotate_angle" if name == "clip_pattern_fold" else "angle"] = _TURNS[args.pop("turn")]
    if name == "clip_pattern_fold" and "bend" in args:
        args["bend_angle"] = _TURNS[args.pop("bend")]
    if "opening" in args:
        key = "open_percent" if name in ("fan_out_fold", "squash_fold", "radial_fan", "shape_flap_template") else "fold_percent"
        args[key] = _OPENINGS[args.pop("opening")]
    # Models cannot switch off the upstream folder/local-foldability checks.
    if name not in ("rotation_3d", "bend_to_direction", "thin_limbs_3d"):
        args["verify_fold"] = True
    return args


def _eligibility(state, name, rows):
    names = [row["name"] for row in rows]
    reason = _CONDITIONS[name]
    if name == "narrow_central_flap":
        names = [r["name"] for r in rows if r.get("kind") == "flap" and r.get("spans_axis") and r.get("length", 0) >= 2]
    elif name in ("fan_out_fold", "squash_fold"):
        names = [r["name"] for r in rows if r.get("kind") == "flap"]
    elif name == "thin_limbs_3d":
        names = [s.name for s in state.tree.children if math.isclose(float(s.width), 1.)]
    elif name == "level_shifter":
        if not state.packing.sacrificial_flaps:
            names = []
            reason = "Unavailable: packing has no sacrificial level-shifter pockets."
        elif state.ls_template_pattern is None and state.solving.base_type.name == "LEVEL_SHIFTED":
            names = []
            reason = "Unavailable: already shifted base has no recorded pre-shift template."
    elif name == "shape_flap_template":
        tails, claimed = shaping_flap_templates.find_tail_templates(state.tree)
        knees = shaping_flap_templates.find_knee_templates(state.tree, exclude_sticks=claimed)
        names = sorted({s.name for t in tails for s in t.shaping_flaps} | {k.shaping_flap.name for k in knees})
        if not names:
            reason = "Unavailable: no recognized auxiliary shaping-flap templates."
    elif name == "apply_symmetric":
        names = [n for n in names if state_lib.resolve_symmetric_element(state, n)]
    elif name == "tree_edit":
        names = [s.name for s in state.tree.children]
    if not names and name == "fold_spine":
        # Explicit element is optional; availability still requires a hinge.
        reason = _CONDITIONS[name]
    return {"available": bool(names), "elements": names, "condition": reason,
            "evidence": "Structural prerequisites only; no fold solve or layer proof was run."}


def tool_catalog(state) -> list[dict]:
    """All installed tools, useful semantic arguments and cheap prerequisites."""
    names = bp.list_shaping_tools()
    if set(names) != set(_DESCRIPTIONS):
        raise RuntimeError("Installed shaping registry differs from the reviewed 21-tool schema")
    schemas = _schemas(state)
    rows = state_lib.element_table(state)
    return [{"name": name, "description": _DESCRIPTIONS[name], "parameters": schemas[name],
             "eligibility": _eligibility(state, name, rows)} for name in names]


def execute_tool(state, name: str, arguments: dict, *, photo_target: bool = False) -> tuple[Any, dict]:
    """Reject invalid input before dispatch; return an isolated candidate.

    Upstream resolved arguments may contain deterministic geometry in diagnostic
    history. They are never accepted as model-facing inputs or replay programs.
    Photo authority is opt-in and requires explicit photo-selected directions,
    including inside symmetric wrappers; the ordinary interface is unchanged.
    """
    try:
        if type(name) is not str or name not in bp.list_shaping_tools():
            raise ValueError(f"Unknown shaping tool {name!r}")
        schemas = _schemas(state)
        _validate(arguments, schemas[name])
        if photo_target:
            validate_photo_arguments(name, arguments)
            schemas = {row["name"]: row["parameters"] for row in photo_catalog(
                [{"name": key, "parameters": value} for key, value in schemas.items()])}
            _validate(arguments, schemas[name])
        # Isolate even lazy caches and mutable upstream internals from the prior.
        isolated = copy.deepcopy(state)
        compiled = _compile(isolated, name, arguments)
        candidate, outcome = bp.apply_shaping_tool(isolated, name, compiled)
        result = outcome.asdict()
        result["semantic_arguments"] = copy.deepcopy(arguments)
        result["validation"] = "Upstream candidate only; full paper, original lengths, pose and layers require the worker audit."
        return (candidate if result["ok"] else state), result
    except (ValueError, TypeError, KeyError, IndexError, AssertionError, OverflowError) as error:
        return state, {"tool": name, "ok": False, "message": f"{name} rejected: {error}",
                       "semantic_arguments": copy.deepcopy(arguments), "stage": "semantic_validation_or_dispatch"}
