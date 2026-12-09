"""Exact native path phases and conservative ridge-sign derivation.

These are constructive choices, not extra physical certificates. The native
vertex rows, affine closure and saved-material gates remain authoritative.
Coordinates and source menus come only from the native model; no reference
assignment or vendor runtime is consulted.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction

from . import regional_assignment as ra


@dataclass(frozen=True)
class PhaseRules:
    # Guards are (hinge-variable, choice-index) pairs. A released initial path
    # loses its canonical phase only when one of those exact modes is selected.
    canonical: tuple[tuple[int, int, tuple[tuple[int, int], ...]], ...]
    # (left variable, right variable, opposite, release guards)
    relative: tuple[tuple[int, int, bool, tuple[tuple[int, int], ...]], ...]
    # The original single-source crossing guards cover symmetric midpoints.
    # Additional actual same-fold partners are recorded in partner_guards.
    crossings: tuple[tuple[int, int, tuple[tuple[int, int], ...]], ...]
    diagnostics: dict
    # Extra same-fold tip partners can belong to distinct original sources.
    # Each alternative is a conjunction of exact source choices; alternatives
    # are disjoined. Every section on the affected initial path shares them.
    partner_guards: tuple[tuple[int, tuple[tuple[tuple[int, int], ...], ...]], ...] = ()
    # Crossing parity is local: releasing another point on the same initial
    # path must not reverse this crossing too.
    partner_crossings: tuple[tuple[int, int, tuple[tuple[tuple[int, int], ...], ...]], ...] = ()


def partner_release_clauses(rules, encoding, *, crossings=False):
    """Encode actual same-fold partners without treating either arm alone as a release."""
    z3 = encoding.z3
    guards = (((a, b), alternatives) for a, b, alternatives in rules.partner_crossings) if crossings else rules.partner_guards
    return {i: tuple(z3.Not(z3.Or(*[z3.Not(encoding.choices[h][k]) for h, k in option]))
                     for option in alternatives)
            for i, alternatives in guards}


def _axis(atom):
    if atom.p1[1] == atom.p2[1]:
        return 0
    if atom.p1[0] == atom.p2[0]:
        return 1
    return None


def _unit_neighbors(a, b, spacing=1):
    axis = _axis(a)
    return (axis is not None and _axis(b) == axis
            and abs(a.p1[1-axis] - b.p1[1-axis]) == spacing
            and max(min(a.p1[axis], a.p2[axis]), min(b.p1[axis], b.p2[axis]))
            < min(max(a.p1[axis], a.p2[axis]), max(b.p1[axis], b.p2[axis])))


def _sectors(rays):
    ordered = sorted(rays)
    return sorted((b-a) % 8 for a, b in zip(ordered, ordered[1:] + ordered[:1]))


def build_phase_rules(model):
    """Build explicit rules on emitted atoms without calling a solver.

    The existing model sections already join pleats through ordinary tips.
    Reconnect opposite sections across hinge cuts to recover the initial paths.
    Keep ordinary hinge paths in the parity graph. Release a path only when
    the crossing's two collinear hinge arms have the same active fold label,
    including partners belonging to distinct original sources. Mere incidence
    never exempts a neighboring component.
    """
    sections = [i for i, v in enumerate(model.variables) if v.kind == 'pleat']
    factor = getattr(model, 'construction', {}).get('diagnostics', {}).get('source_resolution_factor', 1)
    spacing = Fraction(1, factor)
    parent = {i: i for i in sections}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def join(i, j):
        i, j = root(i), root(j)
        if i != j:
            parent[max(i, j)] = min(i, j)

    # The full source, rather than an individual unit atom, defines a midpoint.
    midpoint_modes = defaultdict(list)
    for i, variable in enumerate(model.variables):
        if variable.kind != 'hinge':
            continue
        symmetric = tuple((i, k) for k, name in enumerate(variable.values)
                          if name.startswith('symmetric_'))
        if not symmetric:
            continue
        source_ids = {model.atoms[e].source_id for e in variable.atoms}
        for source in model.sources:
            if source.id in source_ids:
                p, q = source.segment.p1, source.segment.p2
                midpoint = tuple((x+y)/2 for x, y in zip(p, q))
                midpoint_modes[midpoint].extend(symmetric)

    crossings = []
    partner_crossings = []
    ridge_centers = ra._central_ridge_midpoints(model.sources, model.atoms, model.grid_size)
    hinge_incident = set()
    for point, edges in zip(model.vertices, model.incident):
        has_hinge = any(model.atoms[e].role == 'hinge' for e in edges)
        if not has_hinge and point not in ridge_centers:
            continue
        pleats = [e for e in edges if model.atoms[e].role == 'pleat']
        if has_hinge:
            hinge_incident.update(model.atom_variable[e] for e in pleats)
        # Only a straight two-sided crossing has this rule. Endpoint turns
        # with ridges/extra rays remain under their original local relation.
        if len(pleats) != 2:
            continue
        a, b = pleats
        if (ra._ray(model.atoms[a], point) - ra._ray(model.atoms[b], point)) % 8 != 4:
            continue
        i, j = model.atom_variable[a], model.atom_variable[b]
        join(i, j)
        modes = tuple(sorted(midpoint_modes[point]))
        crossings.append((i, j, modes))
        hinges = [e for e in edges if model.atoms[e].role == 'hinge'
                  or (point in ridge_centers and model.atoms[e].role == 'ridge'
                      and _axis(model.atoms[e]) is not None)]
        if (len(hinges) == 2
                and (ra._ray(model.atoms[hinges[0]], point)-ra._ray(model.atoms[hinges[1]], point)) % 8 == 4):
            left, right = (model.atom_variable[e] for e in hinges)
            alternatives = set()
            for k, first in enumerate(model.atom_labels[hinges[0]]):
                for l, second in enumerate(model.atom_labels[hinges[1]]):
                    if first not in ('M', 'V') or first != second or (left == right and k != l):
                        continue
                    option = tuple(sorted({(left, k), (right, l)}))
                    if len(option) != 1 or option[0] not in modes:
                        alternatives.add(option)
            if alternatives:
                partner_crossings.append((i, j, tuple(sorted(alternatives))))

    paths = defaultdict(list)
    for i in sections:
        paths[root(i)].append(i)
    path_atoms = {p: tuple(e for i in members for e in model.variables[i].atoms)
                  for p, members in paths.items()}
    guards = defaultdict(set)
    for i, j, modes in crossings:
        guards[root(i)].update(modes)
    partner_paths = defaultdict(set)
    for i, j, alternatives in partner_crossings:
        partner_paths[root(i)].update(alternatives)
    neighbors = {p: set() for p in paths}
    keys = sorted(paths)
    for offset, p in enumerate(keys):
        for q in keys[offset+1:]:
            if any(_unit_neighbors(model.atoms[a], model.atoms[b], spacing)
                   for a in path_atoms[p] for b in path_atoms[q]):
                neighbors[p].add(q)
                neighbors[q].add(p)
    def order(p):
        return min((a.p1[1-_axis(a)], a.p1, a.p2)
                   for a in (model.atoms[e] for e in path_atoms[p]))
    phases = {}
    remaining = set(paths)
    components = 0
    while remaining:
        initial = min(remaining, key=order)
        phases[initial] = 0
        queue = deque([initial])
        components += 1
        while queue:
            p = queue.popleft()
            remaining.discard(p)
            for q in sorted(neighbors[p]):
                if q not in phases:
                    phases[q] = 1-phases[p]
                    queue.append(q)
                elif phases[q] == phases[p]:
                    raise ra.AssignmentError('pleat_parity', 'unit-neighbor path graph has an odd cycle')
    # There is no justified absolute polarity between disconnected bands.
    # Fix only one ordinary initial path to remove the global M/V reflection;
    # every other decision is a relative rule. Prefer a path that can never
    # be released, so a symmetric midpoint does not remove the global anchor.
    ordinary = [p for p in keys if not guards[p] and not partner_paths[p]]
    anchor = min(ordinary, key=order) if ordinary else None
    canonical = (() if anchor is None else
                 ((paths[anchor][0], 0, ()),))
    relative = []
    for p in keys:
        for i in paths[p][1:]:
            relative.append((paths[p][0], i, False, tuple(sorted(guards[p]))))
    for p in keys:
        for q in sorted(neighbors[p]):
            if p < q:
                # Explicit relative edges preserve the rule even when its
                # representative is not the component's canonical first path.
                relative.append((paths[p][0], paths[q][0], True,
                                 tuple(sorted(guards[p] | guards[q]))))

    # Ridges are derived from exact supported forms, not independently chosen.
    # These limited propagation rules are the standard diagonal-ridge rules:
    # Y seeds, border seeds, straight continuation reversals, perpendicular
    # corners, and four-ray diagonal centers. Unrecognized forms stay free.
    ridge_rules = set()
    counts = defaultdict(int)
    for point, edges in zip(model.vertices, model.incident):
        ridges = [e for e in edges if model.atoms[e].role == 'ridge'
                  and _axis(model.atoms[e]) is None]
        pleats = [e for e in edges if model.atoms[e].role == 'pleat']
        rays = [ra._ray(model.atoms[e], point) for e in ridges]
        if len(ridges) == 2:
            # A straight ridge changes sign at its pleat division; a right
            # angle retains it. Skip arbitrary angle pairs and bare straight
            # subdivisions (there is no fold event at the latter).
            delta = (rays[0]-rays[1]) % 8
            if delta in (2, 6) or (delta == 4 and pleats):
                a, b = (model.atom_variable[e] for e in ridges)
                ridge_rules.add((min(a,b), max(a,b), delta == 4, ()))
                counts['ridge_propagation'] += 1
            if len(pleats) == 1 and _sectors(rays + [ra._ray(model.atoms[pleats[0]], point)]) == [2, 3, 3]:
                p = model.atom_variable[pleats[0]]
                for e in ridges:
                    a = model.atom_variable[e]
                    ridge_rules.add((min(a,p), max(a,p), False, ()))
                counts['y_seed_vertices'] += 1
        elif (len(ridges) == 4 and set(rays) == {1, 3, 5, 7}
              and len(pleats) == 4
              and {ra._ray(model.atoms[e], point) for e in pleats} == {0, 2, 4, 6}
              and len({model.atom_variable[e] for e in pleats}) == 4):
            variables = sorted(model.atom_variable[e] for e in ridges)
            for a in variables[1:]:
                ridge_rules.add((variables[0], a, False, ()))
            counts['four_ridge_centers'] += 1

    # Border seeding is only needed in ridge paths lacking a Y seed, and only
    # when the attached pleats already form one native section. This avoids
    # importing the upstream algorithm's arbitrary first-pleat convention.
    ridge_graph = defaultdict(set)
    seeded = set()
    for a, b, opposite, _ in ridge_rules:
        if model.variables[a].kind == model.variables[b].kind == 'ridge':
            ridge_graph[a].add(b); ridge_graph[b].add(a)
        else:
            seeded.update(v for v in (a,b) if model.variables[v].kind == 'ridge')
    reachable = set(seeded)
    queue = deque(seeded)
    while queue:
        for v in ridge_graph[queue.popleft()]:
            if v not in reachable:
                reachable.add(v); queue.append(v)
    border_seed_count = 0
    for i, variable in enumerate(model.variables):
        if variable.kind != 'ridge' or i in reachable:
            continue
        atom = model.atoms[variable.atoms[0]]
        if _axis(atom) is not None:
            continue
        boundary = [p for p in (atom.p1, atom.p2) if ra._boundary(p, model.grid_size)]
        if len(boundary) != 1:
            continue
        point = atom.p2 if boundary[0] == atom.p1 else atom.p1
        edges = model.incident[model.vertices.index(point)]
        pleats = [e for e in edges if model.atoms[e].role == 'pleat']
        pvars = {model.atom_variable[e] for e in pleats}
        if len(pvars) != 1:
            continue
        p = next(iter(pvars))
        reverse = (len(pleats) > 2 or (len(pleats) == 2 and _sectors(
            [ra._ray(atom, point)] + [ra._ray(model.atoms[e], point) for e in pleats]) == [1, 1, 6]))
        ridge_rules.add((min(i,p), max(i,p), reverse, ()))
        border_seed_count += 1
        queue = deque([i]); reachable.add(i)
        while queue:
            for v in ridge_graph[queue.popleft()]:
                if v not in reachable:
                    reachable.add(v); queue.append(v)
    relative.extend(sorted(ridge_rules))
    diagnostics = dict(schema='p57.native_hinge_phases.v1',
        pleat_section_count=len(sections), initial_path_count=len(paths),
        neighbor_path_pairs=sum(map(len, neighbors.values()))//2,
        initial_path_components=components, hinge_incident_sections=len(hinge_incident),
        unconditional_sections=sum(len(paths[p]) for p in keys if not guards[p] and not partner_paths[p]),
        conditionally_released_sections=sum(len(paths[p]) for p in keys if guards[p] or partner_paths[p]),
        absolute_phase_anchors=len(canonical),
        midpoint_release_paths=sum(bool(guards[p]) for p in keys),
        same_fold_partner_crossings=len(partner_crossings),
        same_fold_partner_paths=sum(bool(partner_paths[p]) for p in keys),
        central_ridge_midpoint_crossings=sum(model.variables[option[0][0]].kind == 'ridge'
            for _, _, alternatives in partner_crossings for option in alternatives[:1]),
        crossing_rules=len(crossings), ridge_relative_rules=len(ridge_rules),
        ridge_seed_and_propagation=dict(sorted(counts.items())), border_seed_count=border_seed_count,
        parity_rule='equal along initial paths; opposite on positive-overlap adjacent lanes; selected same-fold axial tip partners release their initial path',
        lane_spacing_exact=str(spacing),
        physical_certificate=False)
    partner_guards = tuple((i, tuple(sorted(partner_paths[p])))
                           for p in keys if partner_paths[p] for i in paths[p])
    return PhaseRules(canonical, tuple(relative), tuple(crossings), diagnostics, partner_guards, tuple(partner_crossings))


def add_phase_constraints(model, encoding, *, preserve_global_polarity=False):
    """Constrain native source symbols; return serialized, inspectable rules."""
    rules = build_phase_rules(model)
    z3 = encoding.z3
    partners = partner_release_clauses(rules, encoding)
    crossing_partners = partner_release_clauses(rules, encoding, crossings=True)
    def released(modes, *variables, extra=()):
        return z3.Or(*[encoding.choices[i][k] for i,k in modes],
                     *[clause for i in variables for clause in partners.get(i, ())], *extra)
    def mountain(i):
        variable = model.variables[i]
        if variable.values != ('M', 'V'):
            raise ra.AssignmentError('pleat_parity', 'path/ridge variable has unsupported source menu')
        return encoding.choices[i][0]
    canonical = () if preserve_global_polarity else rules.canonical
    for i, phase, modes in canonical:
        clause = encoding.choices[i][phase]
        encoding.solver.add(z3.Or(released(modes, i), clause) if modes or i in partners else clause)
    for a, b, opposite, modes in rules.relative:
        clause = mountain(a) != mountain(b) if opposite else mountain(a) == mountain(b)
        # A released path may choose a new phase; its physical ridge seed and
        # ridge continuation rules still hold with that new phase.
        path = (a, b) if all(model.variables[i].kind == 'pleat' for i in (a, b)) else ()
        encoding.solver.add(z3.Or(released(modes, *path), clause)
                            if modes or any(i in partners for i in path) else clause)
    for a, b, modes in rules.crossings:
        # Use an explicit false in the symbols' own context for ordinary
        # crossings; z3.Or() otherwise creates a default-context constant.
        same = mountain(a) == mountain(b)
        local_partners = crossing_partners.get((a, b), ())
        encoding.solver.add(same == z3.Not(released(modes, extra=local_partners)) if modes or local_partners else same)
    report = dict(rules.diagnostics)
    report['same_fold_partner_guards'] = [dict(variable=model.variables[i].id,
        alternatives=[[dict(hinge=model.variables[h].id, mode=model.variables[h].values[k])
                       for h, k in option] for option in alternatives])
        for i, alternatives in rules.partner_guards]
    if preserve_global_polarity:
        report.update(absolute_phase_anchors=0,
            global_polarity_policy='both representatives retained for oriented movement')
    report['canonical_path_phases'] = [dict(variable=model.variables[i].id,phase=('M','V')[phase],
        released_by=[dict(hinge=model.variables[h].id,mode=model.variables[h].values[k]) for h,k in modes])
        for i,phase,modes in canonical]
    report['relative_rules'] = [dict(left=model.variables[a].id,right=model.variables[b].id,
        opposite=opposite,released_by=[dict(hinge=model.variables[h].id,mode=model.variables[h].values[k]) for h,k in modes])
        for a,b,opposite,modes in rules.relative]
    return report
