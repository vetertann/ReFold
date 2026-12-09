"""Structural region ordering for the native hinge search.

Regions guide decisions, never divide the constraint problem. A variable can
touch several regions and retains one identity and domain throughout search.
This is a native implementation of the structural connectivity rule described
in the transfer plan; no upstream code or solved assignments are loaded.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from ..regional_pleats import _on, _planarize


def _open(mask):
    return bool(mask & (mask - 1))


@dataclass(frozen=True)
class HingeRegion:
    id: int
    hinges: tuple[int, ...]
    variables: tuple[int, ...]
    vertices: tuple[int, ...]
    relations: tuple[int, ...]
    structural_vertices: tuple
    hinge_segment_count: int


@dataclass(frozen=True)
class NativeRegions:
    groups: tuple[HingeRegion, ...]
    variable_regions: tuple[tuple[int, ...], ...]
    diagnostics: dict
    # Incidence is deliberately global: a local region can depend on a hinge
    # chosen later, or a pleat whose section reaches another region.
    relation_variables: tuple[tuple[int, ...], ...]
    variable_relations: tuple[tuple[int, ...], ...]

    def choose_hinge(self, domains):
        """Choose a whole hinge in the earliest region with undecided hinges.

        Smaller domains first; ties prefer a hinge touching more unresolved
        local vertex relations, then its stable native variable index.
        """
        for region in self.groups:
            remaining = [i for i in region.hinges if _open(domains[i])]
            if remaining:
                local = set(region.relations)
                def key(i):
                    unresolved = sum(
                        r in local and any(_open(domains[j]) for j in self.relation_variables[r])
                        for r in self.variable_relations[i])
                    return domains[i].bit_count(), -unresolved, i
                return min(remaining, key=key)
        return None

    def progress(self, domains):
        """Return (locally determined region prefix, determined local rows).

        Conservative local completion requires all variables of the region's
        vertex relations to be fixed, including dependencies outside it. This
        is a search priority only, never a layer or material certificate.
        Recompute so later shared choices can never leave stale progress.
        """
        prefix = 0
        determined_rows = 0
        for region in self.groups:
            determined = sum(all(not _open(domains[i]) for i in self.relation_variables[r])
                             for r in region.relations)
            determined_rows += determined
            if (prefix == region.id and determined == len(region.relations)
                    and all(not _open(domains[i]) for i in region.hinges)):
                prefix += 1
        return prefix, determined_rows


def build_native_regions(model):
    """Build connectivity on structural sources, then bind actual native atoms.

    A ridge/border joining two hinge vertices is a bridge, not an internal
    connection. Pleat-created subdivision must not turn that excluded bridge
    into a sequence of apparently internal connections. Therefore planarize
    the structural sources alone before mapping all native vertices onto them.
    """
    # These source IDs were certified before native model construction. Their
    # singleton F variables retain material facets, not structural connections.
    computational = frozenset(getattr(model, 'construction', {}).get('diagnostics', {}).get(
        'computational_fixed_flat_source_ids', ()))
    for variable in model.variables:
        selected = [e for e in variable.atoms if model.atoms[e].source_id in computational]
        if selected and (len(selected) != len(variable.atoms)
                         or variable.kind != 'subdivision' or variable.values != ('F',)):
            raise ValueError('computational source has an uncertified physical choice')
    structural = _planarize(tuple(source.segment for source in model.sources
                                 if source.segment.role in ('hinge', 'ridge', 'boundary')
                                 and source.id not in computational))
    hinge_points = {p for segment in structural if segment.role == 'hinge'
                    for p in (segment.p1, segment.p2)}
    retained = tuple(segment for segment in structural
                     if segment.role == 'hinge'
                     or not (segment.p1 in hinge_points and segment.p2 in hinge_points))
    parents = {p: p for segment in retained for p in (segment.p1, segment.p2)}
    def root(p):
        while parents[p] != p:
            parents[p] = parents[parents[p]]
            p = parents[p]
        return p
    for segment in retained:
        a, b = root(segment.p1), root(segment.p2)
        parents[max(a, b)] = min(a, b)
    components = defaultdict(list)
    for segment in retained:
        components[root(segment.p1)].append(segment)
    # Match structural partition ordering, with an exact geometric tie break.
    components = sorted(components.values(), key=lambda segments: (
        -len({p for segment in segments for p in (segment.p1, segment.p2)}),
        min((min(segment.p1, segment.p2), max(segment.p1, segment.p2)) for segment in segments)))
    vertex_regions = [set() for _ in model.vertices]
    region_vertices = []
    for rid, segments in enumerate(components):
        vertices = tuple(i for i, point in enumerate(model.vertices)
                         if any(_on(point, segment) for segment in segments))
        region_vertices.append(vertices)
        for i in vertices:
            vertex_regions[i].add(rid)
    point_index = {p: i for i, p in enumerate(model.vertices)}
    variable_regions = []
    for variable in model.variables:
        owners = set()
        for atom_id in variable.atoms:
            atom = model.atoms[atom_id]
            owners.update(vertex_regions[point_index[atom.p1]])
            owners.update(vertex_regions[point_index[atom.p2]])
        variable_regions.append(tuple(sorted(owners)))
        if variable.kind == 'hinge' and len(owners) != 1:
            raise ValueError('whole native hinge must belong to exactly one structural region')
    groups = []
    for rid, segments in enumerate(components):
        vertices = region_vertices[rid]
        vertex_set = set(vertices)
        relations = tuple(i for i, relation in enumerate(model.relations)
                          if relation.vertex in vertex_set)
        # Include every row dependency, even if no endpoint of that variable
        # belongs to the component. Never drop such a cross-region constraint.
        variables = {i for i, owners in enumerate(variable_regions) if rid in owners}
        variables.update(i for r in relations for i in model.relations[r].variables)
        groups.append(HingeRegion(
            rid, tuple(i for i in sorted(variables) if model.variables[i].kind == 'hinge'
                       and variable_regions[i] == (rid,)), tuple(sorted(variables)),
            vertices, relations,
            tuple(sorted({p for segment in segments for p in (segment.p1, segment.p2)})),
            sum(segment.role == 'hinge' for segment in segments)))
    diagnostics = dict(
        structural_group_count=len(groups),
        structural_hinge_segment_histogram=dict(sorted(Counter(
            group.hinge_segment_count for group in groups).items())),
        hinge_variable_count=sum(len(group.hinges) for group in groups),
        shared_variable_count=sum(len(owners) > 1 for owners in variable_regions),
        unowned_variable_count=sum(not owners for owners in variable_regions),
        structural_segment_count=len(structural),
        excluded_bridge_segment_count=len(structural)-len(retained),
        group_order='descending structural vertex count, exact geometric tie break',
        grouping_uses_pleat_subdivision=False,
        independent_subproblems=False,
        physical_certificate=False)
    return NativeRegions(tuple(groups), tuple(variable_regions), diagnostics,
                         tuple(r.variables for r in model.relations), model.variable_relations)
