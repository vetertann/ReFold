"""Native finite-domain hinge search, with exact partial face propagation.

The Boolean adapter records the existing construction rules verbatim. It is
not a SAT backend: domains are narrowed by local row support and conservative
three-valued clauses, and the frontier chooses each whole hinge explicitly.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product
import time

from . import regional_assignment as ra

SOURCE_GUIDANCE_WORK_LIMIT = 500_000
SOURCE_GUIDANCE_COMPLETE_LIMIT = 2
HINGE_DECISION_POLICY = 'regional_whole_modes_v2'






@dataclass(frozen=True, eq=False)
class Boolean:
    op: str
    args: tuple

    def __eq__(self, other):
        return Boolean('eq', (self, boolean(other)))

    def __ne__(self, other):
        return Boolean('not', (self == other,))

    def __bool__(self):
        raise TypeError('native rule expression is not a Python truth value')

    def variables(self):
        if self.op == 'choice':
            return {self.args[0]}
        return set().union(*(a.variables() for a in self.args if isinstance(a, Boolean)))

    def possible(self, domains):
        if self.op == 'const':
            return frozenset((self.args[0],))
        if self.op == 'choice':
            i, k = self.args
            mask = domains[i]
            return frozenset((False, True)) if mask & (1 << k) and mask != 1 << k else frozenset((mask == 1 << k,))
        values = [a.possible(domains) for a in self.args]
        if self.op == 'not':
            return frozenset(not v for v in values[0])
        if self.op == 'or':
            if any(v == {True} for v in values):
                return frozenset((True,))
            return frozenset((False, True)) if any(True in v for v in values) else frozenset((False,))
        if self.op == 'eq':
            return frozenset(a == b for a in values[0] for b in values[1])
        raise ra.AssignmentError('native_rules', 'unsupported Boolean operation')


def boolean(value):
    if isinstance(value, Boolean):
        return value
    if type(value) is bool:
        return Boolean('const', (value,))
    raise ra.AssignmentError('native_rules', 'rule is not a Boolean expression')


class NativeRuleEncoding:
    """The small Boolean API used by phase/activity/reflection rule builders."""
    ctx = None

    def __init__(self, model):
        self.choices = tuple(tuple(Boolean('choice', (i, k)) for k in range(len(v.values)))
                             for i, v in enumerate(model.variables))
        self.clauses = []
        self.solver = self
        self.z3 = self

    def add(self, *clauses):
        self.clauses.extend(boolean(c) for c in clauses)

    @staticmethod
    def Or(*clauses):
        return Boolean('or', tuple(boolean(c) for c in clauses))

    @staticmethod
    def Not(clause):
        return Boolean('not', (boolean(clause),))

    @staticmethod
    def BoolVal(value, ctx=None):
        return boolean(value)




def _simple(value):
    return int(value) if isinstance(value, Q) and value.denominator == 1 else value


def guided_activity_partition(model, domains, preferences):
    """A preferred activity cube and its disjoint first-mismatch complement.

    All polarity and symmetric/interleaved alternatives remain in each cube.
    No clause, source choice or part of the original product is discarded.
    """
    prefix = list(domains)
    complement = []
    for text, active in sorted(preferences.items(),key=lambda item:int(item[0])):
        i = int(text)
        target = sum(1 << k for k,value in enumerate(model.variables[i].values)
                     if (value != 'inactive') == active)
        opposite = prefix[i] & ~target
        if opposite:
            child = list(prefix); child[i] = opposite
            complement.append(tuple(child))
        prefix[i] &= target
        if not prefix[i]:
            return None,tuple(complement)
    return tuple(prefix),tuple(complement)






class NativeConstraints:
    def __init__(self, model, encoding, terminal=None):
        self.model, self.encoding, self.terminal = model, encoding, terminal
        self.clause_variables = tuple(tuple(sorted(c.variables())) for c in encoding.clauses)
        self.incident = [[] for _ in model.variables]
        for c, variables in enumerate(self.clause_variables):
            for i in variables:
                self.incident[i].append(c)
        self.seams = tuple((e, tuple(faces), model.atom_variable[e],
                            sum(1 << k for k, label in enumerate(model.atom_labels[e]) if label != 'F'),
                            tuple(_simple(c) for c in ra._reflection(atom)))
                           for e, (atom, faces) in enumerate(zip(model.atoms, model.edge_faces)) if len(faces) == 2)
        self.identity = tuple(map(int, ra._IDENTITY))
        self.activity_patterns = []
        self.activity_variables = []
        for i, variable in enumerate(model.variables):
            patterns = [tuple(label != 'F' for label in labels) for labels in variable.labels]
            distinct = sorted(set(patterns))
            self.activity_patterns.append(tuple(distinct.index(p) for p in patterns))
            if len(distinct)>1:
                self.activity_variables.append(i)
        # Cache only activity-dependent legal masks, never sign-narrowed state.
        self.closure_cache = OrderedDict()
        self.closure_cache_hits = self.closure_cache_misses = 0

    def activity_key(self, domains):
        return tuple(sum(1 << p for p in {self.activity_patterns[i][k]
            for k in ra._indices(domains[i])}) for i in self.activity_variables)

    def fixed_activity_key(self, domains):
        key = self.activity_key(domains)
        return key if all(mask.bit_count()==1 for mask in key) else None

    def face_components(self, domains):
        adjacency = [[] for _ in self.model.faces]
        for e, (a, b), i, active, reflection in self.seams:
            allowed = domains[i]
            if not allowed & active:
                seam = self.identity
            elif not allowed & ~active:
                seam = reflection
            else:
                continue
            adjacency[a].append((b, seam))
            adjacency[b].append((a, seam))
        transforms, components = {}, {}
        for root in range(len(adjacency)):
            if root in transforms:
                continue
            transforms[root], components[root] = self.identity, root
            queue = deque([root])
            while queue:
                a = queue.popleft()
                for b, seam in adjacency[a]:
                    expected = ra._compose(transforms[a], seam)
                    if b in transforms:
                        if transforms[b] != expected:
                            return None
                    else:
                        transforms[b], components[b] = expected, root
                        queue.append(b)
        return transforms, components

    def closure(self, domains):
        key = self.activity_key(domains)
        if key in self.closure_cache:
            self.closure_cache_hits += 1
            allowed = self.closure_cache[key]
            self.closure_cache.move_to_end(key)
            if allowed is None:
                return None
            result = tuple(mask & permitted for mask,permitted in zip(domains,allowed))
            return result if all(result) else None
        self.closure_cache_misses += 1
        maps = self.face_components(domains)
        if maps is None:
            self._cache_closure(key,None)
            return None
        transforms, components = maps
        result = [(1 << len(v.values))-1 for v in self.model.variables]
        for e, (a, b), i, active, reflection in self.seams:
            if components[a] != components[b]:
                continue
            allowed = 0
            if transforms[a] == transforms[b]:
                allowed |= result[i] & ~active
            if ra._compose(transforms[a], reflection) == transforms[b]:
                allowed |= result[i] & active
            result[i] &= allowed
            if not result[i]:
                self._cache_closure(key,None)
                return None
        if self.terminal is not None and not self.terminal.consistent(transforms, components):
            self._cache_closure(key,None)
            return None
        self._cache_closure(key,tuple(result))
        narrowed = tuple(mask & permitted for mask,permitted in zip(domains,result))
        return narrowed if all(narrowed) else None

    def _cache_closure(self,key,value):
        self.closure_cache[key] = value
        if len(self.closure_cache)>32:
            self.closure_cache.popitem(last=False)

    def propagate(self, initial, budget, *, changed=None, deadline=float('inf')):
        """Narrow only unsupported rows, impossible clauses, or exact cycles."""
        if any(not mask for mask in initial):
            return None
        domains = list(initial)
        rows = len(self.model.relations)
        queue, pending = deque(), set()
        def enqueue(items):
            for item in items:
                if item not in pending:
                    pending.add(item); queue.append(item)
        def incident(variables):
            return [r for i in variables for r in self.model.variable_relations[i]] + [rows+c for i in variables for c in self.incident[i]]
        enqueue(range(rows+len(self.encoding.clauses)) if changed is None else incident(changed))
        while True:
            while queue:
                if time.monotonic() >= deadline:
                    raise TimeoutError('native region search deadline')
                item = queue.popleft(); pending.remove(item)
                changes = []
                if item < rows:
                    relation = self.model.relations[item]
                    budget.propagation_relation_visits += 1
                    budget.propagation_relation_visits_by_id[item] += 1
                    support = [0]*len(relation.variables)
                    for row in ra._supported_rows(relation, domains, budget):
                        for k, (i, mask) in enumerate(zip(relation.variables, row)):
                            budget.work()
                            support[k] |= mask & domains[i]
                    for i, mask in zip(relation.variables, support):
                        if not mask:
                            return None
                        if mask != domains[i]:
                            domains[i] = mask; changes.append(i)
                else:
                    c = item-rows
                    clause = self.encoding.clauses[c]
                    budget.work()
                    if True not in clause.possible(domains):
                        return None
                    for i in self.clause_variables[c]:
                        old = domains[i]
                        if old.bit_count() == 1:
                            continue
                        support = 0
                        for k in ra._indices(old):
                            budget.work()
                            domains[i] = 1 << k
                            if True in clause.possible(domains):
                                support |= 1 << k
                        domains[i] = support
                        if not support:
                            return None
                        if old != support:
                            changes.append(i)
                enqueue(incident(changes))
            narrowed = self.closure(domains)
            if narrowed is None:
                budget.closure_rejections += 1
                return None
            changes = [i for i, (a, b) in enumerate(zip(domains, narrowed)) if a != b]
            if not changes:
                return tuple(domains)
            domains = list(narrowed)
            enqueue(incident(changes))


class NativeTerminalDirections:
    """The existing terminal-axis contract evaluated on exact known components.

    Unknown face connectivity defers a condition, never declares it satisfied.
    Once activity is complete the connected square makes every condition exact.
    """
    def __init__(self, model, tree, packing):
        from .native_branch_directions import direction_specification, _legacy_axis, _segment_in_polygon, _cross, _fail
        from ..repeated_return_audit import _polygon_intersection
        self.spec = direction_specification(tree, packing)
        self.legacy = _legacy_axis(self.spec)
        polygons = [[model.vertices[v] for v in face] for face in model.faces]
        def at(p):
            for fid, poly in enumerate(polygons):
                turns = [_cross(a, b, p) for a, b in zip(poly, poly[1:]+poly[:1])]
                if all(c >= 0 for c in turns) or all(c <= 0 for c in turns):
                    return fid, p
            _fail('original root midpoint is absent from complete material')
        self.roots = {a['axis_branch']: [at(tuple(map(Q, p))) for p in a['source_root_points']] for a in self.spec['axes']}
        self.contours = {}
        for axis in self.spec['axes']:
            samples = []
            for contour in axis['source_root_contours']:
                images = []
                for a, b in contour:
                    covered = False
                    for fid, poly in enumerate(polygons):
                        clipped = _segment_in_polygon(tuple(map(Q, a)), tuple(map(Q, b)), poly)
                        if clipped:
                            covered = True; images.extend((fid, p) for p in clipped)
                    if not covered:
                        _fail('original root contour is absent from complete material')
                samples.append(images)
            self.contours[axis['axis_branch']] = samples
        self.owned = []
        for terminal in self.spec['terminals']:
            samples = []
            for fid, poly in enumerate(polygons):
                for x0, y0, x1, y1 in terminal['rectangles']:
                    rectangle = [(Q(x0), Q(y0)), (Q(x1), Q(y0)), (Q(x1), Q(y1)), (Q(x0), Q(y1))]
                    samples.extend((fid, p) for p in _polygon_intersection(poly, rectangle))
            if not samples:
                _fail('terminal has no positive-area original material')
            self.owned.append(samples)
        self.report = dict(schema='p57.native_terminal_axis_directions.v2', **self.spec,
            owned_corner_occurrences=[len(s) for s in self.owned],
            method='exact original material images on requested longitudinal side of original joint',
            changes='existing native whole-hinge activity selected before materialization',
            unchanged_packing=True, physical_certificate=False,
            noncollinear_internal_angles_constrained=False)

    def consistent(self, transforms, components):
        def image(sample):
            fid, (x, y) = sample
            a, b, c, d, tx, ty = transforms[fid]
            return a*x+b*y+tx, c*x+d*y+ty
        alternatives = {}
        for axis in self.spec['axes']:
            branch = axis['axis_branch']; roots = self.roots[branch]
            root_component = components[roots[0][0]]
            if components[roots[1][0]] != root_component:
                continue
            root_images = list(map(image, roots)); cases = set()
            for dim, direction in product((0, 1), (-1, 1)):
                if direction*(root_images[1][dim]-root_images[0][dim]) != Q(axis['axis_grid_length']):
                    continue
                if not self.legacy and any(image(p)[dim] != root_images[k][dim]
                    for k, samples in enumerate(self.contours[branch]) for p in samples if components[p[0]] == root_component):
                    continue
                valid = True
                for terminal, samples in zip(self.spec['terminals'], self.owned):
                    if terminal['axis_branch'] != branch:
                        continue
                    known = [p for p in samples if components[p[0]] == root_component]
                    distances = [terminal['axis_sense']*direction*(image(p)[dim]-root_images[terminal['root_index']][dim]) for p in known]
                    if any(distance < 0 for distance in distances) or (len(known) == len(samples) and Q(terminal['grid_length']) not in distances):
                        valid = False; break
                if valid:
                    cases.add((dim, direction))
            if not cases:
                return False
            alternatives[branch] = (root_component, cases)
        for relation in self.spec['axis_relations']:
            first = alternatives.get(relation['first_axis']); second = alternatives.get(relation['second_axis'])
            if first and second and first[0] == second[0] and not any(
                dim1 == dim2 and direction2 == relation['axis_sense']*direction1
                for dim1, direction1 in first[1] for dim2, direction2 in second[1]):
                return False
        return True
