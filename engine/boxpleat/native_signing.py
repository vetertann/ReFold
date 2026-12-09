"""Native whole-hinge sign selection on one immutable P57 contour packing.

Exact source menus, phase rules, regional ordering and material gates use a
bounded in-memory queue. This module performs no packing or model calls.
"""
from fractions import Fraction as Q
import heapq
import json
from pathlib import Path
import time


class NativeSigningResourceStop(RuntimeError):
    """A finite resource allowance stopped a still-unresolved native source."""
    resource_unresolved = True
    resource_unknown = True
    status = 'RESOURCE_UNKNOWN'


class _Search:
    def __init__(self, model, constraints, budget, preferences, deadline, limit=10000):
        from ._native_signing.decision import RegionalDecisionPolicy
        from ._native_signing.native_hinge_regions import build_native_regions
        from ._native_signing.native_hinge_search import guided_activity_partition
        self.model, self.constraints, self.budget = model, constraints, budget
        self.preferences, self.deadline, self.limit = preferences, deadline, limit
        self.regions = build_native_regions(model)
        self.guards = [set() for _ in model.variables]
        for variables in constraints.clause_variables:
            hinges = {i for i in variables if model.variables[i].kind == 'hinge'}
            for i in variables:
                self.guards[i].update(hinges)
        for relation in model.relations:
            hinges = {i for i in relation.variables if model.variables[i].kind == 'hinge'}
            for i in relation.variables:
                self.guards[i].update(hinges)
        self.simple_hinges = RegionalDecisionPolicy._simple_border_hinges(self)
        self.choose = lambda domains: RegionalDecisionPolicy.choose(self, domains)
        self.queue, self.seen, self.serial = [], set(), 0
        self.penalties, self.guided_work = {}, 0
        self.popped = self.expanded = self.pruned = 0
        initial = tuple((1 << len(v.values))-1 for v in model.variables)
        initial = constraints.propagate(initial, budget, deadline=deadline)
        if initial is not None:
            guided, complement = guided_activity_partition(model, initial, preferences)
            cubes = ([guided] if guided else []) + list(complement)
            if not preferences:
                cubes = [initial]
            for cube in cubes:
                budget.child()
                before = budget.local_work
                narrowed = constraints.propagate(cube, budget, deadline=deadline)
                if guided is not None and cube == guided:
                    self.guided_work += budget.local_work-before
                if narrowed is not None:
                    self.push(narrowed)

    def distance(self, domains):
        return sum(not any(domains[int(i)] & (1 << k)
            for k, value in enumerate(self.model.variables[int(i)].values)
            if (value != 'inactive') == active)
            for i, active in self.preferences.items())

    def priority(self, domains):
        prefix, rows = self.regions.progress(domains)
        active = sum(v.kind == 'hinge' and all(v.values[k] != 'inactive'
            for k in range(len(v.values)) if mask & (1 << k))
            for v, mask in zip(self.model.variables, domains))
        remaining = sum(mask.bit_count()-1 for mask in domains)
        distance = self.distance(domains)
        key = self.constraints.fixed_activity_key(domains)
        penalty = self.penalties.get(str(key), 0) if key is not None else 0
        if distance == 0 and self.guided_work >= 500000:
            penalty = max(penalty, 2)
        return distance+penalty, -prefix, -rows, active, remaining

    def push(self, domains):
        if domains in self.seen:
            return
        if len(self.queue) >= self.limit:
            raise NativeSigningResourceStop('Native pending-state limit reached; compatibility unresolved.')
        self.seen.add(domains)
        heapq.heappush(self.queue, (self.priority(domains), self.serial, domains))
        self.serial += 1

    def next(self):
        while self.queue:
            if time.monotonic() >= self.deadline:
                raise TimeoutError('Native sign selection deadline expired.')
            priority, serial, domains = heapq.heappop(self.queue)
            current = self.priority(domains)
            if priority != current:
                heapq.heappush(self.queue, (current, serial, domains))
                continue
            self.popped += 1
            decision = self.choose(domains)
            if decision is None:
                return domains
            i, choices = decision
            guided = bool(self.preferences) and self.distance(domains) == 0
            for choice in choices:
                self.budget.child()
                child = list(domains)
                child[i] = 1 << choice
                before = self.budget.local_work
                child = self.constraints.propagate(tuple(child), self.budget,
                    changed=(i,), deadline=self.deadline)
                if guided:
                    self.guided_work += self.budget.local_work-before
                if child is None:
                    self.pruned += 1
                    self.budget.contradictions += 1
                else:
                    self.push(child)
            self.expanded += 1
        return None

    def reject(self, domains):
        key = self.constraints.fixed_activity_key(domains)
        if key is not None:
            self.penalties[str(key)] = self.penalties.get(str(key), 0)+2


def sign_native_contours(native_packing, original_tree, out, deadline):
    """Sign one immutable native contour packing; resource stops stay unresolved."""
    from ._native_signing.regional_assignment import BudgetExceeded
    try:
        return _sign_native_contours(native_packing, original_tree, out, deadline)
    except (BudgetExceeded, TimeoutError) as error:
        raise NativeSigningResourceStop(str(error)) from error


def _sign_native_contours(native_packing, original_tree, out, deadline):
    """Return a fresh normalized signed FOLD only after native proof replay.

    ``original_tree`` uses the native allocator's fixed five grid units per
    semantic unit. The caller retains the original authored tree/scale binding.
    The supplied packing is never rebuilt or mutated. Unsupported source
    families are rejected explicitly; the ordinary strip signer stays separate.
    """
    from .regional_pleats import Packing, Segment
    from ._native_signing import regional_assignment as ra
    from ._native_signing.native_hinge_pleats import construct_hinge_pleats
    from ._native_signing.native_hinge_phases import add_phase_constraints
    from ._native_signing.native_hinge_activity import add_longitudinal_hinge_constraints
    from ._native_signing.native_hinge_search import NativeRuleEncoding, NativeConstraints, NativeTerminalDirections
    from ._native_signing.native_contour_activity import build_contour_activity_proposal
    from ._native_signing.material import materialize, check_saved_candidate

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    if started >= deadline:
        raise NativeSigningResourceStop('Native signing deadline expired before source construction.')
    raw = native_packing.to_dict() if hasattr(native_packing, 'to_dict') else native_packing
    saved = raw['packing']
    recovery = saved['recovery']
    if recovery.get('chart_version') != 'native_contour_wrap_v1' or 'spine_branch' not in recovery:
        raise ValueError('Native contour signer requires the supported complete two-bank contour source.')
    if recovery.get('source_resolution', 1) != 1 or any(a.get('auxiliary_strips') for a in raw['allocations']):
        raise ValueError('Native contour signer does not support resolution recovery or auxiliary source rewrites.')
    branches = {b['name']: b for b in original_tree['children']}
    if set(branches) != {a['branch'] for a in raw['allocations']} or any(
            Q(str(branches[a['branch']]['length']))*5 != Q(str(a['grid_length'])) for a in raw['allocations']):
        raise ValueError('Native source ownership changed the requested branch inventory or lengths.')
    segments = tuple(Segment(tuple(map(Q, row['p1'])), tuple(map(Q, row['p2'])), row['role'])
        for row in saved['segments'])
    packing = Packing(segments, saved['grid_size'], recovery)
    budget = ra.WorkBudget(local_work_limit=100000000, child_limit=10000)
    # Preserve the original native work-count convention: unsigned lane
    # construction consumes wall time, while source choices charge WorkBudget.
    pleats, diagnostics = construct_hinge_pleats(segments, packing.grid_size,
        resolution_factor=1, continuation_recovery=True, deadline_monotonic=deadline)
    row = lambda s: dict(p1=list(map(str, s.p1)), p2=list(map(str, s.p2)), role=s.role)
    construction = dict(diagnostics=dict(grid_size=packing.grid_size), faces=[],
        structural_segments=list(map(row, segments)), pleats=list(map(row, pleats)))
    model = ra.build_model(construction, segments, budget=budget, allow_joint_strip_rule=True)
    encoding = NativeRuleEncoding(model)
    phases = add_phase_constraints(model, encoding, preserve_global_polarity=True)
    longitudinal = add_longitudinal_hinge_constraints(model, encoding, packing)
    terminal = NativeTerminalDirections(model, original_tree, packing)
    proposal = build_contour_activity_proposal(packing, original_tree, model,
        budget=budget, deadline_monotonic=deadline, allow_star=False)
    preferences = proposal['activity_by_variable_index'] if proposal.get('supported') else {}
    search = _Search(model, NativeConstraints(model, encoding, terminal), budget, preferences, deadline)
    sources = [dict(id=s.id, role=s.segment.role, p1=list(map(str, s.segment.p1)),
        p2=list(map(str, s.segment.p2)), atoms=[a.id for a in model.atoms if a.source_id == s.id])
        for s in model.sources]
    report = dict(valid=False, status='UNRESOLVED', backend='native_p57_region_signer',
        fresh_signing=True, packing_recomputed=False, persistent_frontier=False,
        original_branch_count=len(branches), candidates=[], phase_rules=phases,
        continuation_recovery=True,
        longitudinal_activity=longitudinal, terminal_directions=terminal.report,
        contour_activity_proposal=proposal)
    def save(path, value):
        path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    try:
        for number in range(1, 17):
            domains = search.next()
            if domains is None:
                report['status'] = 'SOURCE_DOMAIN_EXHAUSTED'
                break
            if any(next(ra._supported_rows(r, domains, budget), None) is None for r in model.relations) or not ra.closure_consistent(model, domains, complete=True):
                raise ValueError('Native source failed exact row and affine-closure replay.')
            candidate = out/('candidate_%04d' % number)
            candidate.mkdir()
            fold, provenance = materialize(model, domains, budget.to_dict())
            save(candidate/'candidate.fold', fold)
            save(candidate/'provenance.json', provenance)
            checked = check_saved_candidate(candidate/'candidate.fold', candidate/'provenance.json', sources,
                deadline_monotonic=deadline, evidence_directory=candidate, source_budget=budget)
            save(candidate/'check.json', checked)
            report['candidates'].append(dict(directory=str(candidate), valid=checked['valid'],
                stage=checked.get('stage'), reason=checked.get('reason'), faces=len(fold['faces_vertices'])))
            if checked['valid'] and checked.get('certificate_replay', {}).get('valid'):
                if time.monotonic() >= deadline:
                    raise NativeSigningResourceStop('Native deadline expired after physical proof replay.')
                report.update(valid=True, status='SIGNED_STATIC_ACCEPTED', fold=fold,
                    layer_order=checked['global']['layer_order'],
                    artifacts=dict(candidate=str(candidate/'candidate.fold'), provenance=str(candidate/'provenance.json'),
                        check=str(candidate/'check.json'), certificate=str(candidate/'global.json')))
                return report
            # A representation/resource stop does not authorize another source.
            if checked.get('global', {}).get('status') == 'unknown' or checked.get('status') == 'RESOURCE_UNKNOWN':
                raise NativeSigningResourceStop(checked.get('reason', 'Native physical check remains unresolved.'))
            if checked.get('global', {}).get('status') != 'infeasible':
                break
            search.reject(domains)
        else:
            report['status'] = 'CANDIDATE_LIMIT_UNKNOWN'
            raise NativeSigningResourceStop('Native signed-candidate allowance reached; compatibility unresolved.')
        return report
    except (NativeSigningResourceStop, ra.BudgetExceeded, TimeoutError):
        report['status'] = 'RESOURCE_UNKNOWN'
        raise
    finally:
        report.update(elapsed_seconds=time.monotonic()-started, counts=budget.to_dict(),
            states_popped=search.popped, states_expanded=search.expanded, children_pruned=search.pruned)
        save(out/'report.json', {key: value for key, value in report.items() if key != 'fold'})
