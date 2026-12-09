"""Default-off bounded charts on complete recursive ownership (PROXY).

The rectangle search is unchanged. This preference folds retained terminal
paper and is not a larger allocation domain or an appearance score.
"""
from copy import deepcopy
from fractions import Fraction as Q

from . import internal_edge_allocation as old
from . import repeated_returns as returns
from .internal_boundary_fronts import SIDE_NAMES
from .metric_rectangular_packing import MetricRectangularPacking
from .regional_pleats import Packing, Segment, RegionalPleatError, _intersections

POLICY = 'complete_ownership_bounded_returns_before_retained_chart_v1'
CHART_KEYS = ('front_mode', 'chart_version', 'front_provenance',
              'selected_boundary_front', 'midpoint_seam', 'return_tie_seam',
              'virtual_return_front', 'active_boundary_axis_seed', 'repeated_return_chart')


def _with_chart(allocation, chosen):
    result = deepcopy(allocation)
    for key in CHART_KEYS:
        result.pop(key, None)
    result.update(deepcopy(chosen))
    return result


def _contains(poly, point):
    turns = [(b[0]-a[0])*(point[1]-a[1])-(b[1]-a[1])*(point[0]-a[0])
             for a,b in zip(poly, poly[1:]+poly[:1])]
    return all(x >= 0 for x in turns) or all(x <= 0 for x in turns)


def _values(allocation, sectors, point, level, inherited):
    values = set()
    for _, front, _, poly in sectors:
        if not _contains(poly, point):
            continue
        tangent = 1 if front[0] else 0
        coordinate = point[tangent]
        band = coordinate.numerator // coordinate.denominator
        phase = int(front[2]+level) % 2 if inherited or allocation.get('front_mode') == returns.MODE else 0
        slope = 1 if (band+phase) % 2 == 0 else -1
        values.add((level+old._value(front, point),
                    slope*coordinate+(-band if slope == 1 else band+1)))
    if len(values) != 1:
        raise RegionalPleatError('return_selection', 'shared-edge trace has ambiguous controlling maps')
    return next(iter(values))


def complete_connection_traces(allocations, n, levels, interfaces, changed, *, inherited):
    """Check each complete actual owner interface through all affine pieces.

    Sector intersections and integer tau bends partition the entire interval.
    Endpoints and interiors bind each linear piece on both original owners;
    no sampled CP vertex subset or original REAL trace stands in for a neighbor.
    """
    lookup = {a['branch']:a for a in allocations}
    sectors = {name:list(returns._sectors(a,n)) for name,a in lookup.items()}
    measurements = []
    for joint, names, line in interfaces:
        if not set(names) & changed:
            continue
        axis = 0 if line.p1[0] != line.p2[0] else 1
        points = {line.p1,line.p2}
        for name in names:
            for _,_,_,poly in sectors[name]:
                for p,q in zip(poly,poly[1:]+poly[:1]):
                    points.update(_intersections(line,Segment(p,q,'ridge')))
        for value in range(n+1):
            point = list(line.p1);point[axis] = Q(value)
            if old._on(tuple(point),line):points.add(tuple(point))
        cuts = sorted(points,key=lambda p:p[axis])
        probes = cuts + [tuple((p[i]+q[i])/2 for i in (0,1)) for p,q in zip(cuts,cuts[1:])]
        for point in probes:
            values = [_values(lookup[name],sectors[name],point,Q(levels[lookup[name]['parent_joint']]),inherited)
                      for name in names]
            if values[0] != values[1]:
                raise RegionalPleatError('return_selection',
                    'complete original attachment disagrees: '+','.join(names)+' at '+str(point))
        measurements.append(dict(joint=joint,branches=list(names),**old._js(line),
                                 affine_intervals=len(cuts)-1,exact_trace_match=True))
    return measurements


def prefer_bounded_returns(result):
    """Derive sides from ownership; try each reflected orbit before fallback."""
    n = result.packing.grid_size
    recovery = deepcopy(result.packing.recovery)
    allocations = deepcopy(list(result.allocations))
    interfaces = old._interfaces(allocations,n)
    reflection = recovery.get('reflection')
    pairing = reflection['edges'] if reflection else {a['branch']:a['branch'] for a in allocations}
    edge_lookup = {e['name']:e for e in recovery['source_tree']['children']}
    inherited = bool(recovery['options'].get('allow_unit_grid_allocation') or
                     recovery['options'].get('allow_clipped_return_fronts'))
    if not inherited:
        raise RegionalPleatError('return_selection', 'bounded return preference requires the existing inherited-phase domain')
    processed = set(); decisions = []; selected = 0
    for name in sorted(pairing):
        if name in processed:continue
        mate = pairing[name]; orbit = {name,mate};processed.update(orbit)
        lookup = {a['branch']:a for a in allocations}; original = lookup[name]
        if original['kind'] != 'flap':continue
        decision = dict(branches=sorted(orbit),retained_modes={o:lookup[o].get('front_mode','REAL_ROOT') for o in orbit},
                        attempts=[],ineligible_sides=[],selected='RETAINED_CHART')
        for side in SIDE_NAMES:
            if reflection and mate == name and side in ('left','right'):
                decision['ineligible_sides'].append(dict(side=side,reason='not invariant under required reflection'))
                continue
            try:
                chosen,_ = returns.chart(original,n,side)
                if chosen['front_mode'] != returns.MODE:
                    # A single full return already belongs to the retained menu.
                    continue
                candidate = _with_chart(original,chosen); replacements = {name:candidate}
                if mate != name:
                    from .internal_reflection_allocation import reflected_record
                    mirrored = reflected_record(candidate,n,reflection,edge_lookup)
                    # Retain the mate's actual original attachment/owner ledger.
                    replacements[mate] = _with_chart(lookup[mate],{k:mirrored[k] for k in CHART_KEYS if k in mirrored})
            except RegionalPleatError as exc:
                decision['ineligible_sides'].append(dict(side=side,reason=str(exc)))
                continue
            trial = [replacements.get(a['branch'],a) for a in allocations]
            try:
                traces = complete_connection_traces(trial,n,recovery['joint_levels'],interfaces,orbit,inherited=inherited)
            except RegionalPleatError as exc:
                decision['attempts'].append(dict(side=side,status='REJECTED_CONNECTION',reason=str(exc)))
                continue
            decision['attempts'].append(dict(side=side,status='SELECTED',complete_connections=traces))
            decision['selected'] = returns.MODE
            decision['selected_sides'] = {o:replacements[o]['selected_boundary_front']['side'] for o in orbit}
            allocations = trial;selected += len(orbit)
            break
        decision['fallback'] = bool(decision['attempts'] and decision['selected'] == 'RETAINED_CHART')
        decisions.append(decision)
    recovery['options']['prefer_bounded_repeated_returns'] = True
    recovery['search']['bounded_return_selection'] = dict(policy=POLICY,rectangle_domain='UNCHANGED',
        selected_owner_count=selected,decisions=decisions,ordinary_alternative='retained complete recursive chart')
    recovery['internal_edge_allocations'] = allocations
    if not selected:
        return MetricRectangularPacking(Packing(result.packing.segments,n,recovery),tuple(allocations),result.joint_hinges)
    recovery['options']['allow_repeated_returns'] = True
    recovery['chart_version'] = returns.VERSION
    recovery['transverse_phase_rule'] = dict(old.UNIT_PHASE_RULE)
    structural,ancestry = returns._structural(allocations,n,result.joint_hinges)
    recovery['bounded_return_ancestry'] = ancestry
    if recovery['options'].get('preserve_owner_pair_hinges'):
        index = {s:i for i,s in enumerate(structural)}
        recovery['owner_pair_hinge_sources'] = [dict(segment_index=index[s],joint=j,branches=list(owners),**old._js(s))
                                               for j,owners,s in interfaces]
    return MetricRectangularPacking(Packing(structural,n,recovery),tuple(allocations),result.joint_hinges)
