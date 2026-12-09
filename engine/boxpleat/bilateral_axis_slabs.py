"""Sufficient bilateral rows on one unrooted internal path.

The original numeric direction involution fixes the body path. Reflected
terminal slots have equal spans; any unique fixed terminal occupies the centre.
These are the existing native row/collar charts, not a new metric certificate.
"""
from .child_row_requirements import span_domains, sum_witnesses
from .internal_reflection_allocation import source_reflection, reflected_record
from .metric_rectangular_packing import MetricPackingError
from .path_slab_requirements import PathSlabRequirements

FAMILY = 'numeric_bilateral_axis_slabs_v1'


class BilateralAxisSlabs(PathSlabRequirements):
    def __init__(self, tree, oriented, root, n, paired, clipped, spend, stats):
        super().__init__(oriented, root, n, paired, clipped, spend, stats)
        self.reflection = source_reflection(tree, oriented, spend=spend)
        self.row_indices = {}
        self.span_cache = {}
        if not self.eligible:
            raise MetricPackingError('UNSUPPORTED_BILATERAL_SLAB: complete internal graph must be a path')
        sigma = self.reflection['edges']
        if any(self.reflection['vertices'][joint] != joint for joint in self.nodes):
            raise MetricPackingError('UNSUPPORTED_BILATERAL_SLAB: internal path must lie on the semantic axis')
        for joint in self.nodes:
            rows = oriented[joint]
            lookup = {edge['name']: i for i, (edge, _) in enumerate(rows)}
            if any(sigma[edge['name']] != edge['name'] for edge, child in rows if child):
                raise MetricPackingError('UNSUPPORTED_BILATERAL_SLAB: internal edges must be fixed')
            fixed = []; left = []; right = []; seen = set()
            for i in self.terminals[joint]:
                edge = rows[i][0]; name = edge['name']
                if name in seen:
                    continue
                mate = sigma[name]
                if mate not in lookup or rows[lookup[mate]][1] is not None:
                    raise MetricPackingError('UNSUPPORTED_BILATERAL_SLAB: terminal pair leaves its original joint')
                seen.update((name, mate))
                if mate == name:
                    fixed.append(i)
                else:
                    # Names break ties only after full numeric source matching.
                    a, b = sorted((i, lookup[mate]), key=lambda j: rows[j][0]['name'])
                    left.append(a); right.append(b)
            if len(fixed) > 1:
                raise MetricPackingError('UNSUPPORTED_BILATERAL_SLAB: at most one axial terminal per row')
            order = tuple(left + fixed + right[::-1])
            self.row_indices[joint] = order
            self.terminals[joint] = order
            self.lengths[joint] = tuple(rows[i][0]['grid_length'] for i in order)

    def spans(self, lengths, height, width, fixed_b, variable_b):
        key = (lengths, height, width, fixed_b, variable_b)
        if key not in self.span_cache:
            domains = []
            for position, k in enumerate(lengths):
                self.spend()
                bits = (variable_b[0] and position == 0,
                        variable_b[1] and position == len(lengths)-1)
                domains.append(span_domains(k, height, 2-sum(fixed_b), 2-sum(bits),
                                            fixed_b, bits, self.n, self.paired, self.clipped))
            # A mirrored row has symmetric spans. Keep only half as independent
            # variables; paired domains are intersected before materialization.
            half = len(domains)//2; reduced = []
            for i in range(half):
                intervals = []
                for a,b in domains[i]:
                    for c,d in domains[-1-i]:
                        self.spend(); lo=max(a,c); hi=min(b,d)
                        if lo<=hi: intervals.extend((2*x,2*x) for x in range(lo,hi+1))
                reduced.append(tuple(intervals))
            if len(domains)%2:
                reduced.append(domains[half])
            choices=[]
            for witness in sum_witnesses(reduced, width, self.spend):
                sides=tuple(value//2 for value in witness[:half])
                centre=(witness[-1],) if len(domains)%2 else ()
                choices.append(sides+centre+sides[::-1])
            self.span_cache[key]=tuple(choices)
        return self.span_cache[key]

    def gaps(self, lengths, width, fixed_b, variable_b, ordering_policy=None):
        return tuple((height,height) for height in range(1,self.n+1)
                     if self.spans(lengths,height,width,fixed_b,variable_b))

    def plans(self):
        for plan in super().plans():
            yield dict(plan, family=FAMILY, ordering_policy='numeric_reflected_terminal_slots_v1')

    def layouts(self, joint, rect):
        order=self.row_indices[joint]; rows=self.oriented[joint]
        lengths=tuple(rows[i][0]['grid_length'] for i in order)
        fixed_b=(rect[1]==0,rect[3]==self.n)
        variable_b=(rect[0]==0,rect[2]==self.n)
        for spans in self.spans(lengths,rect[3]-rect[1],rect[2]-rect[0],fixed_b,variable_b):
            cursor=rect[0]; result=[]
            for i,span in zip(order,spans):
                result.append((i,(cursor,rect[1],cursor+span,rect[3])))
                cursor+=span
            yield tuple(result)

    @staticmethod
    def chart_key(record):
        def point_key(front):
            if front is None:return None
            return front.get('side'),tuple(sorted((tuple(front['p1']),tuple(front['p2']))))
        return (tuple(record['outer_rect']),tuple(sorted(map(tuple,record['owned_rectangles']))),
                tuple(record['inner_rect']) if 'inner_rect' in record else None,
                record.get('front_mode'), point_key(record.get('selected_boundary_front')),
                tuple(record.get('virtual_return_front',{}).get('affine',())),
                point_key(record.get('active_boundary_axis_seed')))

    def chart_compatible(self, record, accepted):
        mate=self.reflection['edges'][record['branch']]
        if mate == record['branch']:
            other=record
        else:
            other=next((r for r in accepted if r['branch']==mate),None)
            if other is None:return True
        edges={edge['name']:edge for rows in self.oriented.values() for edge,_ in rows}
        reflected=reflected_record(other,self.n,self.reflection,edges,self.spend)
        return self.chart_key(record)==self.chart_key(reflected)
