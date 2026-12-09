"""Optional chain/multirow dimensions and matching lazy slicing witnesses.

D fixes the continuation's absolute-square axis/side. M uses the existing
partition engine with complete, same-family wildcard children. Neither numeric
relation admits native maps; all alternative witnesses remain available.
"""
from .star_partition_requirements import StarPartitionRequirements

FAMILY = 'absolute_square_chain_multirow_requirements_v1'
STATES = tuple((axis, side) for axis in (0, 1) for side in (0, 1))


class ChainMultirowRequirements:
    def __init__(self, oriented, root, n, paired, clipped, spend, stats):
        self.oriented = oriented; self.root = root; self.n = n
        self.paired = paired; self.clipped = clipped
        self.spend = spend; self.stats = stats; self.families = {}

    def joint(self, joint):
        self.spend()
        if joint not in self.families:
            self.families[joint] = _JointChainRequirements(self, joint)
        return self.families[joint]


class _JointChainRequirements(StarPartitionRequirements):
    """The inherited table/layout methods are M, with family-specific atoms."""
    def __init__(self, requirements, joint):
        self.requirements = requirements; self.joint_id = joint
        self.original_rows = requirements.oriented[joint]
        keys = tuple(('ORIGINAL_EDGE', edge['name']) for edge, _ in self.original_rows)
        lengths = tuple(edge['grid_length'] for edge, _ in self.original_rows)
        super().__init__(keys, lengths, requirements.n, requirements.paired,
                         requirements.clipped, requirements.spend, requirements.stats)
        self.atom_cache = {}; self.demand_cache = {}
        self.internal = tuple(sorted((i for i, (_, child) in enumerate(self.original_rows)
                                      if child is not None), key=lambda i: self.original_rows[i][0]['name']))

    def counts_for(self, original_index):
        return tuple(int(original_index in group) for group in self.groups)

    def finish(self, rows, flags):
        """Apply the same actual-Q validity restriction as the partition engine."""
        for height in range(1, self.n + 1):
            valid = 0
            for width in self.packed.values(rows[height]):
                self.spend()
                if self.valid(width, height, flags):
                    valid |= 1 << (self.packed.q * width)
            rows[height] = valid
        self.spend(self.n + 1); rows = tuple(rows)
        return rows, self.transpose(rows)

    def atom_table(self, original_index, state, flags):
        self.spend(); key = (original_index, state, flags)
        if key in self.atom_cache: return self.atom_cache[key]
        self.spend(self.n + 1); rows = [0] * (self.n + 1)
        edge, child = self.original_rows[original_index]
        if child is None:
            index = next(i for i, group in enumerate(self.groups) if original_index in group)
            super().singleton_rows(index, flags, rows)
        else:
            rx = 2 - sum(flags[:2]); ry = 2 - sum(flags[2:]); k = edge['grid_length']
            if (rx > 0 and ry > 0) or rx + ry == 1:
                family = self.requirements.joint(child)
                source = family.demand_table(state, flags)[0]
                for height in range(1, self.n + 1):
                    self.spend(); inner_height = height - ry * k
                    if inner_height <= 0 or not self.axis_valid(height, flags[2:]): continue
                    for inner_width in self.packed.values(source[inner_height]):
                        self.spend(); width = inner_width + rx * k
                        if self.valid(width, height, flags):
                            rows[height] |= 1 << (self.packed.q * width)
            else:
                self.stats['recursive_region_collar_rejections'] += 1
        result = self.finish(rows, flags)
        self.atom_cache[key] = result
        return result

    def singleton_rows(self, index, flags, rows):
        # Off-chain internal atoms lift D[child,*], never generic support.
        source = self.atom_table(self.groups[index][0], None, flags)[0]
        for height in range(1, self.n + 1):
            self.spend(); rows[height] |= source[height]

    def demand_table(self, state, flags):
        self.spend(); key = (state, flags)
        if key in self.demand_cache: return self.demand_cache[key]
        self.stats['chain_multirow_demand_tables'] += 1
        self.spend(self.n + 1); rows = [0] * (self.n + 1)
        if state is None:
            for choice in STATES:
                source = self.demand_table(choice, flags)[0]
                for height in range(1, self.n + 1):
                    self.spend(); rows[height] |= source[height]
            result = self.finish(rows, flags)
        elif not self.internal:
            # A chain end imposes no artificial direction on terminal charts.
            result = self.table(self.counts, flags)
        elif len(self.original_rows) == 1:
            result = self.atom_table(self.internal[0], state, flags)
        else:
            axis, side = state
            low_flags, high_flags = self.child_flags(flags, axis)
            outer_flags, block_flags = (low_flags, high_flags) if side == 0 else (high_flags, low_flags)
            self.spend(self.n + 1); normal = [0] * (self.n + 1)
            for index in self.internal:
                one = self.counts_for(index)
                rest = tuple(c - a for c, a in zip(self.counts, one))
                outer = self.atom_table(index, state, outer_flags)[axis]
                block = self.table(rest, block_flags)[axis]
                for fixed in range(1, self.n + 1):
                    self.spend(); normal[fixed] |= self.packed.sumset(outer[fixed], block[fixed])
            if axis == 0: rows = normal
            else: rows = list(self.transpose(normal))
            result = self.finish(rows, flags)
        self.demand_cache[key] = result
        return result

    def chain_layouts_in(self, rect, state=None):
        """Recover D cuts from exactly the supports used to accept this state."""
        x0, y0, x1, y1 = rect; n = self.n
        self.spend()
        if not (0 <= x0 < x1 <= n and 0 <= y0 < y1 <= n): return
        flags = (x0 == 0, x1 == n, y0 == 0, y1 == n)
        width = x1 - x0; height = y1 - y0
        if not self.packed.contains(self.demand_table(state, flags)[0][height], width): return
        if state is None:
            # Wildcard is an existential union, including for a sole child.
            for choice in STATES:
                yield from self.chain_layouts_in(rect, choice)
            return
        if not self.internal:
            for layout, cuts in self.layouts_in(rect):
                yield layout, cuts, dict(operation='CHAIN_END', continuation_index=None,
                                        absolute_q_state=state, requirements_family=FAMILY)
            return
        if len(self.original_rows) == 1:
            yield ((self.internal[0], rect),), (), dict(operation='SINGLE_CHILD',
                continuation_index=self.internal[0], absolute_q_state=state, requirements_family=FAMILY)
            return
        axis, side = state
        low_flags, high_flags = self.child_flags(flags, axis)
        outer_flags, block_flags = (low_flags, high_flags) if side == 0 else (high_flags, low_flags)
        fixed = height if axis == 0 else width; total = width if axis == 0 else height
        for index in self.internal:
            one = self.counts_for(index)
            rest = tuple(c - a for c, a in zip(self.counts, one))
            labels = tuple(tuple(i for i in group if i != index) for group in self.groups)
            outer_support = self.atom_table(index, state, outer_flags)[axis][fixed]
            block_support = self.table(rest, block_flags)[axis][fixed]
            for span in self.packed.values(outer_support):
                if span >= total or not self.packed.contains(block_support, total - span): continue
                outer = list(rect); block = list(rect)
                cut = rect[axis] + span if side == 0 else rect[axis + 2] - span
                outer[axis + 2 if side == 0 else axis] = cut
                block[axis if side == 0 else axis + 2] = cut
                outer = tuple(outer); block = tuple(block)
                for layout, cuts in self.layouts_in(block, counts=rest, labels=labels):
                    self.stats['chain_group_layout_candidates'] += 1
                    yield ((index, outer),) + layout, ((axis, cut),) + cuts, dict(
                        operation='CONTINUATION_AND_WHOLE_GROUP', continuation_index=index,
                        absolute_q_state=state, complementary_rectangle=block,
                        requirements_family=FAMILY)
