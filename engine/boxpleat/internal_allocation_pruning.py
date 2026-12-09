"""Bounded necessary conditions for the optional PROXY rectangle allocator.

A completed scan is only a relaxation. Incomplete scans are UNKNOWN and cannot
reject material. No child solve or chosen-dependent topology enters this cache.
"""
from collections import OrderedDict

IMPOSSIBLE = 'IMPOSSIBLE'
NOT_DISPROVED = 'NOT_DISPROVED'
UNKNOWN = 'UNKNOWN'
QUERY_WORK_LIMIT = 250_000
TOTAL_WORK_LIMIT = 1_000_000
CACHE_ENTRIES = 128
CACHE_CELLS = 65_536


class _Incomplete(Exception):
    pass


class RemainingPaperPruner:
    """All-position domains with fixed work limits and a bounded pure-result LRU.

Work units: one rectangle descriptor, one branch-local predicate visit, one
cell occupancy/union visit, one branch aggregate, or one cache-key cell/branch.
Every unit also consumes the enclosing allocator's unchanged total allowance.
"""
    def __init__(self, n, branches_by_joint, requested, local_predicate, spend,
                 diagnostics, *, query_work_limit=None, total_work_limit=None,
                 cache_entries=None, cache_cells=None):
        self.n = n
        self.branches = branches_by_joint
        self.requested = requested
        self.local_predicate = local_predicate
        self.spend = spend
        self.diagnostics = diagnostics
        self.query_limit = QUERY_WORK_LIMIT if query_work_limit is None else query_work_limit
        self.total_limit = TOTAL_WORK_LIMIT if total_work_limit is None else total_work_limit
        self.cache_limit = CACHE_ENTRIES if cache_entries is None else cache_entries
        self.cell_limit = CACHE_CELLS if cache_cells is None else cache_cells
        for value in (self.query_limit, self.total_limit, self.cache_limit, self.cell_limit):
            if type(value) is not int or value < 0:
                raise ValueError('pruning engineering limits must be nonnegative integers')
        self.used = 0
        self.query_used = 0
        self.cache = OrderedDict()
        self.retained_cells = 0
        self.last_reason = None

    def _inc(self, key, count=1):
        self.diagnostics[key] = self.diagnostics.get(key, 0) + count

    def _work(self, kind, count=1):
        # Never partially perform an uncharged batch. Reaching this engineering
        # limit disables a relaxation; it does not exhaust geometric search.
        if self.query_used + count > self.query_limit or self.used + count > self.total_limit:
            raise _Incomplete
        self.query_used += count
        self.used += count
        self._inc('helper_work', count)
        self._inc(kind, count)
        self.spend(count)

    def check(self, joint, pocket, remaining, unfilled):
        self._inc('residual_calls')
        self.query_used = 0
        self.last_reason = None
        try:
            self._work('helper_key_work', len(unfilled) + len(remaining) + 1)
            key = (joint, pocket, remaining, unfilled)
            if key in self.cache:
                self._inc('cache_hits')
                status, reason, size = self.cache.pop(key)
                self.cache[key] = (status, reason, size)
                self.last_reason = reason
                return status
            self._inc('cache_misses')
            result, reason = self._scan(joint, pocket, remaining, unfilled)
        except _Incomplete:
            self._inc('residual_unknown')
            return UNKNOWN
        self._inc('residual_completed')
        self.last_reason = reason
        if result == IMPOSSIBLE:
            self._inc('residual_reject_' + reason)
        size = len(unfilled) + len(remaining) + 1
        if self.cache_limit and size <= self.cell_limit:
            while self.cache and (len(self.cache) >= self.cache_limit or self.retained_cells + size > self.cell_limit):
                _, (_, _, old_size) = self.cache.popitem(last=False)
                self.retained_cells -= old_size
                self._inc('cache_evictions')
            self.cache[key] = (result, reason, size)
            self.retained_cells += size
        return result

    def _scan(self, joint, pocket, remaining, unfilled):
        if not remaining:
            return (IMPOSSIBLE, 'uncovered') if unfilled else (NOT_DISPROVED, None)
        if not unfilled:
            return IMPOSSIBLE, 'empty_domain'
        # Loose exact-length terminal ceilings are safe at any global B status.
        x0, y0, x1, y1 = pocket
        area = len(unfilled)
        upper = 0
        for index in remaining:
            self._work('helper_branch_work')
            e, child = self.branches[joint][index]
            k = e['grid_length']
            cap = (k*k if e['name'] in self.requested else
                   min((x1-x0)*(y1-y0), 2*k*max(x1-x0, y1-y0))//4)
            upper += min(area, cap) if child is None else area
        if upper < area:
            return IMPOSSIBLE, 'high_area'
        minima = {i: None for i in remaining}
        maxima = {i: 0 for i in remaining}
        covered = set()
        # Scan positions/endpoints once, sharing each full OUTER footprint among
        # all branch predicates. No current-anchor assumption is allowed here.
        for x in range(x0, x1, 2):
            for y in range(y0, y1, 2):
                for right in range(x+2, x1+1, 2):
                    for bottom in range(y+2, y1+1, 2):
                        self._work('helper_descriptors')
                        rect = (x, y, right, bottom)
                        self.diagnostics['last_helper_context'] = {
                            'joint': joint, 'pocket': pocket, 'rectangle': rect,
                            'phase': 'all_position_descriptor'}
                        eligible = []
                        for index in remaining:
                            self.diagnostics['last_helper_context']['branch'] = self.branches[joint][index][0]['name']
                            self._work('helper_local_predicates')
                            reason = self.local_predicate(joint, index, rect)
                            if reason is None:
                                eligible.append(index)
                            else:
                                self._inc('helper_local_reject_' + reason)
                        if not eligible:
                            continue
                        cells = []
                        fits = True
                        for a in range(x, right, 2):
                            for b in range(y, bottom, 2):
                                self._work('helper_occupancy_work')
                                if (a, b) not in unfilled:
                                    fits = False
                                    break
                                cells.append((a, b))
                            if not fits:
                                break
                        if not fits:
                            continue
                        self._work('helper_union_work', len(cells))
                        covered.update(cells)
                        for index in eligible:
                            self._work('helper_branch_work')
                            size = len(cells)
                            minima[index] = size if minima[index] is None else min(minima[index], size)
                            maxima[index] = max(maxima[index], size)
        # These claims require the entire all-position scan, never a prefix.
        if any(value is None for value in minima.values()):
            return IMPOSSIBLE, 'empty_domain'
        if sum(minima.values()) > area:
            return IMPOSSIBLE, 'low_area'
        if sum(maxima.values()) < area:
            return IMPOSSIBLE, 'high_area'
        if covered != unfilled:
            return IMPOSSIBLE, 'uncovered'
        return NOT_DISPROVED, None
