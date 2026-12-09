"""Bounded request-owned reuse of completed native pocket-cover geometry.

Entries contain a whole terminal rectangle cover and its exact continuation,
or exhaustion of that geometric continuation. External owners, interface maps,
signs and layers are always admitted again by the ordinary caller.
"""
from collections import OrderedDict
import json

from .terminal_pocket_frontier import TerminalPocketFrontier

_CURRENT_CURSOR = object()


def _charge_tree(value, spend):
    """Charge the actual serialized geometry/cursor traversal to the request."""
    pending = [value]
    while pending:
        row = pending.pop()
        spend()
        if isinstance(row, dict):
            pending.extend(row.values())
        elif isinstance(row, (list, tuple)):
            pending.extend(row)


class NativePocketCoverCache:
    """An LRU geometry cache owned by one allocation request/frontier instance.

    Geometry depends on original terminal names/depths, actual in-square cells,
    native front choices and the incoming continuation. Original outside owners
    do not enter this search. Reusing its output carries no acceptance result.
    An interrupted fill or hit inserts no new completed entry.
    """
    def __init__(self, *, max_entries=16, max_bytes=2_000_000):
        if (type(max_entries) is not int or max_entries < 1 or
                type(max_bytes) is not int or max_bytes < 1):
            raise ValueError('pocket cache bounds must be positive integers')
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.entries = OrderedDict()
        self.bytes = 0
        self.hits = self.fills = self.evictions = 0

    def next_layout(self, cells, branches, n, spend, *, cursor=None,
                    allow_boundary_return_fronts=True, allow_clipped_return_fronts=True,
                    cooperative=False, origin_cursor=_CURRENT_CURSOR):
        """Return a complete cover/next cursor, or a geometric EXHAUSTED result.

        Each result has ``status``, ``layout``, ``cursor`` and ``cache_hit``.
        A cursor restores native pending choices if this bounded cache has been
        evicted or its request was resumed in a new process. Cooperative calls
        may return uncached PENDING results. The caller retains origin_cursor
        at the start of that whole-cover search until LAYOUT or EXHAUSTED, so
        the eventual completed result can serve an equivalent duplicate bank.
        """
        cells = tuple(sorted(set(map(tuple, cells))))
        branches = tuple((name, length) for name, length in branches)
        if (type(n) is not int or n < 1 or
                any(len(cell) != 2 or any(type(value) is not int or not 0 <= value < n
                                         for value in cell) for cell in cells) or
                len({name for name, _ in branches}) != len(branches) or
                any(type(length) is not int or length <= 0 for _, length in branches)):
            raise ValueError('pocket cache needs original in-square cells and distinct positive-depth owners')
        origin = cursor if origin_cursor is _CURRENT_CURSOR else origin_cursor
        domain = dict(schema='p57.native_completed_pocket_geometry.v1', cells=cells,
            branches=branches, n=n, returned=allow_boundary_return_fronts,
            clipped=allow_clipped_return_fronts, cursor=origin)
        if cooperative and cursor is not None and cursor != origin:
            # The unchanged geometry and logical starting cursor were charged
            # before this pending continuation. Charge its request checkpoint;
            # proposal, mask and front work continue in the native frontier.
            spend()
        else:
            _charge_tree(domain, spend)
        if cells:
            xs, ys = zip(*cells)
            bounds = min(xs), min(ys), max(xs)+1, max(ys)+1
        else:
            bounds = (0, 0, n, n)
        def debit(count=1):
            for _ in range(count):
                spend()
        search = TerminalPocketFrontier(bounds, branches, n, debit,
            allow_boundary_return_fronts=allow_boundary_return_fronts,
            allow_clipped_return_fronts=allow_clipped_return_fronts,
            cursor=cursor, domain_cells=cells)
        if origin is not None and (origin.get('binding') != search.binding or
                                   origin.get('schema') != search.state['schema']):
            raise ValueError('pocket cover origin changed native geometry or fronts')
        if search.state['published_count'] != (0 if origin is None else origin['published_count']):
            raise ValueError('pocket cover origin and active continuation name different results')
        key = json.dumps(domain, sort_keys=True, separators=(',', ':'))
        if key in self.entries:
            encoded = self.entries[key]
            result = json.loads(encoded)
            _charge_tree(result, spend)
            self.entries.move_to_end(key)
            self.hits += 1
            result['cache_hit'] = True
            return result
        try:
            layout = search.next_layout(cooperative=cooperative)
        except StopIteration:
            result = dict(status='EXHAUSTED', layout=None, cursor=search.cursor(), cache_hit=False)
        else:
            if layout is None:
                spend()
                return dict(status='PENDING', layout=None, cursor=search.cursor(), cache_hit=False)
            result = dict(status='LAYOUT', layout=layout, cursor=search.cursor(), cache_hit=False)
        _charge_tree(result, spend)
        encoded = json.dumps(result, sort_keys=True, separators=(',', ':'))
        size = len(key.encode())+len(encoded.encode())
        self.fills += 1
        if size <= self.max_bytes:
            while self.entries and (len(self.entries) >= self.max_entries or self.bytes+size > self.max_bytes):
                old_key, old_value = self.entries.popitem(last=False)
                self.bytes -= len(old_key.encode())+len(old_value.encode())
                self.evictions += 1
            self.entries[key] = encoded
            self.bytes += size
        # Return detached JSON-shaped values on misses as well as hits. The
        # caller may retain a cursor without mutating this cache's completion.
        return json.loads(encoded)
