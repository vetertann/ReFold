"""JSON resumable native pocket search on an exact original-cell domain."""
from copy import deepcopy
from hashlib import sha256
from heapq import heappop, heappush
import json

from .internal_boundary_fronts import leaf_charts


class TerminalPocketFrontier:
    """First-unfilled-cell tiling of actual cells with an explicit DFS stack.

    Completed expansions remain on the stack. Resuming a yielded result never
    replays earlier rectangle proposals or native front support checks.
    """
    def __init__(self, rect, branches, n, spend, *, allow_boundary_return_fronts=True,
                 allow_clipped_return_fronts=True, stats=None, cursor=None,
                 domain_cells=None, square_tips=False, square_tip_branches=None):
        self.rect, self.branches, self.n = tuple(rect), tuple(branches), n
        self.spend, self.stats = spend, {} if stats is None else stats
        self.returned, self.clipped = allow_boundary_return_fronts, allow_clipped_return_fronts
        self.square_tips = square_tips
        self.square_tip_branches = (frozenset(index for index,_ in branches)
            if square_tip_branches is None else frozenset(square_tip_branches))
        frozen = [rect, branches, n, self.returned, self.clipped]
        if square_tips:frozen.append({'square_tips': True,
            'square_tip_branches': sorted(self.square_tip_branches)})
        domain = None if domain_cells is None else frozenset(map(tuple, domain_cells))
        if domain is not None:
            if not (0 <= rect[0] < rect[2] <= n and 0 <= rect[1] < rect[3] <= n):
                raise ValueError('pocket domain bounds must remain inside the original square')
            if any(len(cell) != 2 or any(type(v) is not int for v in cell) or
                   not (rect[0] <= cell[0] < rect[2] and rect[1] <= cell[1] < rect[3])
                   for cell in domain):
                raise ValueError('pocket domain contains a cell outside its original bounds')
            frozen.append(sorted(domain))
        self.binding = sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
        for key in ('pocket_states', 'pocket_rectangles', 'pocket_support_checks',
                    'pocket_gap_moves', 'pocket_layouts', 'pocket_cached_rejections'):
            self.stats.setdefault(key, 0)
        self.lengths = dict(branches)
        self.x0, self.y0, self.x1, self.y1 = rect
        self.width, self.height = self.x1-self.x0, self.y1-self.y0
        self.whole = (1 << (self.width*self.height))-1
        if domain is not None:
            self.whole = sum(1 << ((y-self.y0)*self.width+x-self.x0) for x, y in domain)
        if cursor is None:
            self.state = dict(schema='p57.terminal_pocket_cursor.v1', binding=self.binding,
                stack=[dict(kind='place', remaining=list(self.lengths), occupied=0, selected=[])],
                masks={}, supports={}, emitted=[], failed=[], published_count=0)
            counts = (int(self.x0 != 0)+int(self.x1 != n), int(self.y0 != 0)+int(self.y1 != n))
            if (not branches or self.whole.bit_count() < sum(k*k for _, k in branches) or
                any(span < count*max(self.lengths.values()) for span, count in
                    zip((self.width, self.height), counts))):
                self.state['stack'] = []
        else:
            self.state = deepcopy(cursor)
            if self.state.get('schema') != 'p57.terminal_pocket_cursor.v1' or self.state.get('binding') != self.binding:
                raise ValueError('pocket continuation changed input or native fronts')

    def cursor(self):
        return deepcopy(self.state)

    def mask(self, box):
        key = ','.join(map(str, box))
        if key not in self.state['masks']:
            left, bottom, right, top = box
            row = ((1 << (right-left))-1) << (left-self.x0)
            value = 0
            for y in range(bottom, top):
                value |= row << ((y-self.y0)*self.width)
            self.spend(top-bottom)
            self.state['masks'][key] = value
        return self.state['masks'][key]

    def supported(self, index, box):
        k = self.lengths[index]
        key = ','.join(map(str, (k, *box)))
        if key not in self.state['supports']:
            self.spend()
            self.stats['pocket_support_checks'] += 1
            spans = box[2]-box[0], box[3]-box[1]
            counts = (int(box[0] != 0)+int(box[2] != self.n),
                      int(box[1] != 0)+int(box[3] != self.n))
            sufficient = all(span >= count*k for span, count in zip(spans, counts))
            real = sufficient and any(count and span == count*k for span, count in zip(spans, counts))
            returned = sufficient and any(count == 1 and (
                (self.returned and span == 2*k) or (self.clipped and k < span < 2*k))
                for span, count in zip(spans, counts))
            self.state['supports'][key] = bool((real or returned) and leaf_charts(
                box, self.n, k, self.returned, allow_clipped_return_fronts=self.clipped, spend=self.spend))
        return self.state['supports'][key]

    @staticmethod
    def canonical(selected):
        return sorted(selected, key=lambda row: row[0])

    def first_cell(self, unfilled):
        offset = (unfilled & -unfilled).bit_length()-1
        return self.x0+offset % self.width, self.y0+offset//self.width

    def _advance_rectangles(self, task):
        remaining, selected, occupied = task['remaining'], task['selected'], task['occupied']
        if task['right'] > self.x1:
            task['kind'] = 'dispatch_rectangles'
            self.state['stack'].append(task)
            return
        ax, ay = task['anchor']
        if not task['box_ready']:
            self.spend()
            box = [ax, ay, task['right'], task['top']]
            footprint = self.mask(box)
            task.update(box=box, footprint=footprint, box_ready=True, name_index=0)
            if footprint & occupied or footprint & ~self.whole:
                task['name_index'] = len(remaining)
        if task['name_index'] < len(remaining):
            index = remaining[task['name_index']]
            if self.supported(index, task['box']):
                self.stats['pocket_rectangles'] += 1
                priority = [-task['footprint'].bit_count(), index,
                            task['box'], task['footprint']]
                if self.square_tips:
                    from .native_square_tip_seeds import square_tip_center
                    priority.insert(0, index not in self.square_tip_branches or
                        square_tip_center(task['box'], self.n, k=self.lengths[index]) is None)
                heappush(task['candidates'], priority)
            task['name_index'] += 1
        if task['name_index'] == len(remaining):
            task.update(top=task['top']+1, box_ready=False)
            if task['top'] > self.y1:
                task.update(right=task['right']+1, top=ay+1)
        self.state['stack'].append(task)

    def _advance_moves(self, task):
        selected, occupied = task['selected'], task['occupied']
        if task['position'] == len(selected):
            for _, position, changed, added in reversed(sorted(task['moves'])):
                self.stats['pocket_gap_moves'] += 1
                index, previous = selected[position]
                updated = selected[:position]+[[index, changed]]+selected[position+1:]
                change = dict(branch_index=index, before=previous, after=changed,
                              added_cells=added.bit_count())
                self.state['stack'].append(dict(kind='close', selected=updated,
                    occupied=occupied | added, seen=task['seen'], changes=task['changes']+[change]))
            return
        index, box = selected[task['position']]
        if not task['limits_ready']:
            left, bottom, right, top = box
            ax, ay = task['anchor']
            limits = []
            if bottom <= ay < top:
                if ax < left: limits.extend((0, end) for end in range(ax, self.x0-1, -1))
                if ax >= right: limits.extend((2, end) for end in range(ax+1, self.x1+1))
            if left <= ax < right:
                if ay < bottom: limits.extend((1, end) for end in range(ay, self.y0-1, -1))
                if ay >= top: limits.extend((3, end) for end in range(ay+1, self.y1+1))
            task.update(limits=limits, limit_index=0, limits_ready=True, original=self.mask(box))
        if task['limit_index'] < len(task['limits']):
            side, endpoint = task['limits'][task['limit_index']]
            self.spend()
            changed = list(box); changed[side] = endpoint
            added = self.mask(changed) ^ task['original']
            if not (added & occupied or added & ~self.whole) and self.supported(index, changed):
                task['moves'].append([-added.bit_count(), task['position'], changed, added])
            task['limit_index'] += 1
        if task['limit_index'] == len(task['limits']):
            task.update(position=task['position']+1, limits_ready=False)
        self.state['stack'].append(task)

    def next_layout(self, *, cooperative=False):
        """Return a whole cover, or None after a bounded cooperative slice.

        Cooperative slices retain rectangle/name and boundary-move loop
        positions. They never turn a partial search into exhaustion. Both
        calling modes keep the same candidate order and native search charges.
        """
        steps = 0
        while self.state['stack']:
            if cooperative and steps >= 16:
                return None
            task = self.state['stack'].pop()
            if task['kind'] == 'finish':
                if self.state['published_count'] == task['before']:
                    self.state['failed'].append(task['key'])
                continue
            steps += 1
            if task['kind'] == 'dispatch_rectangles':
                if task['candidates']:
                    _, index, box, footprint = heappop(task['candidates'])[-4:]
                    self.state['stack'].append(task)
                    self.state['stack'].append(dict(kind='place',
                        remaining=[i for i in task['remaining'] if i != index],
                        occupied=task['occupied'] | footprint,
                        selected=task['selected']+[[index, box]]))
                continue
            if task['kind'] == 'rectangles':
                self._advance_rectangles(task)
                continue
            if task['kind'] == 'moves':
                self._advance_moves(task)
                continue
            self.spend()
            selected, occupied = task['selected'], task['occupied']
            if task['kind'] == 'close':
                if occupied == self.whole:
                    value = self.canonical(selected)
                    signature = json.dumps(value)
                    if signature in self.state['emitted']:
                        continue
                    self.state['emitted'].append(signature)
                    self.stats['pocket_layouts'] += 1
                    self.state['published_count'] += 1
                    self.stats['pocket_last_layout_moves'] = deepcopy(task['changes'])
                    return tuple((i, tuple(box)) for i, box in value)
                signature = json.dumps(self.canonical(selected))
                if signature in task['seen']:
                    continue
                self.state['stack'].append(dict(kind='moves', selected=selected,
                    occupied=occupied, anchor=self.first_cell(self.whole ^ occupied),
                    seen=task['seen']+[signature], changes=task['changes'],
                    position=0, limits_ready=False, moves=[]))
                continue
            self.stats['pocket_states'] += 1
            remaining = task['remaining']
            key = json.dumps([remaining, occupied, self.canonical(selected)])
            if key in self.state['failed']:
                self.stats['pocket_cached_rejections'] += 1
                continue
            self.state['stack'].append(dict(kind='finish', key=key, before=self.state['published_count']))
            if not remaining:
                self.state['stack'].append(dict(kind='close', selected=selected,
                                                occupied=occupied, seen=[], changes=[]))
                continue
            unfilled = self.whole ^ occupied
            if unfilled.bit_count() < sum(self.lengths[i]**2 for i in remaining):
                continue
            ax, ay = self.first_cell(unfilled)
            self.state['stack'].append(dict(kind='rectangles', remaining=remaining,
                selected=selected, occupied=occupied, anchor=[ax, ay], right=ax+1,
                top=ay+1, box_ready=False, candidates=[]))
        raise StopIteration
