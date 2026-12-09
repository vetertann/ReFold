"""Local owner-region productions shared by native rectangular allocations.

These rules describe material ownership, not signs or a layer certificate.
Terminal rectangles, offset collars and slicing joins can be composed at any
original joint. All attachment distances refer to the original square border.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations


def owner_record(edge, joint, rect, child=None, *, json_rectangles=False):
    """The common original-branch identity and complete rectangle contract."""
    convert = list if json_rectangles else tuple
    return dict(branch=edge['name'], start=edge['start'], end=edge['end'],
        requested_length=edge['length'], grid_length=edge['grid_length'],
        parent_joint=joint, kind='river' if child is not None else 'flap',
        outer_rect=convert(rect), owned_rectangles=[convert(rect)],
        **({'child_joint': child} if child is not None else {}))


def collar_region(rect, n, length):
    """Return a nonempty child pocket and its complete connected parent collar."""
    from . import internal_edge_allocation as geometry
    inner = geometry._inner(rect, n, length)
    if inner[0] >= inner[2] or inner[1] >= inner[3]:
        return None
    owned = geometry._collar(rect, inner)
    if not geometry._connected_rectangles(owned):
        return None
    return inner, owned


class OwnerRegionGrammar:
    """Finite local terminal/collar/slicing grammar with one shared work meter.

    No whole-tree topology chooses an engine. At each branch the endpoint's
    actual incidence chooses terminal material or a collar; that collar's child
    pocket invokes the same tiler, including mixed terminal/internal children.
    Slicing joins are a restricted rectangular domain, not arbitrary packing.
    """

    def __init__(self, edges, adjacency, other, n, spend, *, check_local_joints=True,
                 square_tips=False, square_tip_names=None, terminal_surplus=False):
        self.check_local_joints = check_local_joints
        self.square_tips = square_tips
        self.terminal_surplus = terminal_surplus
        self.square_tip_names = (frozenset(edge['name'] for edge in edges)
            if square_tip_names is None else frozenset(square_tip_names))
        self.square_score_cache, self.square_choices_cache = {}, {}
        self.by_name = {edge['name']: edge for edge in edges}
        self.adjacency, self.other, self.n, self.spend = adjacency, other, n, spend
        self.terminal_fit_counts=dict(groups_checked=0,span_rejections=0,area_rejections=0)
        self.pocket_fit_counts=dict(groups_checked=0,area_rejections=0)

    @lru_cache(None)
    def subtree_material_area(self, name, joint):
        """Necessary original-owned area in the supported rectangle/collar domain.

        Each branch owns at least k² cells. Its distal original owners occupy
        disjoint material inside its outer rectangle, including through every
        nested collar. Counting original edges once avoids double-counting
        overlapping outer pockets.
        """
        self.spend()
        edge = self.by_name[name]
        endpoint = self.other(edge, joint)
        return edge['grid_length']**2 + sum(
            self.subtree_material_area(child['name'], endpoint)
            for child in self.adjacency[endpoint] if child['name'] != name)

    def pocket_fits(self, names, rect, joint):
        """Reject inadequate material before choosing cuts within this pocket."""
        required = sum(self.subtree_material_area(name, joint) for name in names)
        self.spend()
        self.pocket_fit_counts['groups_checked'] += 1
        if (rect[2]-rect[0])*(rect[3]-rect[1]) < required:
            self.pocket_fit_counts['area_rejections'] += 1
            return False
        return True

    @lru_cache(None)
    def critical_root_cut_positions(self,names,left,right,rect,axis,domain):
        self.spend()
        function=terminal_critical_cut_positions if domain=='critical' else terminal_cut_order
        return function(names,left,right,rect,axis,self.by_name,self.n)

    def critical_root_choice(self,names,rect,index,domain='critical'):
        if self.square_tips:
            choices = self.square_terminal_choices(tuple(names), tuple(rect), domain)
            return choices[index] if index < len(choices) else None
        return self._ordinary_root_choice(names, rect, index, domain)

    def _ordinary_root_choice(self,names,rect,index,domain='critical'):
        names=tuple(sorted(names,key=lambda name:(-self.by_name[name]['grid_length'],name)))
        first,rest=names[0],names[1:]
        for count in range(len(rest)):
            for group in combinations(rest,count):
                low=(first,)+group;high=tuple(name for name in names if name not in low)
                for left,right in ((low,high),(high,low)):
                    for axis in (0,1):
                        cuts=self.critical_root_cut_positions(names,left,right,rect,axis,domain)
                        if index<len(cuts):return left,right,axis,cuts[index]
                        index-=len(cuts)
        return None

    def ordinary_terminal_choices(self, names, rect, domain):
        if domain in ('critical', 'fine_priority'):
            index = 0
            while True:
                choice = self._ordinary_root_choice(names, rect, index, domain)
                if choice is None:return
                yield choice
                index += 1
        else:
            # Exactly the established fine DFS order: group, axis, cut,
            # orientation. The square preference must not reorder fallback.
            first, rest = names[0], names[1:]
            for count in range(len(rest)):
                for group in combinations(rest, count):
                    low = tuple(sorted((first,)+group))
                    high = tuple(name for name in names if name not in low)
                    for axis in (0, 1):
                        for cut in range(rect[axis]+1, rect[axis+2]):
                            yield low, high, axis, cut
                            yield high, low, axis, cut

    def square_terminal_score(self, names, rect):
        key = (names, rect)
        if key not in self.square_score_cache:
            self.square_score_cache[key] = self._square_terminal_score(names, rect)
        return self.square_score_cache[key]

    def _square_terminal_score(self, names, rect):
        """Best legal complete slicing continuation, without leaving paper.

        Only terminal pockets use this lookahead. It measures the requested
        seed rule, not useful shape, and uses the ordinary depth admission.
        """
        from . import internal_edge_allocation as geometry
        from .native_square_tip_seeds import square_tip_center
        self.spend()
        if len(names) == 1:
            k = self.by_name[names[0]]['grid_length']
            if self.terminal_surplus:
                if not self.terminal_charts(rect, k):return -1
            elif geometry._depth(rect, self.n) != k:return -1
            return int(names[0] in self.square_tip_names and
                       square_tip_center(rect, self.n, k) is not None)
        lengths = [self.by_name[name]['grid_length'] for name in names]
        if (min(rect[2]-rect[0], rect[3]-rect[1]) < max(lengths) or
                (rect[2]-rect[0])*(rect[3]-rect[1]) < sum(k*k for k in lengths)):
            return -1
        best = -1
        for left, right, axis, cut in self.ordinary_terminal_choices(names, rect, 'fine'):
            self.spend()
            a, b = list(rect), list(rect)
            a[axis+2] = b[axis] = cut
            aa = self.square_terminal_score(tuple(left), tuple(a))
            if aa < 0:continue
            bb = self.square_terminal_score(tuple(right), tuple(b))
            if bb >= 0:best = max(best, aa+bb)
            if best == len(names):break
        return best

    def square_terminal_choices(self, names, rect, domain):
        key = (names, rect, domain)
        if key not in self.square_choices_cache:
            self.square_choices_cache[key] = self._square_terminal_choices(names, rect, domain)
        return self.square_choices_cache[key]

    def _square_terminal_choices(self, names, rect, domain):
        preferred, remaining = [], []
        for choice in self.ordinary_terminal_choices(names, rect, domain):
            self.spend()
            left, right, axis, cut = choice
            a, b = list(rect), list(rect)
            a[axis+2] = b[axis] = cut
            aa = self.square_terminal_score(tuple(left), tuple(a))
            bb = self.square_terminal_score(tuple(right), tuple(b)) if aa >= 0 else -1
            # A positive full-cover continuation is preferred. Ordinary
            # choices, including rejections, stay reachable in exact order.
            if aa >= 0 and bb >= 0 and aa+bb > 0:
                preferred.append((-(aa+bb), choice))
            else:remaining.append(choice)
        preferred.sort(key=lambda row:row[0])
        return tuple([choice for _, choice in preferred]+remaining)

    def critical_root_choices(self,names,rect,domain='critical'):
        index=0
        while True:
            choice=self.critical_root_choice(names,rect,index,domain)
            if choice is None:return
            yield choice;index+=1

    @lru_cache(None)
    def terminal_charts(self, rect, length):
        """Existing exact return fronts, enabled only for terminal paper.

        A free square edge can clip the length-radius seed outside the sheet.
        The virtual return folds the surplus back; it never becomes an
        original attachment or removes any cells from the owner rectangle.
        """
        from .internal_boundary_fronts import leaf_charts
        def debit(count=1):
            for _ in range(count): self.spend()
        return leaf_charts(rect, self.n, length, True,
            allow_clipped_return_fronts=True, spend=debit)

    @lru_cache(None)
    def branch(self, name, joint, rect):
        from . import internal_edge_allocation as geometry
        self.spend()
        edge = self.by_name[name]
        endpoint = self.other(edge, joint)
        row = owner_record(edge, joint, rect, json_rectangles=True)
        if len(self.adjacency[endpoint]) == 1:
            if self.terminal_surplus:
                charts = self.terminal_charts(rect, edge['grid_length'])
                return (dict(row, **charts[0]),) if charts else None
            return (row,) if geometry._depth(rect, self.n) == edge['grid_length'] else None
        if not self.pocket_fits((name,), rect, joint):
            return None
        region = collar_region(rect, self.n, edge['grid_length'])
        if region is None:
            return None
        inner, owned = region
        names = tuple(sorted(e['name'] for e in self.adjacency[endpoint] if e['name'] != name))
        children = self.tile(names, tuple(inner), endpoint)
        if children is None:
            return None
        # Reject a disconnected joint at the local production, before a parent
        # can accept it. Final actual-owner interfaces remain authoritative.
        if self.check_local_joints and not geometry._joint_connected(children, endpoint, inner, self.n):
            return None
        row.update(kind='river', child_joint=endpoint, inner_rect=list(inner),
                   owned_rectangles=[list(r) for r in owned])
        return (row,) + children

    @lru_cache(None)
    def tile(self, names, rect, joint, domain='fine'):
        """Complete slicing tiling of one pocket by original child branches."""
        self.spend()
        if len(names) == 1:
            return self.branch(names[0], joint, rect)
        if not names:
            return None
        # Reject a complete terminal subgroup before enumerating its cuts.
        # REAL and exact paired/clipped return charts of reach k both need
        # rectangle spans >=k and area>=k².
        # The subgroup's rectangles are disjoint inside this exact pocket.
        # A mixed group uses the sum of disjoint original owners in its entire
        # distal subtrees. Summing nested outer rectangle areas would be wrong.
        depths=[]
        for name in names:
            self.spend()
            edge=self.by_name[name]
            if len(self.adjacency[self.other(edge,joint)])!=1:
                if not self.pocket_fits(names, rect, joint):
                    return None
                break
            depths.append(edge['grid_length'])
        else:
            self.terminal_fit_counts['groups_checked']+=1
            width,height=rect[2]-rect[0],rect[3]-rect[1]
            self.spend()
            if min(width,height)<max(depths):
                self.terminal_fit_counts['span_rejections']+=1
                return None
            self.spend()
            if width*height<sum(k*k for k in depths):
                self.terminal_fit_counts['area_rejections']+=1
                return None
        all_terminal = len(depths) == len(names)
        if domain in ('critical','fine_priority') or self.square_tips and all_terminal:
            for left,right,axis,cut in self.critical_root_choices(names,rect,domain):
                self.spend()
                a,b=list(rect),list(rect);a[axis+2]=b[axis]=cut
                aa=self.tile(left,tuple(a),joint,domain)
                if aa is None:continue
                bb=self.tile(right,tuple(b),joint,domain)
                if bb is not None:return aa+bb
            return None
        first, rest = names[0], names[1:]
        for count in range(len(rest)):
            for group in combinations(rest, count):
                low = tuple(sorted((first,) + group))
                high = tuple(name for name in names if name not in low)
                for axis in (0, 1):
                    for cut in range(rect[axis] + 1, rect[axis+2]):
                        self.spend()
                        a, b = list(rect), list(rect)
                        a[axis+2] = b[axis] = cut
                        for left, right in ((low, high), (high, low)):
                            aa = self.tile(left, tuple(a), joint)
                            if aa is None:
                                continue
                            bb = self.tile(right, tuple(b), joint)
                            if bb is not None:
                                return aa + bb
        return None


def contour_square_bounds(edges, adjacency):
    """Exact necessary sheet bounds for the supported rectangle/collar grammar.

    A terminal rectangle of reach k has both spans at least k. An axis with
    real sides needs span >= (#real sides)*k, including when an exact return
    front is selected; an axis without real sides spans the original square.
    A collar owns at least a k by k corner, or a length-k
    strip spanning the square. A root spine owns a k by N strip with k <= N.
    Hence every original owner needs area >= k*k. Two disjoint terminal
    rectangles must be separated on an axis, so their depths sum to at most N.
    These are grammar bounds, not impossibility claims for other constructions.
    """
    from math import isqrt
    from .tree_square_bound import tree_metric_square_bound
    area=sum(edge['grid_length']**2 for edge in edges)
    side=isqrt(area)
    if side*side<area:side+=1
    terminals=sorted((edge for edge in edges
        if any(len(adjacency[v])==1 for v in (edge['start'],edge['end']))),
        key=lambda edge:(-edge['grid_length'],edge['name']))
    result=[dict(rule='disjoint_original_owner_area',minimum_grid_size=side,
        required_area_grid_squared=area,
        owners=[dict(branch=e['name'],minimum_area_grid_squared=e['grid_length']**2) for e in edges])]
    if terminals:
        largest=terminals[0]
        result.append(dict(rule='terminal_rectangle_axis_depth',minimum_grid_size=largest['grid_length'],
            branches=[largest['name']],grid_depths=[largest['grid_length']]))
    if len(terminals)>=2:
        pair=terminals[:2]
        result.append(dict(rule='two_disjoint_terminal_rectangle_spans',
            minimum_grid_size=sum(e['grid_length'] for e in pair),
            branches=[e['name'] for e in pair],grid_depths=[e['grid_length'] for e in pair]))
    result.append(tree_metric_square_bound(edges, adjacency))
    return result


def terminal_cut_order(names,left,right,rect,axis,by_name,n):
    """A duplicate-free permutation of all original fine integer cut positions."""
    from math import gcd
    from functools import reduce
    lo,hi=rect[axis],rect[axis+2]
    other_span=rect[3-axis]-rect[1-axis]
    depths=[by_name[name]['grid_length'] for name in names]
    a=[by_name[name]['grid_length'] for name in left]
    b=[by_name[name]['grid_length'] for name in right]
    lower=lo+max(max(a),(sum(k*k for k in a)+other_span-1)//other_span)
    upper=hi-max(max(b),(sum(k*k for k in b)+other_span-1)//other_span)
    critical={lo+factor*k for k in depths for factor in (1,2)}
    critical|={hi-factor*k for k in depths for factor in (1,2)}
    critical|={lower,upper}
    alignment=reduce(gcd,depths,n)
    critical|=set(range((lo//alignment+1)*alignment,hi,alignment))
    def order(cut):
        can_fit=(other_span>=max(max(a),max(b)) and lower<=cut<=upper)
        return (not can_fit,cut not in critical,min(abs(cut-lower),abs(upper-cut)),
                abs(2*cut-lo-hi),cut)
    return tuple(sorted(range(lo+1,hi),key=order))


def terminal_critical_cut_positions(names,left,right,rect,axis,by_name,n):
    """Preferred analytic subdomain; the root's pending fine production remains."""
    from math import gcd
    from functools import reduce
    lo,hi=rect[axis],rect[axis+2]
    span=rect[3-axis]-rect[1-axis]
    depths=[by_name[name]['grid_length'] for name in names]
    a=[by_name[name]['grid_length'] for name in left]
    b=[by_name[name]['grid_length'] for name in right]
    lower=lo+max(max(a),(sum(k*k for k in a)+span-1)//span)
    upper=hi-max(max(b),(sum(k*k for k in b)+span-1)//span)
    if span<max(max(a),max(b)) or lower>upper:return ()
    critical={lo+factor*k for k in depths for factor in (1,2)}
    critical|={hi-factor*k for k in depths for factor in (1,2)}
    critical|={lower,upper}
    alignment=reduce(gcd,depths,n)
    critical|=set(range((lo//alignment+1)*alignment,hi,alignment))
    return tuple(sorted((c for c in critical if lower<=c<=upper),
        key=lambda c:(min(c-lower,upper-c),abs(2*c-lo-hi),c)))
