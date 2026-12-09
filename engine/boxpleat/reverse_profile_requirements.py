"""Optional sufficient chain relations; no maps or admitted-state cache.

Only anchored full-width rectangles and one-sided L profiles are supported.
Numeric row supports use actual square-boundary bits and existing chart laws.
All span, height, order and chart alternatives remain lazy native witnesses.
"""
from .child_row_requirements import span_domains, sum_witnesses
from collections import Counter

FAMILY='child_first_one_bend_profile_v1'
ZERO_BEND_FAMILY='child_first_zero_bend_profile_v1'
DEMAND='CHILD_FIRST_ONE_BEND_PROFILE'
ORIGINAL_ORDERS='original_and_reverse_v1'
TERMINAL_ENDPOINT_ROLES='terminal_endpoint_roles_v1'


def profile_rectangles(profile,n):
    if profile[0]=='R':return ((0,0,n,profile[1]),)
    _,w,t,h=profile
    return ((0,0,n,t),(0,t,w,h))


def inverse_profile(profile,k,n):
    """Exact candidate inverse; a real outer frontier cannot become Q."""
    if profile[0]=='R':
        t=profile[1]
        return ('R',t+k) if 0<t<t+k<n else None
    _,w,t,h=profile
    if not (0<w<n and 0<t<h<=n and w+k<n):return None
    end=h+k if h<n else n
    if (h<n and end>=n) or not t+k<end:return None
    return ('L',w+k,t+k,end)


def orders(indices):
    first=tuple(indices);second=first[::-1]
    return (first,) if second==first else (first,second)


def row_boundary_flags(rect,axis,n):
    normal=1-axis
    return ((rect[normal]==0,rect[normal+2]==n),
            (rect[axis]==0,rect[axis+2]==n))


class RowRequirements:
    """Root-free existing row arithmetic; no chain, owner maps or plan state."""
    def __init__(self,n,paired,clipped,spend):
        self.n=n;self.paired=paired;self.clipped=clipped;self.spend=spend
        self.cache={};self.gap_cache={}

    def merge(self,intervals):
        result=[]
        for lo,hi in sorted(intervals):
            self.spend();lo=max(0,lo);hi=min(self.n,hi)
            if lo>hi:continue
            if result and lo<=result[-1][1]+1:result[-1]=(result[-1][0],max(hi,result[-1][1]))
            else:result.append((lo,hi))
        return tuple(result)

    def sums(self,domains):
        result=((0,0),)
        for domain in domains:
            result=self.merge((a+c,b+d) for a,b in result for c,d in domain)
            if not result:break
        return result

    @staticmethod
    def contains(domain,value):return any(lo<=value<=hi for lo,hi in domain)

    def values(self,domain):
        for lo,hi in domain:
            for value in range(lo,hi+1):self.spend();yield value

    def endpoint_support(self,lengths,fixed,fixed_b,variable_b):
        """Exact numeric quotient only: actual native IDs are never stored here."""
        if not lengths:return ((0,0),)
        def domain(k,bits):
            self.spend()
            return span_domains(k,fixed,2-sum(fixed_b),2-sum(bits),
                fixed_b,bits,self.n,self.paired,self.clipped)
        if len(lengths)==1:return domain(lengths[0],variable_b)
        counts=Counter(lengths);classes=tuple(sorted(counts));choices=[]
        lows=classes if variable_b[0] else (None,)
        highs=classes if variable_b[1] else (None,)
        for low in lows:
            for high in highs:
                self.spend();remaining=counts.copy()
                for k in (low,high):
                    if k is not None:remaining[k]-=1
                if any(count<0 for count in remaining.values()):continue
                domains=[]
                if low is not None:domains.append(domain(low,(True,False)))
                for k in classes:
                    domains.extend([domain(k,(False,False))]*remaining[k])
                if high is not None:domains.append(domain(high,(False,True)))
                choices.extend(self.sums(domains))
        return self.merge(choices)

    def support(self,lengths,fixed,fixed_b,variable_b,ordering_policy=ORIGINAL_ORDERS):
        """Exact total spans for the explicit original or endpoint policy."""
        self.spend()
        key=(ordering_policy,lengths,fixed,fixed_b,variable_b)
        if key not in self.cache:
            if ordering_policy==TERMINAL_ENDPOINT_ROLES:
                self.cache[key]=self.endpoint_support(lengths,fixed,fixed_b,variable_b)
                return self.cache[key]
            if ordering_policy!=ORIGINAL_ORDERS:raise ValueError('unknown terminal ordering policy')
            choices=[]
            for order in orders(tuple(range(len(lengths)))):
                domains=[]
                for position,index in enumerate(order):
                    self.spend()
                    bits=(variable_b[0] and position==0,
                          variable_b[1] and position==len(order)-1)
                    domains.append(span_domains(lengths[index],fixed,2-sum(fixed_b),2-sum(bits),
                        fixed_b,bits,self.n,self.paired,self.clipped))
                choices.extend(self.sums(domains))
            self.cache[key]=self.merge(choices)
        return self.cache[key]

    def gaps(self,lengths,width,fixed_b,variable_b,ordering_policy=ORIGINAL_ORDERS):
        self.spend()
        if not lengths:return ((0,0),)
        key=(ordering_policy,lengths,width,fixed_b,variable_b)
        if key not in self.gap_cache:
            self.gap_cache[key]=self.merge((g,g) for g in range(1,self.n+1)
                if self.contains(self.support(lengths,g,fixed_b,variable_b,ordering_policy),width))
        return self.gap_cache[key]

    def row_orders(self,indices,rect,axis,rows,ordering_policy=ORIGINAL_ORDERS):
        """Actual endpoints, then only original/reversed remaining interiors.

        Old complete orders come first. A numeric failure only removes this
        exact row order; native rejections cannot alter the numeric cache.
        """
        if ordering_policy==ORIGINAL_ORDERS:
            yield from orders(indices);return
        if ordering_policy!=TERMINAL_ENDPOINT_ROLES:raise ValueError('unknown terminal ordering policy')
        if any(rows[i][1] is not None for i in indices):return
        fixed_b,variable_b=row_boundary_flags(rect,axis,self.n)
        fixed=rect[3-axis]-rect[1-axis];width=rect[axis+2]-rect[axis]
        def domains(order):
            result=[]
            for position,index in enumerate(order):
                self.spend()
                bits=(variable_b[0] and position==0,variable_b[1] and position==len(order)-1)
                result.append(span_domains(rows[index][0]['grid_length'],fixed,
                    2-sum(fixed_b),2-sum(bits),fixed_b,bits,self.n,self.paired,self.clipped))
            return result
        def supported(ds):return self.contains(self.sums(ds),width)
        seen=set()
        for order in orders(indices):
            seen.add(order)
            if supported(domains(order)):yield order
        if len(indices)<2 or not any(variable_b):return
        candidates=[]
        lows=indices if variable_b[0] else (None,)
        highs=indices if variable_b[1] else (None,)
        for low in lows:
            for high in highs:
                self.spend()
                if low is not None and low==high:continue
                interior=tuple(i for i in indices if i not in (low,high))
                for direction,middle in enumerate(orders(interior)):
                    order=((low,) if low is not None else ())+middle+((high,) if high is not None else ())
                    if order in seen:continue
                    seen.add(order);ds=domains(order)
                    if not supported(ds):continue
                    lengths=tuple(rows[i][0]['grid_length'] if i is not None else -1 for i in (low,high))
                    pair=tuple(i if i is not None else -1 for i in (low,high))
                    candidates.append((sum(min(a for a,b in domain) for domain in ds),lengths,pair,direction,order))
        for *_,order in sorted(candidates):
            self.spend();yield order

class ReverseProfileRequirements(RowRequirements):
    def __init__(self,oriented,root,n,paired,clipped,spend,stats,*,allow_zero_bend=False,
                 allow_terminal_endpoint_roles=False):
        super().__init__(n,paired,clipped,spend)
        self.oriented=oriented;self.root=root;self.stats=stats
        self.allow_zero_bend=allow_zero_bend
        self.zero_bend_ordering_policy=(TERMINAL_ENDPOINT_ROLES if allow_terminal_endpoint_roles
                                        else ORIGINAL_ORDERS)
        self.nodes=[];self.continuations=[]
        self.terminals=[];self.lengths=[];self.eligible=False
        self.depth=0;self.k=()
        joint=root
        while True:
            rows=oriented[joint];internal=[i for i,(_,child) in enumerate(rows) if child is not None]
            if len(internal)>1:return
            leaves=tuple(i for i,(_,child) in enumerate(rows) if child is None)
            self.nodes.append(joint);self.terminals.append(leaves)
            self.lengths.append(tuple(rows[i][0]['grid_length'] for i in leaves))
            if not internal:break
            index=internal[0];self.continuations.append(index);joint=rows[index][1]
        self.depth=len(self.continuations)
        self.k=tuple(oriented[self.nodes[j]][index][0]['grid_length']
                     for j,index in enumerate(self.continuations))
        self.eligible=self.depth>=2 and bool(self.terminals[0]) and bool(self.terminals[-1])

    def plans(self):
        if self.allow_zero_bend:yield from self.zero_bend_plans()
        yield from self.one_bend_plans()

    def one_bend_plans(self):
        if not self.eligible:return
        n=self.n;d=self.depth
        base=self.gaps(self.lengths[d],n,(True,False),(True,True))
        # Fewer full-width prefix rows first; retain every other bend lazily.
        for bend in range(d-1,0,-1):
            if not self.terminals[bend]:continue
            self.spend();self.stats['reverse_profile_bends_considered']+=1
            close=min(j for j in range(1,bend+1) if self.terminals[j])
            prefix=list(range(d-1,bend,-1))
            prefix_domains=[self.gaps(self.lengths[j],n,(False,False),(True,True)) for j in prefix]
            cap_sum=self.sums([base]+prefix_domains)
            prefix_k=sum(self.k[bend:]);upper_k=sum(self.k[:bend])
            real_k=sum(self.k[close:bend])
            for w in range(1,n-upper_k):
                side=self.support(self.lengths[bend],w,(True,False),(False,close==bend))
                if not side:continue
                tips=list(range(bend-1,0,-1))
                tip_domains=[self.gaps(self.lengths[j],w+sum(self.k[j:bend]),
                    (False,j==close),(True,False)) for j in tips]
                for raw_cap in self.values(cap_sum):
                    u=raw_cap+prefix_k
                    if not (0<u+upper_k<n):continue
                    self.stats['reverse_profile_carried_pairs']+=1
                    if not self.contains(self.support(self.lengths[0],n-u-upper_k,
                            (False,True),(False,True)),n-w-upper_k):continue
                    self.stats['reverse_profile_root_pairs_supported']+=1
                    for extents in sum_witnesses([side]+tip_domains,n-u-real_k,self.spend):
                        for lower in sum_witnesses([base]+prefix_domains,raw_cap,self.spend):
                            plan=self.make_plan(bend,w,dict(zip(tips,extents[1:])),extents[0],
                                                lower[0],dict(zip(prefix,lower[1:])))
                            if plan is not None:
                                self.stats['reverse_profile_numeric_plans']+=1
                                yield plan

    def zero_bend_plans(self):
        """One whole-chain height sum, with both tangent ends on actual Q.

        Keep the original interval cache and lazy row/span/chart witnesses.
        Every joint needs a terminal row; no unsupported descendant fallback
        is part of a demanded plan.
        """
        if self.depth<1 or not all(self.terminals):return
        n=self.n;d=self.depth
        chain=tuple(range(d,0,-1))
        policy=self.zero_bend_ordering_policy
        domains=[self.gaps(self.lengths[j],n,
                    (True,False) if j==d else (False,False),(True,True),policy)
                 for j in chain]
        root=self.gaps(self.lengths[0],n,(False,True),(True,True),policy)
        for extents in sum_witnesses(domains+[root],n-sum(self.k),self.spend):
            heights=dict(zip(chain,extents[:-1]));heights[0]=extents[-1]
            plan=self.make_zero_bend_plan(heights)
            if plan is not None:
                self.stats['zero_bend_profile_numeric_plans']+=1
                self.stats['reverse_profile_numeric_plans']+=1
                yield plan

    def make_zero_bend_plan(self,heights):
        """Use R profiles and native rectangular inverses up to the root slab."""
        n=self.n;d=self.depth;joints={}
        profile=('R',heights[d])
        if not 0<profile[1]<n:return None
        joints[self.nodes[d]]=dict(pocket=profile,outer=None,child_profile=None,
            terminal_indices=self.terminals[d],continuation_index=None,
            row_rect=(0,0,n,profile[1]),row_axis=0,chain_inversions=0,operation='BASE_ROW')
        for j in range(d-1,-1,-1):
            child_profile=profile;outer=inverse_profile(profile,self.k[j],n)
            if outer is None:return None
            end=outer[1]+heights[j]
            if not (outer[1]<end<=n and (end==n if j==0 else end<n)):return None
            profile=('R',end)
            joints[self.nodes[j]]=dict(pocket=profile,outer=outer,child_profile=child_profile,
                terminal_indices=self.terminals[j],continuation_index=self.continuations[j],
                row_rect=(0,outer[1],n,end),row_axis=0,chain_inversions=d-j,operation='SLAB_ROW')
        for j,joint in enumerate(self.nodes):
            joints[joint]['numeric_normal_b']=((True,False) if j==d else
                                               (False,True) if j==0 else (False,False))
            joints[joint]['numeric_tangent_b']=(True,True)
        return dict(family=ZERO_BEND_FAMILY,bend_index=None,chain_depth=d,joints=joints,
                    ordering_policy=self.zero_bend_ordering_policy)

    def make_plan(self,bend,w,tips,side,base_height,prefix):
        """Substitute all dependent dimensions; no arbitrary parent placement."""
        n=self.n;d=self.depth;joints={}
        profile=('R',base_height)
        joints[self.nodes[d]]=dict(pocket=profile,outer=None,child_profile=None,
            terminal_indices=self.terminals[d],continuation_index=None,
            row_rect=(0,0,n,base_height),row_axis=0,chain_inversions=0,operation='BASE_ROW')
        for j in range(d-1,-1,-1):
            child_profile=profile;outer=inverse_profile(profile,self.k[j],n)
            if outer is None:return None
            if j>bend:
                if outer[0]!='R':return None
                end=outer[1]+prefix[j]
                if not 0<end<n:return None
                profile=('R',end);rect=(0,outer[1],n,end);axis=0;operation='SLAB_ROW'
            elif j==bend:
                if outer[0]!='R':return None
                end=outer[1]+side
                if not 0<outer[1]<end<=n:return None
                profile=('L',w,outer[1],end);rect=(0,outer[1],w,end);axis=1;operation='SIDE_COLUMN'
            elif j:
                if outer[0]!='L':return None
                _,width,t,h=outer;end=h+tips[j]
                if not t<end<=n:return None
                profile=('L',width,t,end);rect=(0,h,width,end);axis=0;operation='DISTAL_ROW'
            else:
                if outer[0]!='L' or outer[3]!=n:return None
                profile=('R',n);rect=(outer[1],outer[2],n,n);axis=0;operation='ROOT_COMPLEMENT'
            if not self.terminals[j]:rect=None
            joints[self.nodes[j]]=dict(pocket=profile,outer=outer,child_profile=child_profile,
                terminal_indices=self.terminals[j],continuation_index=self.continuations[j],
                row_rect=rect,row_axis=axis,chain_inversions=d-j,operation=operation)
        return dict(family=FAMILY,bend_index=bend,chain_depth=d,joints=joints)
