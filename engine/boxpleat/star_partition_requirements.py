"""Default-off exact dimension supports for whole-square terminal stars.

Only recursive straight partitions are represented. Numeric support never
certifies native maps, joints or emission. All witnesses remain lazy.
"""
from .child_row_requirements import span_domains

FAMILY = 'whole_square_terminal_star_slicing_v1'


class PackedSupports:
    """Carry-free Boolean sums, with coefficients bounded by N < base.

    Supports use positive exponents through N. Multiplication counts at most N
    summands per coefficient. Low-lane + low-mask is <= base-2, so normalization
    cannot carry; its high bit detects every nonzero coefficient, then becomes 1.
    """
    def __init__(self,n,spend):
        self.n=n;self.spend=spend;self.q=n.bit_length()
        self.ones=sum(1 << (self.q*i) for i in range(n+1))
        self.low=((1 << (self.q-1))-1)*self.ones
        self.high=(1 << (self.q-1))*self.ones
        spend(n+1)

    def encode(self,values):
        result=0
        for value in values:
            self.spend();result |= 1 << (self.q*value)
        return result

    def values(self,bits):
        while bits:
            self.spend();bit=bits & -bits
            yield (bit.bit_length()-1)//self.q
            bits-=bit

    def contains(self,bits,value):
        self.spend();return bool(bits & (1 << (self.q*value)))

    def sumset(self,a,b):
        self.spend(6)
        x=a*b
        return ((((x & self.low)+self.low) | x) & self.high) >> (self.q-1)


class StarPartitionRequirements:
    def __init__(self,signatures,lengths,n,paired,clipped,spend,stats):
        self.n=n;self.paired=paired;self.clipped=clipped
        self.spend=spend;self.stats=stats;self.packed=PackedSupports(n,spend)
        self.keys=tuple(sorted(set(signatures),key=repr))
        self.groups=tuple(tuple(i for i,key in enumerate(signatures) if key==s) for s in self.keys)
        self.lengths=tuple(lengths[group[0]] for group in self.groups)
        self.counts=tuple(map(len,self.groups));self.cache={}
        spend(len(signatures)+len(self.keys))

    def splits(self,counts):
        """Balanced cardinalities first, all directed vectors, O(classes) stack.

        Remaining capacities prune impossible count prefixes. No allocation or
        pair list is materialized, sorted or cached, even for many signatures.
        """
        self.spend(len(counts)+1)
        capacity=[0]*(len(counts)+1)
        for i in range(len(counts)-1,-1,-1):
            self.spend();capacity[i]=capacity[i+1]+counts[i]
        total=capacity[0]
        vector=[0]*len(counts)
        def assign(position,remaining):
            self.spend()
            if position==len(counts):
                if remaining==0:
                    self.spend(2*len(counts));left=tuple(vector)
                    yield left,tuple(c-a for c,a in zip(counts,left))
                return
            lo=max(0,remaining-capacity[position+1]);hi=min(counts[position],remaining)
            for value in range(lo,hi+1):
                self.spend();vector[position]=value
                yield from assign(position+1,remaining-value)
        for smaller in range(total//2,0,-1):
            self.spend();yield from assign(0,smaller)
            if total-smaller!=smaller:
                self.spend();yield from assign(0,total-smaller)

    def axis_valid(self,span,boundaries):
        count=sum(boundaries)
        return span==self.n if count==2 else 1<=span<=self.n-2 if count==0 else 1<=span<self.n

    def valid(self,width,height,flags):
        return self.axis_valid(width,flags[:2]) and self.axis_valid(height,flags[2:])

    @staticmethod
    def child_flags(flags,axis):
        low=list(flags);high=list(flags)
        low[2*axis+1]=False;high[2*axis]=False
        return tuple(low),tuple(high)

    def transpose(self,rows):
        self.spend(self.n+1);result=[0]*(self.n+1)
        for height,row in enumerate(rows):
            self.spend()
            for width in self.packed.values(row):
                self.spend();result[width] |= 1 << (self.packed.q*height)
        self.spend(self.n+1)
        return tuple(result)

    def singleton_rows(self,index,flags,rows):
        """Existing terminal base case; subclasses may supply other atoms."""
        n=self.n;k=self.lengths[index]
        for height in range(1,n+1):
            self.spend()
            if not self.axis_valid(height,flags[2:]):continue
            domains=span_domains(k,height,2-sum(flags[2:]),2-sum(flags[:2]),
                flags[2:],flags[:2],n,self.paired,self.clipped)
            for lo,hi in domains:
                for width in range(lo,hi+1):
                    self.spend()
                    if self.axis_valid(width,flags[:2]):rows[height] |= 1 << (self.packed.q*width)

    def table(self,counts,flags):
        self.spend();key=(counts,flags)
        if key in self.cache:return self.cache[key]
        n=self.n;self.stats['star_numeric_tables']+=1
        self.spend(n+1);rows=[0]*(n+1)
        if sum(counts)==1:
            self.singleton_rows(next(i for i,c in enumerate(counts) if c),flags,rows)
        else:
            self.spend(n+1);horizontal=[0]*(n+1)
            for left,right in self.splits(counts):
                for axis in (0,1):
                    self.spend();lf,rf=self.child_flags(flags,axis)
                    a=self.table(left,lf)[axis];b=self.table(right,rf)[axis]
                    for fixed in range(1,n+1):
                        self.spend()
                        bits=self.packed.sumset(a[fixed],b[fixed])
                        if axis==0:rows[fixed] |= bits
                        else:horizontal[fixed] |= bits
            for height,bits in enumerate(self.transpose(horizontal)):
                self.spend();rows[height] |= bits
            # Realizable true-Q flags matter even when the domains are nonempty.
            for height in range(1,n+1):
                valid=0
                for width in self.packed.values(rows[height]):
                    self.spend()
                    if self.valid(width,height,flags):valid |= 1 << (self.packed.q*width)
                rows[height]=valid
        self.spend(n+1);rows=tuple(rows)
        transposed=self.transpose(rows)
        self.spend(2*(n+1));self.cache[key]=(rows,transposed)
        return self.cache[key]

    def layouts(self):
        yield from self._layouts((0,0,self.n,self.n),self.counts,self.groups,(True,True,True,True))

    def layouts_in(self,rect,counts=None,labels=None):
        """The same lazy slicing witnesses in an actual Q rectangle.

        Boundary flags are derived here, never supplied by a local pocket.
        Optional count/label subsets retain the existing class convention.
        """
        n=self.n
        x0,y0,x1,y1=rect
        self.spend()
        if not (0<=x0<x1<=n and 0<=y0<y1<=n):return
        counts=self.counts if counts is None else counts
        labels=self.groups if labels is None else labels
        if (len(counts)!=len(self.counts) or len(labels)!=len(counts) or
                not sum(counts) or any(c<0 or c>cap or len(group)!=c
                    for c,cap,group in zip(counts,self.counts,labels))):return
        flags=(x0==0,x1==n,y0==0,y1==n)
        yield from self._layouts(rect,counts,labels,flags)

    def _layouts(self,rect,counts,labels,flags):
        n=self.n
        def visit(counts,labels,rect,flags):
            self.spend();x0,y0,x1,y1=rect;width=x1-x0;height=y1-y0
            supported=self.packed.contains(self.table(counts,flags)[0][height],width)
            if counts==self.counts and rect==(0,0,n,n):
                self.stats['star_root_numeric_supported']=int(supported)
            if not supported:return
            if sum(counts)==1:
                index=next(group[0] for group in labels if group)
                yield ((index,rect),),();return
            for left,right in self.splits(counts):
                self.spend(len(counts))
                low_labels=tuple(group[:count] for group,count in zip(labels,left))
                high_labels=tuple(group[count:] for group,count in zip(labels,left))
                for axis in (0,1):
                    self.spend();lf,rf=self.child_flags(flags,axis)
                    fixed=height if axis==0 else width;total=width if axis==0 else height
                    a=self.table(left,lf)[axis][fixed];b=self.table(right,rf)[axis][fixed]
                    for span in self.packed.values(a):
                        if span>=total or not self.packed.contains(b,total-span):continue
                        lo=list(rect);hi=list(rect);cut=rect[axis]+span
                        lo[axis+2]=cut;hi[axis]=cut
                        for lp,lc in visit(left,low_labels,tuple(lo),lf):
                            for rp,rc in visit(right,high_labels,tuple(hi),rf):
                                self.spend(len(lp)+len(rp)+len(lc)+len(rc)+1)
                                yield lp+rp,((axis,cut),)+lc+rc
        yield from visit(counts,labels,rect,flags)
