"""Optional whole mixed-root/one-event-per-side chain dimension relation.

Only existing terminal slicing supports and collar laws are composed. Numeric
support does not certify native maps; all geometry witnesses remain lazy.
"""

FAMILY='mixed_root_bilateral_chain_requirements_v1'
DEMAND='MIXED_ROOT_BILATERAL_CHAIN'
HEADER=(True,True,True,False)
LEFT=(True,False,False,False)
RIGHT=(False,True,False,False)
BOTTOM_LEFT=(True,False,False,True)
BOTTOM_RIGHT=(False,True,False,True)
CENTRAL=(False,False,False,True)


def profile_rectangles(profile,n):
    """Exact cap plus at most one wall-ending event on each side."""
    a,left,right,end_left,end_right=profile
    events=sorted({a,n}|{end for end in (end_left,end_right) if a<end<n})
    return tuple((left if low<end_left else 0,low,
                  right if low<end_right else n,high)
                 for low,high in zip(events,events[1:]))


class BilateralChainRequirements:
    def __init__(self,oriented,root,n,terminal_family,spend,stats):
        self.n=n;self.spend=spend;self.stats=stats;self.eligible=False
        self.nodes=[];self.terminals=[];self.continuations=[];self.k=[]
        joint=root
        while True:
            spend();rows=oriented[joint]
            internal=tuple(i for i,(_,child) in enumerate(rows) if child is not None)
            if len(internal)>1:return
            self.nodes.append(joint)
            self.terminals.append(tuple(i for i,(_,child) in enumerate(rows) if child is None))
            if not internal:break
            index=internal[0];self.continuations.append(index)
            self.k.append(rows[index][0]['grid_length']);joint=rows[index][1]
        self.depth=len(self.k)
        if (self.depth<2 or not self.terminals[0] or len(self.terminals[-1])<3 or
                any(len(indices)<2 for indices in self.terminals[1:-1])):return
        self.total_k=sum(self.k);self.side_k=sum(self.k[1:])
        if self.total_k>=n-1 or 2*self.side_k>=n-2:return
        self.families=tuple(terminal_family(joint,indices)
                            for joint,indices in zip(self.nodes,self.terminals))
        self.packed=self.families[0].packed
        self.transpose=self.families[0].transpose
        self.node_indices={joint:j for j,joint in enumerate(self.nodes)}
        self.offsets=[0]
        for length in self.k[1:]:self.offsets.append(self.offsets[-1]+length)
        self.eligible=True

    def heights(self,j,counts,flags,width):
        self.spend()
        if not 0<width<=self.n:return 0
        return self.families[j].table(counts,flags)[1][width]

    def trim(self,bits,limit):
        self.spend();return bits & ((1 << (self.packed.q*(limit+1)))-1)

    def minimum(self,bits):
        self.spend();return ((bits & -bits).bit_length()-1)//self.packed.q

    def side_choices(self,j,left,right,limit):
        family=self.families[j];offset=self.offsets[j-1]
        for a,b in family.splits(family.counts):
            self.spend()
            gl=self.trim(self.heights(j,a,LEFT,left+offset),limit)
            gr=self.trim(self.heights(j,b,RIGHT,right+offset),limit)
            if gl and gr:yield a,b,gl,gr

    def shift(self,matrix,gl,gr,limit):
        """Boolean Cartesian shift using the existing 1D packed sums twice."""
        self.spend(self.n+1)
        horizontal=tuple(self.trim(self.packed.sumset(row,gl),limit) if row else 0
                         for row in matrix)
        vertical=self.transpose(horizontal)
        self.spend(self.n+1)
        vertical=tuple(self.trim(self.packed.sumset(row,gr),limit) if row else 0
                       for row in vertical)
        return self.transpose(vertical)

    def plans(self):
        if not self.eligible:return
        n=self.n;d=self.depth;base=self.families[d]
        root_heights=self.heights(0,self.families[0].counts,HEADER,n)
        allowed=self.packed.encode(n-self.total_k-h for h in self.packed.values(root_heights)
                                   if 0<n-self.total_k-h<n)
        if not allowed:return
        for dl,remaining in base.splits(base.counts):
            if sum(remaining)<2:continue
            for dc,dr in base.splits(remaining):
                for left in range(1,n-2*self.side_k-1):
                    for right in range(1,n-2*self.side_k-left):
                        self.spend();self.stats['bilateral_chain_offset_pairs']+=1
                        width=n-left-right-2*self.side_k
                        common=allowed & self.heights(d,dc,CENTRAL,width)
                        if not common:continue
                        limit=(common.bit_length()-1)//self.packed.q
                        fl=self.trim(self.heights(d,dl,BOTTOM_LEFT,left+self.side_k),limit)
                        fr=self.trim(self.heights(d,dr,BOTTOM_RIGHT,right+self.side_k),limit)
                        if not fl or not fr:continue
                        min_left=self.minimum(fl);min_right=self.minimum(fr)
                        possible=True
                        for j in range(1,d):
                            low_left=low_right=None
                            for a,b,gl,gr in self.side_choices(j,left,right,limit):
                                ml=self.minimum(gl);mr=self.minimum(gr)
                                low_left=ml if low_left is None else min(low_left,ml)
                                low_right=mr if low_right is None else min(low_right,mr)
                            if low_left is None:
                                possible=False;break
                            min_left+=low_left;min_right+=low_right
                        if not possible or max(min_left,min_right)>limit:
                            self.stats['bilateral_chain_minimum_rejections']+=1;continue
                        self.spend(n+1);initial=[0]*(n+1)
                        for height in self.packed.values(fr):initial[height]=fl
                        layers=[tuple(initial)]
                        for j in range(1,d):
                            self.spend(n+1);result=[0]*(n+1)
                            for a,b,gl,gr in self.side_choices(j,left,right,limit):
                                shifted=self.shift(layers[-1],gl,gr,limit)
                                for height,row in enumerate(shifted):
                                    self.spend();result[height] |= row
                            layers.append(tuple(result))
                            self.stats['bilateral_chain_matrix_layers']+=1
                            if not any(result):break
                        if len(layers)!=d:continue
                        def recover(j,remaining_left,remaining_right):
                            self.spend()
                            if j==0:
                                if self.packed.contains(layers[0][remaining_right],remaining_left):
                                    yield (),remaining_left,remaining_right
                                return
                            for a,b,gl,gr in self.side_choices(j,left,right,limit):
                                for hr in self.packed.values(gr):
                                    if hr>=remaining_right:continue
                                    row=layers[j-1][remaining_right-hr]
                                    if not row:continue
                                    for hl in self.packed.values(gl):
                                        if hl>=remaining_left or not self.packed.contains(row,remaining_left-hl):continue
                                        for previous,bl,br in recover(j-1,remaining_left-hl,remaining_right-hr):
                                            yield previous+((a,b,hl,hr),),bl,br
                        for height in self.packed.values(common):
                            if not self.packed.contains(layers[-1][height],height):continue
                            header=n-self.total_k-height
                            for sides,bl,br in recover(d-1,height,height):
                                self.stats['bilateral_chain_numeric_plans']+=1
                                yield self.make_plan(left,right,header,sides,bl,br,(dl,dc,dr))

    def groups(self,j,allocations):
        """Same canonical class labels as existing terminal slicing."""
        labels=self.families[j].groups;result=[]
        for role,counts,rect in allocations:
            self.spend(len(counts))
            selected=tuple(group[:count] for group,count in zip(labels,counts))
            labels=tuple(group[count:] for group,count in zip(labels,counts))
            indices=tuple(self.terminals[j][i] for group in selected for i in group)
            result.append(dict(role=role,counts=counts,labels=selected,indices=indices,rect=rect))
        return tuple(result)

    def make_plan(self,left,right,header,sides,bl,br,base_counts):
        n=self.n;d=self.depth;a=header+self.k[0]
        pocket=(a,0,n,a,a)
        joints={self.nodes[0]:dict(joint_index=0,operation='ROOT_HEADER',
            pocket=(0,0,n,0,0),outer=(header,0,n,header,header),child_pocket=pocket,
            continuation_index=self.continuations[0],groups=self.groups(0,
                (('HEADER',self.families[0].counts,(0,0,n,header)),)))}
        zl=zr=a
        for j,(ac,bc,gl,gr) in enumerate(sides,1):
            self.spend();offset=self.offsets[j-1];l=left+offset;r=n-right-offset
            el=zl+gl;er=zr+gr;k=self.k[j]
            child=(a+k,l+k,r-k,el+k,er+k)
            joints[self.nodes[j]]=dict(joint_index=j,operation='BILATERAL_SIDES',
                pocket=pocket,outer=(a,l,r,el,er),child_pocket=child,
                continuation_index=self.continuations[j],groups=self.groups(j,
                    (('LEFT',ac,(0,zl,l,el)),('RIGHT',bc,(r,zr,n,er)))))
            pocket=child;a+=k;zl=el+k;zr=er+k
        dl,dc,dr=base_counts;l=left+self.side_k;r=n-right-self.side_k
        joints[self.nodes[d]]=dict(joint_index=d,operation='TERMINAL_CLOSURE',
            pocket=pocket,outer=None,child_pocket=None,continuation_index=None,
            groups=self.groups(d,(('BOTTOM_LEFT',dl,(0,n-bl,l,n)),
                                  ('CENTRAL',dc,(l,a,r,n)),
                                  ('BOTTOM_RIGHT',dr,(r,n-br,n,n)))))
        self.spend(d+1)
        return dict(family=FAMILY,chain_depth=d,initial_left_offset=left,
                    initial_right_offset=right,root_header_height=header,joints=joints)

    def layouts(self,joint,data):
        """Complete terminal-group slicing alternatives for one numeric plan."""
        j=data['joint_index'];family=self.families[j];groups=data['groups']
        def visit(position,envelopes,tags):
            self.spend()
            if position==len(groups):yield envelopes,tags;return
            group=groups[position]
            for layout,cuts in family.layouts_in(group['rect'],group['counts'],group['labels']):
                self.spend(len(layout)+len(cuts))
                actual=tuple((self.terminals[j][i],rect) for i,rect in layout)
                tag=dict(role=group['role'],counts=group['counts'],indices=group['indices'],
                         rect=group['rect'],partition_cuts=cuts)
                yield from visit(position+1,envelopes+actual,tags+(tag,))
        yield from visit(0,(),())
