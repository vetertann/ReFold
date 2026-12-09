"""Optional complete-child rectangle supports in the existing slicing engine.

Every atom retains its original edge identity. Tables are numeric supports,
never admitted maps; absolute witnesses and all chart choices remain native.
"""
from .star_partition_requirements import StarPartitionRequirements

FAMILY='recursive_rectangular_child_requirements_v1'
DEMAND='RECURSIVE_RECTANGULAR_CHILD_REGIONS'


class RecursiveRegionRequirements:
    def __init__(self,oriented,root,n,paired,clipped,spend,stats):
        self.oriented=oriented;self.root=root;self.n=n
        self.paired=paired;self.clipped=clipped;self.spend=spend;self.stats=stats
        self.families={}

    def joint(self,joint):
        self.spend()
        if joint not in self.families:
            self.families[joint]=_JointRectangleRequirements(self,joint)
        return self.families[joint]


class _JointRectangleRequirements(StarPartitionRequirements):
    def __init__(self,requirements,joint):
        self.requirements=requirements;self.joint_id=joint
        self.original_rows=requirements.oriented[joint]
        # Unique IDs prevent both terminal and internal dimension/map quotienting.
        keys=tuple(('ORIGINAL_EDGE',edge['name']) for edge,_ in self.original_rows)
        lengths=tuple(edge['grid_length'] for edge,_ in self.original_rows)
        super().__init__(keys,lengths,requirements.n,requirements.paired,requirements.clipped,
                         requirements.spend,requirements.stats)

    def singleton_rows(self,index,flags,rows):
        original_index=self.groups[index][0]
        edge,child=self.original_rows[original_index]
        if child is None:
            super().singleton_rows(index,flags,rows)
            return
        rx=2-sum(flags[:2]);ry=2-sum(flags[2:]);k=edge['grid_length']
        # Positive insets alone admit two disconnected opposite strips.
        # Require the unchanged native nonempty connected-collar domain first.
        if not ((rx>0 and ry>0) or rx+ry==1):
            self.stats['recursive_region_collar_rejections']+=1
            return
        family=self.requirements.joint(child)
        source=family.table(family.counts,flags)[0]
        for height in range(1,self.n+1):
            self.spend();inner_height=height-ry*k
            if inner_height<=0 or not self.axis_valid(height,flags[2:]):continue
            for inner_width in family.packed.values(source[inner_height]):
                self.spend();width=inner_width+rx*k
                if self.valid(width,height,flags):
                    rows[height] |= 1 << (self.packed.q*width)
