"""Default-off unrooted-path row requirements, compiled at the original root.

Only existing full-width terminal rows and rectangular collars are proposed.
Numeric support is not native map admission. No tree is rerooted or truncated.
"""
from .child_row_requirements import sum_witnesses
from .reverse_profile_requirements import RowRequirements,ORIGINAL_ORDERS,TERMINAL_ENDPOINT_ROLES

FAMILY='original_root_path_slab_requirements_v1'
DEMAND='ORIGINAL_ROOT_PATH_SLAB'


class PathSlabRequirements(RowRequirements):
    def __init__(self,oriented,root,n,paired,clipped,spend,stats,*,
                 allow_terminal_endpoint_roles=False):
        super().__init__(n,paired,clipped,spend)
        self.oriented=oriented;self.root=root;self.stats=stats;self.eligible=False
        self.ordering_policy=(TERMINAL_ENDPOINT_ROLES if allow_terminal_endpoint_roles
                              else ORIGINAL_ORDERS)
        self.nodes=();self.k=();self.terminals={};self.lengths={};self.indices={}
        graph={joint:[] for joint in oriented}
        # Inspect the ENTIRE internal graph before choosing a path endpoint.
        # An endpoint root cannot hide a genuine fork farther downstream.
        for joint,rows in oriented.items():
            for edge,child in rows:
                spend()
                if child is None:continue
                if child not in graph:return
                graph[joint].append((child,edge['grid_length']))
                graph[child].append((joint,edge['grid_length']))
        if any(len(neighbors)>2 for neighbors in graph.values()):return
        endpoints=sorted(joint for joint,neighbors in graph.items() if len(neighbors)==1)
        if len(endpoints)!=2 or root not in graph:return
        nodes=[];lengths=[];previous=None;joint=endpoints[0];seen=set()
        while True:
            spend()
            if joint in seen:return
            seen.add(joint);nodes.append(joint)
            following=[(child,k) for child,k in graph[joint] if child!=previous]
            if not following:break
            if len(following)!=1:return
            child,k=following[0];lengths.append(k);previous,joint=joint,child
        if seen!=set(graph) or joint!=endpoints[1]:return
        self.nodes=tuple(nodes);self.k=tuple(lengths)
        self.indices={joint:i for i,joint in enumerate(self.nodes)}
        self.root_index=self.indices[root]
        for i,joint in enumerate(self.nodes):
            rows=oriented[joint]
            terminals=tuple(index for index,(_,child) in enumerate(rows) if child is None)
            self.terminals[joint]=terminals
            self.lengths[joint]=tuple(rows[index][0]['grid_length'] for index in terminals)
            if len(terminals)<(1 if i in (0,len(self.nodes)-1) else 2):return
        self.eligible=sum(self.k)<n

    def normal_flags(self,i):
        return (i==0,i==len(self.nodes)-1)

    def plans(self):
        if not self.eligible:return
        domains=[self.gaps(self.lengths[joint],self.n,self.normal_flags(i),
                           (True,True),self.ordering_policy)
                 for i,joint in enumerate(self.nodes)]
        for heights in sum_witnesses(domains,self.n-sum(self.k),self.spend):
            self.spend();starts=[];ends=[];cursor=0
            for i,height in enumerate(heights):
                starts.append(cursor);ends.append(cursor+height)
                cursor+=height+(self.k[i] if i<len(self.k) else 0)
            if cursor!=self.n:continue
            pockets={joint:((0,0,self.n,self.n) if i==self.root_index else
                            (0,0,self.n,ends[i]) if i<self.root_index else
                            (0,starts[i],self.n,self.n))
                     for i,joint in enumerate(self.nodes)}
            joints={}
            for i,joint in enumerate(self.nodes):
                outgoing=[]
                for index,(_,child) in enumerate(self.oriented[joint]):
                    self.spend()
                    if child is None:continue
                    j=self.indices[child]
                    if abs(i-j)!=1:return  # Full graph check makes this unreachable.
                    outer=((0,0,self.n,starts[i]) if j<i else
                           (0,ends[i],self.n,self.n))
                    outgoing.append(dict(index=index,child_joint=child,outer=outer,
                                         child_pocket=pockets[child]))
                joints[joint]=dict(path_index=i,pocket=pockets[joint],
                    row_rect=(0,starts[i],self.n,ends[i]),row_axis=0,
                    terminal_indices=self.terminals[joint],outgoing=tuple(outgoing),
                    numeric_normal_b=self.normal_flags(i),numeric_tangent_b=(True,True))
            self.stats['path_slab_numeric_plans']+=1
            yield dict(family=FAMILY,path_nodes=self.nodes,semantic_root=self.root,
                       ordering_policy=self.ordering_policy,joints=joints)
