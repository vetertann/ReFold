"""Independent exact readback of whole-terminal signs on an audited atlas.

No source solver, assignment constructor, physical checker or geometry builder
is imported. The unchanged baseline is audited before candidate admission.
"""

from collections import defaultdict,deque

from fractions import Fraction as Q

class SignedTerminalArtifactError(ValueError):pass

def require(value,message):
    if not value:raise SignedTerminalArtifactError(message)

def point(p):return tuple(Q(str(x)) for x in p)

def compose(t,s):
    a,b,c,d,x,y=t;e,f,g,h,u,v=s
    return a*e+b*g,a*f+b*h,c*e+d*g,c*f+d*h,a*u+b*v+x,c*u+d*v+y

def mapped(t,p):return t[0]*p[0]+t[1]*p[1]+t[4],t[2]*p[0]+t[3]*p[1]+t[5]

def label_closure(fold,points):
    """Reconstruct exact maps from actual F/M/V activity, in face0 gauge."""
    faces=fold['faces_vertices'];incidence=defaultdict(list);adjacency=defaultdict(list)
    for fid,face in enumerate(faces):
        for a,b in zip(face,face[1:]+face[:1]):incidence[tuple(sorted((a,b)))].append(fid)
    identity=(Q(1),Q(0),Q(0),Q(1),Q(0),Q(0))
    for eid,(edge,label) in enumerate(zip(fold['edges_vertices'],fold['edges_assignment'])):
        fs=incidence[tuple(sorted(edge))];require(len(fs)==(1 if label=='B' else 2),'candidate atom activity/material incidence differs')
        if label=='B':continue
        p,q=(points[v] for v in edge);dx,dy=q[0]-p[0],q[1]-p[1];norm=dx*dx+dy*dy
        require(norm>0 and label in ('M','V','F'),'candidate interior atom label or extent invalid')
        a,b,c,d=(dx*dx-dy*dy)/norm,2*dx*dy/norm,2*dx*dy/norm,(dy*dy-dx*dx)/norm
        seam=identity if label=='F' else (a,b,c,d,p[0]-a*p[0]-b*p[1],p[1]-c*p[0]-d*p[1])
        left,right=fs;adjacency[left].append((right,seam,eid));adjacency[right].append((left,seam,eid))
    result={0:identity};pending=deque([0]);visits=0
    while pending:
        fid=pending.popleft()
        for other,seam,eid in adjacency[fid]:
            visits+=1;wanted=compose(result[fid],seam)
            if other in result:require(result[other]==wanted,'candidate exact label Fraction closure mismatch at atom '+str(eid))
            else:result[other]=wanted;pending.append(other)
    require(set(result)==set(range(len(faces))),'candidate actual material face graph is disconnected')
    return tuple(result[f] for f in range(len(faces))),incidence,visits
