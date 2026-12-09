"""Exact original longitudinal source fields on actual auxiliary contacts."""
from fractions import Fraction as Q

from . import internal_edge_allocation as geometry
from .metric_rectangular_packing import MetricPackingError


class SourceContactFieldUnknown(ValueError):
    """The original source exists, but this field reconstruction is unsupported."""


def axis_contact_longitudinal_source(row,n,p1,p2,spend=lambda:None):
    """Reconstruct a source field and every minimum-affine contact event.

    The result is a source witness only. A signed reader must still measure
    the same values on the actual original-owner facets in the root frame.
    Unit-cell/bent ribbons need their own ordered-track field reconstruction;
    they are unresolved here rather than relabeled as rectangular material.
    """
    if (row.get('cell_river_paths') is not None or row.get('river_centerline') is not None
            or row.get('auxiliary_strips')):
        raise SourceContactFieldUnknown('original ribbon/composite contact field is unresolved')
    p,q=tuple(map(Q,p1)),tuple(map(Q,p2))
    if len(p)!=2 or len(q)!=2 or p==q or (p[0]!=q[0] and p[1]!=q[1]):
        raise MetricPackingError('axis auxiliary contact is not one actual axial source segment')
    if row.get('directed_longitudinal_form') is not None:
        kind='affine';forms=[tuple(map(Q,row['directed_longitudinal_form']))]
    else:
        kind='minimum_affine';forms=geometry._forms(row,n)
    if not forms or any(len(form)!=3 for form in forms):
        raise MetricPackingError('original auxiliary contact lacks its exact longitudinal field')
    parameters={Q(0),Q(1)}
    def value(form,t):
        return geometry._value(form,tuple(p[i]+t*(q[i]-p[i]) for i in (0,1)))
    for i,f in enumerate(forms):
        for g in forms[:i]:
            spend();a=value(f,Q(0))-value(g,Q(0));b=value(f,Q(1))-value(g,Q(1))
            if a!=b:
                t=a/(a-b)
                if 0<t<1 and value(f,t)==min(value(h,t) for h in forms):parameters.add(t)
    events=[]
    for t in sorted(parameters):
        spend();point=tuple(p[i]+t*(q[i]-p[i]) for i in (0,1))
        events.append(dict(parameter=str(t),point=list(map(str,point)),
            value=str(min(geometry._value(f,point) for f in forms))))
    k=Q(str(row['grid_length']))
    if any(not 0<=Q(event['value'])<=k for event in events):
        raise MetricPackingError('auxiliary contact leaves original longitudinal source range')
    return dict(kind=kind,
        **(dict(form=list(map(str,forms[0]))) if kind=='affine' else
           dict(forms=[list(map(str,f)) for f in forms])),
        original_owner=row['branch'],origin_joint=row['parent_joint'],
        tip_joint=row.get('child_joint',row['end'] if row['parent_joint']==row['start'] else row['start']),
        grid_length=str(k),source_events=events)
