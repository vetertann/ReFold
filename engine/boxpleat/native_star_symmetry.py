"""Original numeric star involutions in an explicit semantic angle frame.

Construction still uses original lengths and original paper coordinates.
Temporary relative angles classify paired source choices only; original target
angles are never snapped or rewritten. The 1e-3 degree classification tolerance
is the pinned source's existing symmetry policy, not a folding acceptance gate.
"""
from copy import deepcopy
from decimal import Decimal,localcontext
from fractions import Fraction as Q
from hashlib import sha256
import json
import math

from .internal_reflection_allocation import source_reflection
from .metric_rectangular_packing import MetricPackingError

SOURCE_ANGLE_TOL=Q(1,1000)


def star_source_reflection(tree,oriented,*,spend=lambda count=1:None):
    """Reuse the exact source validator, retaining the original target frame."""
    try:
        return source_reflection(tree,oriented,spend=spend)
    except MetricPackingError as original_error:
        if not str(original_error).startswith('UNSUPPORTED_REFLECTION:'):raise
    root=tree['root'];rows=oriented.get(root,())
    if len(rows)!=len(tree['children']) or any(child is not None for _,child in rows):
        raise MetricPackingError('UNSUPPORTED_REFLECTION: numeric angle-frame wrapper requires a terminal star')
    raw={edge['name']:edge for edge in tree['children']};data={}
    for edge,_ in rows:
        spend();item=raw[edge['name']]
        az,el=item['azimuth_angle'],item['elevation_angle']
        if any(isinstance(v,bool) or not math.isfinite(float(v)) for v in (az,el)):
            raise MetricPackingError('reflection angles must be finite numbers')
        az,el=Q(str(az)),Q(str(el))
        if item['start']!=root:az+=180;el=-el
        data[edge['name']]=(edge,az%360,el)
    def wrap(value):return (value+180)%360-180
    def decimal_text(value):
        # The existing validator first parses a finite float. Input decimal
        # angles and their averages have terminating decimal denominators;
        # preserve their exact value rather than feeding it a fraction string.
        with localcontext() as context:
            context.prec=2*max(len(str(abs(value.numerator))),len(str(value.denominator)))+16
            return format(Decimal(value.numerator)/Decimal(value.denominator),'f')
    def error(name,mate,axis,mode):
        _,az,el=data[name];_,mz,ml=data[mate]
        if mode=='azimuth':return abs(wrap(mz-(2*axis-az))),abs(ml-el)
        return abs(ml-(2*axis-el)),abs(wrap(mz-az))
    names=sorted(data)
    for mode in ('azimuth','elevation'):
        values=[data[name][1 if mode=='azimuth' else 2] for name in names]
        axes=set(values)
        for a in values:
            for b in values:
                spend();axes.add((a+b)/2)
        if mode=='azimuth':axes={value%180 for value in axes}
        for axis in sorted(axes):
            spend();pairing={};remaining=set(names)
            def match():
                if not remaining:return True
                name=min(remaining);remaining.remove(name)
                candidates=[name]+sorted(remaining)
                for mate in candidates:
                    spend()
                    if data[name][0]['grid_length']!=data[mate][0]['grid_length']:continue
                    if Q(str(data[name][0]['length']))!=Q(str(data[mate][0]['length'])):continue
                    if max(error(name,mate,axis,mode))>SOURCE_ANGLE_TOL:continue
                    pairing[name]=mate;pairing[mate]=name
                    if mate!=name:remaining.remove(mate)
                    if match():return True
                    if mate!=name:remaining.add(mate)
                    pairing.pop(name,None);pairing.pop(mate,None)
                remaining.add(name);return False
            if not match():continue
            # A plane containing every branch without pairing any original
            # owner does not offer a new half-domain construction choice.
            if not any(name!=mate for name,mate in pairing.items()):continue
            derived=deepcopy(tree);prepared={}
            for name in names:
                spend();mate=pairing[name]
                if name in prepared:continue
                _,az,el=data[name];_,mz,ml=data[mate]
                primary=(az if mode=='azimuth' else el)
                other=(mz if mode=='azimuth' else ml)
                if mate==name:
                    delta=(180 if mode=='azimuth' and abs(wrap(primary-axis))>90 else 0)
                    secondary=el if mode=='azimuth' else az
                else:
                    delta=(wrap(primary-other)/2 if mode=='azimuth' else (primary-other)/2)
                    secondary=((el+ml)/2 if mode=='azimuth' else (az+wrap(mz-az)/2)%360)
                prepared[name]=(delta,secondary);prepared[mate]=(-delta,secondary)
            for item in derived['children']:
                spend();edge,_,_=data[item['name']];endpoint=edge['end'] if edge['start']==root else edge['start']
                item.update(start=root,end=endpoint,azimuth_angle=decimal_text(Q(prepared[item['name']][0])),
                    elevation_angle=decimal_text(Q(prepared[item['name']][1])))
            reflected=source_reflection(derived,oriented,pairing=pairing,spend=spend)
            residuals=[error(name,pairing[name],axis,mode) for name in names]
            # Original elevation relations are deliberately non-periodic.
            if max(max(pair) for pair in residuals)>SOURCE_ANGLE_TOL:continue
            reflected.update(source_rule='validated original numeric reflection around explicit semantic angle axis',
                semantic_reflection=dict(angle=mode,axis_degrees=str(axis),
                    classification_tolerance_degrees=str(SOURCE_ANGLE_TOL),
                    maximum_original_angle_residual_degrees=str(max(max(pair) for pair in residuals)),
                    original_tree_sha256=sha256(json.dumps(tree,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                    original_targets_rewritten=False))
            return reflected
    raise MetricPackingError('UNSUPPORTED_REFLECTION: original star has no validated numeric angle involution')
