"""Existing exact terminal boundary charts for general owner-root alternatives."""
from .internal_boundary_fronts import leaf_charts
from .metric_rectangular_packing import MetricPackingError
from .native_owner_regions import owner_record


def terminal_chart_choice(edge,joint,rect,n,index=0,spend=lambda:None):
    """Select one native original-length chart, preferring the prior REAL map.

    Returned charts preserve an original owner on actual in-square material;
    only a true square boundary can supply a paired/clipped return front. The
    complete emitted square and its signed reaches remain separately checked.
    """
    if type(index) is not int or index<0:
        raise MetricPackingError('INVALID_REQUEST: terminal chart index must be nonnegative')
    def debit(count=1):
        for _ in range(count):spend()
    charts=leaf_charts(tuple(rect),n,edge['grid_length'],True,
        allow_clipped_return_fronts=True,spend=debit)
    charts=sorted(charts,key=lambda row:row['front_mode']!='REAL_ROOT')
    if index>=len(charts):return None
    return dict(owner_record(edge,joint,rect,json_rectangles=True),**charts[index])
