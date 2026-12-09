"""Actual unit flaps beside native stack river visits.

The original branch remains one semantic owner. Each unit flap is retained
submaterial before an opening or after a closing visit; an axis river can have
one on each original endpoint. All geometry is reconstructed from the real
main unit paths or terminal chart, with ordinary unit-flap corner ridges at
occupied side banks.
"""
from fractions import Fraction as Q

from .metric_rectangular_packing import MetricPackingError
from .native_cell_river import build_cell_river
from . import internal_edge_allocation as geometry

SCHEMA='p57.native_stack_auxiliary_strip.v1'


def _need(value,reason):
    if not value:raise MetricPackingError('stack auxiliary: '+reason)


def _bounds(rectangles):
    return [min(r[0] for r in rectangles),min(r[1] for r in rectangles),
            max(r[2] for r in rectangles),max(r[3] for r in rectangles)]


def stack_auxiliary_descriptor(row,n,side,source_width):
    """Derive a selected visit's true rectangle/banks from the main ribbon."""
    _need(side in ('top','bottom'),'unknown visit side')
    terminal=row.get('kind')=='flap'
    style=row.get('stack_flap_geometry') if terminal else row.get('stack_river_geometry')
    _need(style in ('axis','right','left'),'missing original stack branch geometry')
    main=row['metric_rectangles'];x0,a,x1,b=_bounds(main);k=row['grid_length']
    _need((style=='axis' and x0==0 and x1==n) or
          (style=='right' and x1==n) or (style=='left' and x0==0),
          'main river does not reach its original square side')
    if side=='top':
        rect=[x0,a-2,x1,a];root,returned,midpoint=a-2,a,a-1
        joint=row['parent_joint']
    else:
        rect=[x0,b,x1,b+2];root,returned,midpoint=b+2,b,b+1
        joint=row['child_joint'] if style=='axis' and not terminal else row['parent_joint']
    _need(0<=rect[0]<rect[2]<=n and 0<=rect[1]<rect[3]<=n,
          'unit flap leaves the requested original square')
    # This physical cross-section lies inside all k actual main unit tracks.
    # A U ribbon uses its long straight top portion, away from corner ridges.
    cross=(Q(x0+k+x1,2) if style=='right' else
           Q(x0+x1-k,2) if style=='left' else Q(x0+x1,2))
    return dict(schema=SCHEMA,construction_kind='stacking_unit_flap',
        id=row['branch']+':stack:'+side+':unit-level-shifter',owner=row['branch'],
        parent_joint=joint,bank=side,half_depth=1,orientation='horizontal',rectangle=rect,
        root_bank=[[x0,root],[x1,root]],return_bank=[[x0,returned],[x1,returned]],
        ridge=[[x0+int(x0!=0),midpoint],[x1-int(x1!=n),midpoint]],
        main_material_arc=[[str(cross),str(a)],[str(cross),str(a+k)]],
        semantic_edge=False,semantic_length=0,source_selection_width=source_width)


def attach_stack_auxiliary(row,n,sides,source_width):
    """Retain all selected actual flaps without changing the main metric path."""
    _need(bool(sides) and len(set(sides))==len(sides),'duplicate or empty visit selection')
    row['metric_rectangles']=[list(r) for r in row['owned_rectangles']]
    strips=[stack_auxiliary_descriptor(row,n,side,source_width) for side in sides]
    row['auxiliary_strips']=strips
    row['owned_rectangles']=row['metric_rectangles']+[s['rectangle'] for s in strips]
    row['outer_rect']=_bounds(row['owned_rectangles'])
    child_aux=[s['rectangle'] for s in strips if s['parent_joint']==row.get('child_joint')]
    row['occupied_auxiliary_child_cells']=[list(p) for p in sorted({(x,y) for r in child_aux
        for x in range(r[0],r[2]) for y in range(r[1],r[3])})]
    # Reconstruct now, so an invalid mutation never enters the frontier.
    stack_level_shift_sources(row,n)
    return row


def stack_level_shift_sources(row,n):
    """Rebuild actual main source and every unit flap; reject extra material."""
    strips=row.get('auxiliary_strips',())
    _need(bool(strips) and all(s.get('construction_kind')=='stacking_unit_flap' for s in strips),
          'unsupported mixed auxiliary construction')
    _need(len({s.get('bank') for s in strips})==len(strips)<=2,'duplicate unit-flap visit')
    terminal=row.get('kind')=='flap'
    result=[]
    if terminal:
        from .native_terminal_charts import terminal_chart_choice
        _need(len(row.get('metric_rectangles',()))==1,'terminal must keep one actual main rectangle')
        main=row['metric_rectangles'][0]
        edge=dict(name=row['branch'],start=row['start'],end=row['end'],length=row['requested_length'],grid_length=row['grid_length'])
        rebuilt=terminal_chart_choice(edge,row['parent_joint'],main,n)
        _need(rebuilt is not None and all(row.get(key)==rebuilt.get(key) for key in
            ('front_mode','selected_boundary_front','virtual_return_front','return_tie_seam','active_boundary_axis_seed','front_provenance')),
            'main terminal paper differs from its original-length chart')
        for ridge in sorted(geometry._ridge_segments(rebuilt,n),key=lambda s:(s.p1,s.p2)):
            result.append(dict(branch=row['branch'],p1=list(map(str,ridge.p1)),p2=list(map(str,ridge.p2)),
                role='ridge',reason='stack_original_terminal_main_ridge'))
    else:
        band=build_cell_river(n,row['grid_length'],row['cell_river_paths'])
        _need(row.get('metric_rectangles')==band['owned_rectangles'] and
            row.get('contour_tracks')==band['contour_tracks'],
            'main river paper differs from its actual unit paths')
    expected=[]
    for strip in strips:
        width=strip.get('source_selection_width',1)
        from .native_auxiliary_strips import level_shift_eligible
        _need(level_shift_eligible(dict(source_width=width)),'source semantic width is not eligible')
        rebuilt=stack_auxiliary_descriptor(row,n,strip.get('bank'),width)
        _need(strip==rebuilt,'unit-flap geometry differs from its original stack visit')
        expected.append(rebuilt['rectangle'])
        def source(line,role,**extra):
            return dict(branch=row['branch'],p1=list(map(str,line[0])),p2=list(map(str,line[1])),
                role=role,auxiliary_id=strip['id'],**extra)
        # Unit flap roots include its actual occupied side bank. Corner
        # diagonals are necessary there; a full-width midpoint alone is wrong.
        flap=dict(outer_rect=rebuilt['rectangle'],owned_rectangles=[rebuilt['rectangle']],
                  grid_length=1,kind='flap')
        for ridge in sorted(geometry._ridge_segments(flap,n),key=lambda s:(s.p1,s.p2)):
            result.append(source((ridge.p1,ridge.p2),'ridge',reason='stack_unit_level_shifter_ridge'))
        result.append(source(rebuilt['return_bank'],'hinge',joint=rebuilt['parent_joint'],
            reason='stack_unit_level_shifter_original_root_return'))
    _need(row['owned_rectangles']==row['metric_rectangles']+expected and
        row['outer_rect']==_bounds(row['owned_rectangles']),
        'unit-flap union changed original source ownership')
    child_aux=[s['rectangle'] for s in strips if s['parent_joint']==row.get('child_joint')]
    expected_child=[list(p) for p in sorted({(x,y) for r in child_aux
        for x in range(r[0],r[2]) for y in range(r[1],r[3])})]
    _need(row.get('occupied_auxiliary_child_cells')==expected_child,
          'auxiliary child-bank relation differs from actual original endpoint')
    rects=row['owned_rectangles']
    for i,a in enumerate(rects):
        for b in rects[:i]:
            _need(max(a[0],b[0])>=min(a[2],b[2]) or max(a[1],b[1])>=min(a[3],b[3]),
                'main river and unit flap overlap')
    return result
