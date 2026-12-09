"""Proper material frame for a certified one-joint terminal tree.

The source's actual finite joint interval and owned distal extrema define the
frame. Semantic start/end records are preserved, including tip-to-joint edges.
This changes coordinates only; it neither moves a packet nor improves shape.
"""

from fractions import Fraction as Q

import math

def derive_terminal_frame(branches, joint_images, pieces, scale):
    def need(ok, message):
        if not ok:
            raise ValueError(message)
    need(len(joint_images) == 1, 'Terminal material frame requires exactly one real joint')
    joint, images = next(iter(joint_images.items()))
    root_points = sorted(set(images))
    need(len(root_points) >= 2, 'Terminal material frame has no finite root interval')
    origin, endpoint = root_points[0], root_points[-1]
    tangent = endpoint[0]-origin[0], endpoint[1]-origin[1]
    norm2 = tangent[0]**2+tangent[1]**2
    need(norm2 > 0 and all((q[0]-origin[0])*tangent[1] == (q[1]-origin[1])*tangent[0]
                          for q in root_points), 'Terminal root supports are not one straight finite interval')
    normal = tangent[1], -tangent[0]
    dot = lambda a,b:a[0]*b[0]+a[1]*b[1]
    specs, records = {}, []
    for name, branch in branches.items():
        need((branch['start'] == joint) != (branch['end'] == joint),
             'Every terminal must attach to the one actual joint')
        cloud = {q for piece in pieces if piece['owner'] == name for q in piece['flat_exact']}
        need(cloud, 'Terminal owned material is absent: '+name)
        level = {q:dot((q[0]-origin[0],q[1]-origin[1]),normal) for q in cloud}
        lo,hi = min(level.values()),max(level.values())
        need(lo >= 0 or hi <= 0, 'Terminal owned material straddles the actual root: '+name)
        extent = max(abs(lo),abs(hi))
        requested = Q(str(branch['length']))*Q(str(scale))
        need(extent > 0 and requested > 0 and extent**2 == requested**2*norm2,
             'Actual terminal distal reach differs from requested length: '+name)
        roots = sorted(q for q,value in level.items() if value == 0)
        tips = sorted(q for q,value in level.items() if abs(value) == extent)
        need(len(roots) >= 2, 'Terminal has no finite owned root support: '+name)
        parameter = lambda q:dot((q[0]-origin[0],q[1]-origin[1]),tangent)/norm2
        root_lo,root_hi = min(map(parameter,roots)),max(map(parameter,roots))
        need(0 <= root_lo < root_hi <= 1 and all(root_lo <= parameter(q) <= root_hi for q in tips),
             'Distal support does not project onto the actual finite owned root: '+name)
        semantic_sign = 1 if branch['start'] == joint else -1
        outward_sign = 1 if hi > 0 else -1
        specs[name] = dict(material_root_joint=joint, material_tip_semantic_node=branch['end'] if semantic_sign > 0 else branch['start'],
                           semantic_direction_sign=semantic_sign)
        records.append(dict(branch=name, semantic_start=branch['start'],semantic_end=branch['end'],
                            semantic_direction_sign=semantic_sign, material_root_joint=joint,
                            actual_root_support_exact=[[str(v) for v in q] for q in roots],
                            actual_distal_support_exact=[[str(v) for v in q] for q in tips],
                            requested_grid_reach=str(requested),outward_normal_sign=outward_sign))
    anchor = next(iter(branches))
    anchor_record = next(r for r in records if r['branch'] == anchor)
    sign = anchor_record['outward_normal_sign']*anchor_record['semantic_direction_sign']
    denominator = math.sqrt(float(norm2))
    forward = sign*float(normal[0])/denominator,sign*float(normal[1])/denominator
    gauge = (forward,(-forward[1],forward[0]))
    evidence = dict(kind='owned_terminal_material_frame',anchor_branch=anchor,
                    anchor_semantic_azimuth=float(branches[anchor].get('azimuth_angle',0)),
                    planar_gauge_rows=[list(row) for row in gauge],determinant=1,
                    source_normal_preserved=True,coordinate_change_only=True,
                    actual_joint_support_exact=[[str(v) for v in q] for q in root_points],terminals=records)
    return dict(anchor=anchor,gauge=gauge,specs=specs,evidence=evidence,
                joint_level=gauge[0][0]*float(origin[0])+gauge[0][1]*float(origin[1]),joint=joint)

def derive_parallel_joint_frame(branches, joint_images):
    """Rotate proven parallel material intervals into the longitudinal gauge.

    This is a proper source-plane coordinate change, never a proposed hinge.
    Every original joint must independently be one finite collinear interval;
    all such intervals must be parallel. An internal semantic branch selects
    the forward normal. Original reach remains checked from the emitted paper.
    """
    def need(ok, message):
        if not ok:
            raise ValueError(message)
    intervals = {}
    tangent = None
    for name, images in joint_images.items():
        points = sorted(set(images))
        need(len(points) >= 2, 'Original joint lacks a finite material interval: '+name)
        a, b = points[0], points[-1]
        d = b[0]-a[0], b[1]-a[1]
        need(d != (0, 0) and all((p[0]-a[0])*d[1] == (p[1]-a[1])*d[0] for p in points),
             'Original joint material is not one straight interval: '+name)
        if tangent is None:
            tangent = d
        need(d[0]*tangent[1] == d[1]*tangent[0],
             'Original joint material intervals are not parallel: '+name)
        intervals[name] = points
    need(tangent is not None, 'No original joint material')
    normal = tangent[1], -tangent[0]
    level = lambda p:p[0]*normal[0]+p[1]*normal[1]
    levels = {name:level(points[0]) for name,points in intervals.items()}
    anchors = [b for b in branches.values() if b['start'] in levels and b['end'] in levels]
    need(anchors, 'No internal semantic branch joins original material intervals')
    anchor = anchors[0]
    delta = levels[anchor['end']]-levels[anchor['start']]
    need(delta != 0, 'Internal branch has zero longitudinal material extent')
    sign = 1 if delta > 0 else -1
    norm = math.sqrt(float(normal[0]**2+normal[1]**2))
    forward = sign*float(normal[0])/norm,sign*float(normal[1])/norm
    gauge = (forward,(-forward[1],forward[0]))
    return dict(anchor=anchor['name'],gauge=gauge,
                joints={name:sign*float(v)/norm for name,v in levels.items()},
                evidence=dict(kind='parallel_original_joint_material_frame',
                    anchor_branch=anchor['name'],planar_gauge_rows=[list(row) for row in gauge],
                    determinant=1,source_normal_preserved=True,coordinate_change_only=True,
                    original_joint_supports_exact={name:[[str(v) for v in p] for p in points]
                                                   for name,points in intervals.items()}))
