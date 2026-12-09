"""Preserve saved material event identity through later source refinement."""

from copy import deepcopy

def remap_material_events(events, parents):
    """Bind old event transforms to every new child of their retained facets.

    A transform acts in world coordinates, so every child inherits its parent's
    same delta. Its original incoming parent ID remains provenance, while its
    piece ID is rewritten into the final material indexing used by playback.
    """
    from .native_pose import PoseStop
    result = []
    for event in events:
        ids = set(event.get('moving_piece_ids', []))
        mapped = dict(event, moving_piece_ids=[i for i, parent in enumerate(parents) if parent in ids])
        if 'facet_transforms' in event:
            rows = event['facet_transforms']
            if (not isinstance(rows, list) or
                    any(not isinstance(row, dict) or type(row.get('piece_id')) is not int for row in rows)):
                raise PoseStop('geometric_event_refinement', 'per-facet event has invalid material IDs', unknown=True)
            lookup = {row['piece_id']: row for row in rows}
            if len(lookup) != len(rows) or any(parent not in lookup for parent in parents):
                raise PoseStop('geometric_event_refinement', 'per-facet event omits a refined parent or duplicates its ID', unknown=True)
            mapped['facet_transforms'] = [dict(deepcopy(lookup[parent]), piece_id=i)
                                           for i, parent in enumerate(parents)]
        result.append(mapped)
    return result
