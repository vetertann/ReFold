"""Typed failures shared by the constructor and its request supervisor."""


class CorigamiBaseError(ValueError):
    def __init__(self, stage, reason, *, resource_unknown=False, packing_failure_kind=None):
        self.stage = stage
        self.packing_failure_kind = packing_failure_kind
        self.resource_unknown = resource_unknown
        super().__init__(reason)
