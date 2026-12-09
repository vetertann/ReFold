"""Engine-independent strict argument validator shared by shaping facades."""
import math


def validate_arguments(value, schema, path="arguments"):
    """Small strict validator for exactly the JSON-schema subset emitted above."""
    for key in ("anyOf", "oneOf"):
        if key in schema:
            successes = 0
            for option in schema[key]:
                try:
                    validate_arguments(value, option, path)
                    successes += 1
                except ValueError:
                    pass
            if successes < 1 or (key == "oneOf" and successes != 1):
                raise ValueError(f"{path}: does not match a legal {key} argument schema")
            return
    kind = schema.get("type")
    valid = {"object": lambda: type(value) is dict,
             "array": lambda: type(value) is list,
             "string": lambda: type(value) is str,
             "boolean": lambda: type(value) is bool,
             "integer": lambda: type(value) is int,
             "number": lambda: type(value) in (int, float) and math.isfinite(value)}
    if kind in valid and not valid[kind]():
        raise ValueError(f"{path}: expected {kind}")
    if "const" in schema and value != schema["const"]:
        raise ValueError(f"{path}: expected {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path}: choose from {schema['enum']}")
    if kind in ("integer", "number"):
        for key, relation in (("minimum", lambda a, b: a >= b), ("maximum", lambda a, b: a <= b),
                              ("exclusiveMinimum", lambda a, b: a > b), ("exclusiveMaximum", lambda a, b: a < b)):
            if key in schema and not relation(value, schema[key]):
                raise ValueError(f"{path}: violates {key}={schema[key]}")
    if kind == "object":
        if not all(type(k) is str for k in value):
            raise ValueError(f"{path}: keys must be strings")
        if any(k not in value for k in schema.get("required", ())):
            raise ValueError(f"{path}: missing required keys {schema['required']}")
        if len(value) < schema.get("minProperties", 0) or len(value) > schema.get("maxProperties", 256):
            raise ValueError(f"{path}: invalid number of properties")
        props = schema.get("properties", {})
        for key, item in value.items():
            child = props.get(key, schema.get("additionalProperties", False))
            if child is False:
                raise ValueError(f"{path}: unknown argument {key!r}")
            validate_arguments(item, child, f"{path}.{key}")
    if kind == "array":
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", 64):
            raise ValueError(f"{path}: invalid list length")
        for i, item in enumerate(value):
            validate_arguments(item, schema["items"], f"{path}[{i}]")
        if schema.get("uniqueItems") and any(x in value[:i] for i, x in enumerate(value)):
            raise ValueError(f"{path}: repeated items")
