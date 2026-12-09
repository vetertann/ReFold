from __future__ import annotations

from dataclasses import dataclass

from typing import Any

@dataclass(frozen=True)
class LLMJsonSchema:
    required_keys: set[str]
    allowed_keys: set[str] | None = None

def validate_json_schema(data: dict[str, Any], schema: LLMJsonSchema) -> bool:
    keys = set(data)
    if not set(schema.required_keys).issubset(keys):
        return False
    if schema.allowed_keys is not None and not keys.issubset(set(schema.allowed_keys)):
        return False
    return True
