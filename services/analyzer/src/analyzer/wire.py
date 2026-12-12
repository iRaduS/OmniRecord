"""Base for pydantic mirrors of the zod contracts in packages/contracts.

Python code uses snake_case attributes; the wire is camelCase. Unknown fields are refused on what
we produce (catches typos) and ignored on what we receive (newer producers may add fields).
Optional fields are omitted when None, because zod's `.optional()` refuses null.
"""

from typing import Any, Self

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

# CONTRACT_VERSION in packages/contracts/src/common.ts.
CONTRACT_VERSION = "0.1"


class WireModel(BaseModel):
    """Something we produce. Strict: an unknown field is a bug."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        validate_by_name=True,
        validate_by_alias=True,
        serialize_by_alias=True,
        extra="forbid",
    )

    def to_wire(self) -> dict[str, Any]:
        return self.model_dump(mode="json", by_alias=True, exclude_none=True)

    @classmethod
    def from_wire(cls, data: Any) -> Self:
        return cls.model_validate(data, by_alias=True)


class InboundModel(WireModel):
    """Something we receive. Lenient about fields added by newer producers."""

    model_config = ConfigDict(extra="ignore")
