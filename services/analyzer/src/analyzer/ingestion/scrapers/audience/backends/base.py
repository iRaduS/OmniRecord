"""What every AI backend provides. The rest of the code doesn't know which one answers."""

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class Answer:
    content: dict[str, Any]  # follows the schema that was asked for
    input_tokens: int = 0
    output_tokens: int = 0


class BackendError(Exception):
    """A call failed. `fatal` means every other call would fail too, for example a wrong key."""

    def __init__(self, message: str, *, fatal: bool = False) -> None:
        super().__init__(message)
        self.fatal = fatal


class Backend(Protocol):
    name: str
    model: str

    def ask(self, instructions: str, data: str, schema: dict[str, Any]) -> Answer:
        """One question, one answer in the shape of `schema`. Called from several threads."""
        ...
