"""Contract for one resident decoder stage or expert stage."""
from typing import Protocol, Any


class DecoderStage(Protocol):
    config: Any
    indices: Any
    cache: dict

    async def step(self, rid: str, pos: int, n: int, data: Any, dispatch=None) -> Any: ...
