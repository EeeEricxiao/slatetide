"""Private CPython bridge. All arrays use native byte order."""

def run(
    op: int, items: int, budget: float, floor: float, scores: bytes, query: bytes, /
) -> bytes: ...
def dist2(
    items: int,
    budget: float,
    floor: float,
    scores: bytes,
    other_budget: float,
    other_floor: float,
    other_scores: bytes,
    /,
) -> bytes: ...
