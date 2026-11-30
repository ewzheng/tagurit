"""
What a run would have delivered had the scout sent its frames in capture order.

The debrief compares the run with this baseline, a scout that tags nothing
and sends first in, first out. The replay keeps everything about the run
but the order: each moment a frame's receipt arrived is one slot the link
carried a frame in, and the baseline spends that slot on the oldest frame
it still holds. Both scouts then hold equally many undelivered frames at
every moment, so the baseline is caught up exactly when the run was, and
the link is never credited with more than it was seen to carry.

A slot stands for one frame whatever its size, which holds as long as
frames are about equally large on the wire. Standard library only, and
nothing here reads the pipeline.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence


def capture_order(
    captured: Sequence[float],
    slots: Sequence[float],
    capacity: int | None = None,
) -> list[float | None]:
    """
    Replay delivery slots over frames sent first in, first out.

    Each slot delivers the oldest frame captured by then and still waiting.
    A slot that finds nothing waiting goes unused. With a ``capacity`` the
    scout holds at most that many waiting frames and drops one that is
    captured while it is full, as a full queue does. Frames and slots may
    come in any order. A capacity below 1 RAISES ValueError.

    Parameters:
        - captured (Sequence[float]): capture time of each frame, seconds on one clock
        - slots (Sequence[float]): times a frame was delivered in the run, on that clock
        - capacity (int | None): most frames the baseline may hold waiting; None is no limit

    Return: per frame, the time it is delivered, or None when it never is
    """
    if capacity is not None and capacity < 1:
        raise ValueError(f"capacity must be at least 1, got {capacity}")
    arrivals: list[float | None] = [None] * len(captured)
    order = sorted(range(len(captured)), key=lambda i: (captured[i], i))
    waiting: deque[int] = deque()
    taken = 0
    for slot in sorted(slots):
        while taken < len(order) and captured[order[taken]] <= slot:
            if capacity is None or len(waiting) < capacity:
                waiting.append(order[taken])
            taken += 1
        if waiting:
            arrivals[waiting.popleft()] = slot
    return arrivals
