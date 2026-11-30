"""Tests for the bank capacity: which frame is not kept when the bank is full."""

from __future__ import annotations

import pytest

from tagurit.client.frame_scheduler import FrameScheduler
from tagurit.client.scheduler_datatypes import SchedulerState
from tagurit.protocol import ImageFrame


def frame(frame_id: int, priority: float) -> ImageFrame:
    return ImageFrame(frame_id, float(frame_id), b"image", priority)


def outage(capacity: int | None, clock=lambda: 0.0, **options) -> FrameScheduler:
    scheduler = FrameScheduler(bank_capacity=capacity, clock=clock, **options)
    scheduler.set_connected(False)
    return scheduler


def evicted(scheduler: FrameScheduler) -> list[int]:
    return [gone.frame_id for gone in scheduler.take_evicted()]


def test_a_capacity_must_be_a_positive_whole_number() -> None:
    for bad in (0, -3, 2.5, True):
        with pytest.raises(ValueError):
            FrameScheduler(bank_capacity=bad)
    assert FrameScheduler().bank_capacity is None
    assert FrameScheduler(bank_capacity=4).bank_capacity == 4


def test_without_a_capacity_the_bank_keeps_everything() -> None:
    scheduler = outage(None)
    for number in range(1, 201):
        scheduler.add_frame(frame(number, 0.5))
    assert scheduler.stored_count() == 200 and evicted(scheduler) == []


def test_a_higher_score_evicts_the_lowest_held() -> None:
    scheduler = outage(3)
    for number, priority in ((1, 0.4), (2, 0.2), (3, 0.6)):
        scheduler.add_frame(frame(number, priority))
    assert evicted(scheduler) == []

    scheduler.add_frame(frame(4, 0.5))
    assert evicted(scheduler) == [2]  # the lowest held, and it scored less than the newcomer
    assert scheduler.stored_count() == 3
    assert evicted(scheduler) == []  # each eviction is handed over once


def test_a_frame_that_beats_nothing_held_is_the_one_not_kept() -> None:
    scheduler = outage(2)
    scheduler.add_frame(frame(1, 0.6))
    scheduler.add_frame(frame(2, 0.7))
    scheduler.add_frame(frame(3, 0.3))
    assert evicted(scheduler) == [3]
    scheduler.add_frame(frame(4, 0.6))  # equal to the lowest held is not higher
    assert evicted(scheduler) == [4]
    assert scheduler.stored_count() == 2

    scheduler.set_connected(True)
    assert scheduler.state == SchedulerState.REINTEGRATING
    sent = [scheduler.pop_next_frame().frame_id for _ in range(2)]
    assert sent == [2, 1] and scheduler.pop_next_frame() is None


def test_among_equal_lowest_scores_the_oldest_goes() -> None:
    scheduler = outage(2)
    scheduler.add_frame(frame(1, 0.3))
    scheduler.add_frame(frame(2, 0.3))
    scheduler.add_frame(frame(3, 0.9))
    assert evicted(scheduler) == [1]


def test_a_live_frame_moved_into_a_full_bank_competes_like_an_arrival() -> None:
    now = 0.0
    scheduler = FrameScheduler(bank_capacity=1, migration_interval=1.0, clock=lambda: now)
    scheduler.add_frame(frame(1, 0.2))  # still connected: these wait in the live queue
    scheduler.add_frame(frame(2, 0.8))
    scheduler.set_connected(False)
    scheduler.add_frame(frame(3, 0.5))  # straight to the bank, which is now full

    now = 1.0
    assert scheduler.migrate_live_frame().frame_id == 1
    assert evicted(scheduler) == [1]  # scored less than what the bank holds
    now = 2.0
    assert scheduler.migrate_live_frame().frame_id == 2
    assert evicted(scheduler) == [3]  # scored more, so it takes the place
    assert (scheduler.live_count(), scheduler.stored_count()) == (0, 1)
    assert scheduler.pending_count() == 1


def test_the_capacity_leaves_the_live_queue_and_frames_in_flight_alone() -> None:
    scheduler = FrameScheduler(bank_capacity=1, window_size=2)
    for number in range(1, 6):
        scheduler.add_frame(frame(number, 0.1 * number))
    assert scheduler.reserve_next_frame().frame_id == 1
    assert (scheduler.live_count(), scheduler.inflight_count()) == (4, 1)
    assert evicted(scheduler) == []
