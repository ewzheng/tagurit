"""Tests that a detection waiting in the live queue is sent before the frames around it."""

from __future__ import annotations

import pytest

from tagurit.client.frame_scheduler import FrameScheduler
from tagurit.protocol import ImageFrame

THRESHOLD = 0.8


def scheduler_with(priorities: list[float], **options) -> FrameScheduler:
    """A connected scheduler holding one live frame per priority, IDs from 1 in arrival order."""
    scheduler = FrameScheduler(window_size=len(priorities) + 4, **options)
    for frame_id, priority in enumerate(priorities, start=1):
        scheduler.add_frame(ImageFrame(frame_id, float(frame_id), b"image", priority))
    return scheduler


def drained(scheduler: FrameScheduler) -> list[int]:
    order = []
    while (frame := scheduler.reserve_next_frame()) is not None:
        order.append(frame.frame_id)
    return order


def test_without_a_threshold_the_live_queue_is_first_in_first_out() -> None:
    scheduler = scheduler_with([0.1, 0.9, 0.2, 0.95])
    assert scheduler.live_order(10) == [1, 2, 3, 4]
    assert drained(scheduler) == [1, 2, 3, 4]


def test_detections_go_first_and_everything_else_stays_chronological() -> None:
    scheduler = scheduler_with([0.1, 0.9, 0.2, 0.95, 0.3], detection_threshold=THRESHOLD)
    assert scheduler.live_order(10) == [2, 4, 1, 3, 5]
    assert scheduler.live_order(3) == [2, 4, 1]
    assert scheduler.live_count() == 5  # the preview takes nothing
    assert drained(scheduler) == [2, 4, 1, 3, 5]


def test_a_frame_exactly_at_the_threshold_is_a_detection() -> None:
    scheduler = scheduler_with([0.5, THRESHOLD], detection_threshold=THRESHOLD)
    assert drained(scheduler) == [2, 1]


def test_a_live_queue_without_detections_is_unchanged() -> None:
    scheduler = scheduler_with([0.1, 0.5, 0.3], detection_threshold=THRESHOLD)
    assert drained(scheduler) == [1, 2, 3]


def test_a_detection_that_arrives_later_overtakes_the_frames_still_waiting() -> None:
    scheduler = scheduler_with([0.1, 0.2, 0.3], detection_threshold=THRESHOLD)
    assert scheduler.reserve_next_frame().frame_id == 1
    scheduler.add_frame(ImageFrame(4, 4.0, b"image", 0.9))
    assert drained(scheduler) == [4, 2, 3]


def test_live_turns_while_reintegrating_take_detections_first_too() -> None:
    scheduler = FrameScheduler(window_size=10, detection_threshold=THRESHOLD)
    scheduler.set_connected(False)
    scheduler.add_frame(ImageFrame(1, 1.0, b"image", 0.4))  # banked
    scheduler.set_connected(True)
    for frame_id, priority in ((2, 0.1), (3, 0.9), (4, 0.2)):
        scheduler.add_frame(ImageFrame(frame_id, float(frame_id), b"image", priority))
    # Two live turns, then one banked: the detection leads the live turns.
    assert drained(scheduler) == [3, 2, 1, 4]


def test_a_new_query_changes_which_waiting_live_frames_are_detections() -> None:
    scheduler = scheduler_with([0.1, 0.9, 0.2], detection_threshold=THRESHOLD)
    scheduler.reprioritize({2: 0.3, 3: 0.85})
    assert scheduler.live_order(10) == [3, 1, 2]


def test_an_outage_still_moves_the_oldest_live_frame_to_the_bank() -> None:
    now = [0.0]
    scheduler = FrameScheduler(
        window_size=4, migration_interval=1.0, clock=lambda: now[0], detection_threshold=THRESHOLD
    )
    for frame_id, priority in ((1, 0.1), (2, 0.9)):
        scheduler.add_frame(ImageFrame(frame_id, float(frame_id), b"image", priority))
    scheduler.set_connected(False)
    now[0] = 1.5
    assert scheduler.migrate_live_frame().frame_id == 1


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), True, "0.8"])
def test_a_threshold_that_is_not_a_finite_number_raises(threshold) -> None:
    with pytest.raises(ValueError, match="Detection threshold"):
        FrameScheduler(detection_threshold=threshold)


def by_encounter(frames: list[tuple[int, float, float]]) -> FrameScheduler:
    """A connected scheduler with the bank's encounter order, of (id, capture time, priority)."""
    import functools

    from tagurit.tagging.order import next_frame

    scheduler = FrameScheduler(
        window_size=len(frames) + 4,
        detection_threshold=THRESHOLD,
        bank_order=functools.partial(next_frame, threshold=THRESHOLD),
    )
    for frame_id, captured, priority in frames:
        scheduler.add_frame(ImageFrame(frame_id, captured, b"image", priority))
    return scheduler


# Two sightings a long way apart, each seen on several frames, with empty frames between.
TWO_SIGHTINGS = [
    (1, 0.0, 0.1),
    (2, 1.0, 0.90),
    (3, 2.0, 0.95),
    (4, 3.0, 0.85),
    (5, 20.0, 0.2),
    (6, 30.0, 0.82),
    (7, 31.0, 0.91),
    (8, 32.0, 0.3),
]


def test_with_the_banks_order_each_encounter_sends_one_frame_before_any_sends_a_second() -> None:
    scheduler = by_encounter(TWO_SIGHTINGS)
    # First pass: the newer sighting's best frame, then the older one's. Later passes take
    # their next best. Only then the frames below the threshold, in capture order.
    expected = [7, 3, 6, 2, 4, 1, 5, 8]
    assert scheduler.live_order(10) == expected
    assert scheduler.live_order(3) == expected[:3]
    assert scheduler.live_count() == len(TWO_SIGHTINGS)  # the preview takes nothing
    assert drained(scheduler) == expected


def test_a_frame_already_sent_counts_towards_its_encounter() -> None:
    scheduler = by_encounter(TWO_SIGHTINGS[:4])
    assert scheduler.reserve_next_frame().frame_id == 3  # the first sighting's best
    scheduler.acknowledge_frame(3)
    for frame_id, captured, priority in TWO_SIGHTINGS[4:]:
        scheduler.add_frame(ImageFrame(frame_id, captured, b"image", priority))
    # The second sighting has sent nothing yet, so it goes first. Then both have sent one
    # frame and the newer one wins the tie, before the first sighting's repeats.
    assert drained(scheduler) == [7, 6, 2, 4, 1, 5, 8]


def test_the_banks_order_is_not_asked_when_no_live_detection_waits() -> None:
    def never(timestamps, priorities, sent):
        raise AssertionError("there is no detection to choose between")

    scheduler = FrameScheduler(window_size=8, detection_threshold=THRESHOLD, bank_order=never)
    for frame_id, priority in ((1, 0.1), (2, 0.5)):
        scheduler.add_frame(ImageFrame(frame_id, float(frame_id), b"image", priority))
    assert scheduler.live_order(5) == [1, 2]
    assert drained(scheduler) == [1, 2]
