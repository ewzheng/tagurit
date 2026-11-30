"""Tests for the capture-order baseline the debrief compares a run with."""

from __future__ import annotations

import pytest

from tagurit.mission.baseline import capture_order


def test_a_link_that_keeps_up_delivers_every_frame_in_its_own_slot() -> None:
    captured = [0.0, 1.0, 2.0, 3.0]
    slots = [0.2, 1.2, 2.2, 3.2]
    assert capture_order(captured, slots) == slots


def test_after_an_outage_the_oldest_frames_leave_first_and_the_rest_are_left() -> None:
    captured = [float(second) for second in range(10)]
    # Three frames while connected, nothing for five seconds, then five slots.
    slots = [0.5, 1.5, 2.5, 8.1, 8.2, 8.3, 8.4, 9.5]
    arrivals = capture_order(captured, slots)
    assert arrivals == [0.5, 1.5, 2.5, 8.1, 8.2, 8.3, 8.4, 9.5, None, None]


def test_a_slot_carries_only_a_frame_captured_by_then() -> None:
    assert capture_order([5.0, 6.0], [1.0, 5.5]) == [5.5, None]


def test_a_full_baseline_drops_what_is_captured_while_it_is_full() -> None:
    captured = [float(second) for second in range(10)]
    slots = [0.5, 1.5, 2.5, 8.1, 8.2, 8.3, 8.4, 9.5]
    # Frames 3 and 4 fill the two places; 5 to 8 arrive at a full queue and are dropped.
    arrivals = capture_order(captured, slots, capacity=2)
    assert arrivals == [0.5, 1.5, 2.5, 8.1, 8.2, None, None, None, None, 9.5]


def test_frames_and_slots_may_come_in_any_order() -> None:
    assert capture_order([2.0, 0.0, 1.0], [9.0, 7.0, 8.0]) == [9.0, 7.0, 8.0]


def test_no_slots_deliver_nothing_and_no_frames_use_none() -> None:
    assert capture_order([0.0, 1.0], []) == [None, None]
    assert capture_order([], [1.0, 2.0]) == []


def test_a_capacity_below_one_raises() -> None:
    with pytest.raises(ValueError, match="capacity"):
        capture_order([0.0], [1.0], capacity=0)
