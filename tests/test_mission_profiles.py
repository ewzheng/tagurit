"""Tests for the link profiles: seeded schedules repeat, and the malicious one reacts."""

from __future__ import annotations

import pytest

from tagurit.mission import profiles
from tagurit.mission.link import LinkState
from tagurit.mission.profiles import DOWN, UP, Malicious, Manual, Scheduled


def test_every_listed_profile_can_be_made() -> None:
    for info in profiles.CATALOGUE:
        plan = profiles.make(info.id, seed=1, horizon=300.0)
        assert plan.state_at(0.0).up
        assert isinstance(plan, Manual) == info.manual
    with pytest.raises(ValueError):
        profiles.make("sunspots", 1, 300.0)


def test_a_scheduled_link_follows_its_changes() -> None:
    plan = Scheduled([(10.0, DOWN), (25.0, LinkState(rate_kbps=500.0)), (40.0, UP)])
    assert plan.state_at(9.9) == UP
    assert plan.state_at(10.0) == DOWN
    assert plan.state_at(30.0) == LinkState(rate_kbps=500.0)
    assert plan.state_at(999.0) == UP
    with pytest.raises(ValueError):
        Scheduled([(10.0, DOWN), (10.0, UP)])


@pytest.mark.parametrize("profile", ["random", "weibull"])
def test_a_seed_repeats_its_schedule_and_another_seed_differs(profile: str) -> None:
    first = profiles.make(profile, 7, 600.0)
    again = profiles.make(profile, 7, 600.0)
    other = profiles.make(profile, 8, 600.0)
    assert first.changes == again.changes
    assert first.changes != other.changes
    states = [state for _, state in first.changes]
    assert any(not state.up for state in states) and states[-1] == UP
    spells = [b - a for (a, _), (b, _) in zip(first.changes, first.changes[1:], strict=False)]
    assert min(spells) >= profiles.SHORTEST_SPELL
    assert first.changes[-1][0] >= 600.0  # the plan covers the whole horizon


def test_the_weibull_profile_only_cuts_and_the_random_one_also_caps() -> None:
    weibull = profiles.make("weibull", 3, 5000.0)
    assert all(state in (UP, DOWN) for _, state in weibull.changes)
    random_plan = profiles.make("random", 3, 5000.0)
    assert any(state.up and state.rate_kbps for _, state in random_plan.changes)


def test_the_low_bandwidth_profile_is_always_up_and_capped() -> None:
    plan = profiles.make("low", 0, 100.0)
    assert (
        plan.state_at(0.0)
        == plan.state_at(99.0)
        == LinkState(rate_kbps=profiles.LOW_BANDWIDTH_KBPS)
    )


def test_the_malicious_link_cuts_on_a_detection_and_gives_a_window_back() -> None:
    plan = Malicious(seed=5)
    assert plan.state_at(50.0) == UP
    plan.detection(60.0)
    assert plan.state_at(60.0) == DOWN
    low, high = profiles.MALICIOUS_OUTAGE
    assert plan.state_at(60.0 + low - 0.1) == DOWN
    assert plan.state_at(60.0 + high) == UP  # the window
    # Nothing was tagged meanwhile, so the link stays up after the window too.
    assert plan.state_at(60.0 + high + profiles.MALICIOUS_WINDOW[1] + 1) == UP


def test_a_detection_during_the_outage_costs_the_next_window() -> None:
    plan = Malicious(seed=5)
    plan.detection(10.0)
    plan.detection(15.0)  # still in view while the link is down
    end_of_window = 10.0 + profiles.MALICIOUS_OUTAGE[1] + profiles.MALICIOUS_WINDOW[1]
    assert plan.state_at(end_of_window + 0.5) == DOWN  # cut again as the window closed


def test_the_malicious_link_repeats_for_a_seed() -> None:
    def trace(seed: int) -> list[bool]:
        plan = Malicious(seed)
        for at in (5.0, 80.0, 81.0, 200.0):
            plan.state_at(at)
            plan.detection(at)
        return [plan.state_at(t / 2).up for t in range(400, 700)]

    assert trace(1) == trace(1)
    assert trace(1) != trace(2)


def test_the_manual_link_does_what_the_operator_says() -> None:
    plan = Manual()
    plan.set("rate", 300)
    plan.set("down")
    assert plan.state_at(1.0) == LinkState(up=False, rate_kbps=300.0)
    plan.set("up")
    assert plan.state_at(2.0) == LinkState(rate_kbps=300.0)
    plan.set("rate", None)
    assert plan.state_at(3.0) == UP
    with pytest.raises(ValueError):
        plan.set("sideways")
    # Any positive cap is accepted, whatever buttons the page happens to offer.
    for kbps in (0.5, 500, 12345.6):
        plan.set("rate", kbps)
        assert plan.state_at(4.0) == LinkState(rate_kbps=float(kbps))
    for kbps in (0, -300):
        with pytest.raises(ValueError):
            plan.set("rate", kbps)
    assert plan.state_at(5.0) == LinkState(rate_kbps=12345.6)  # a refused cap changes nothing
