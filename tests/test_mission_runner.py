"""Tests for the runner's tagging wrapper and the link group; the full run is checked end to end."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from tagurit.mission.catalogue import Mission, MissionFrame, _sightings
from tagurit.mission.debrief import RunRecord
from tagurit.mission.link import Link, LinkRelay, LinkState
from tagurit.mission.runner import Recorder
from tagurit.protocol import ImageFrame


class FakeTagger:
    """Scores frame N with the Nth priority given and remembers the query it was set to."""

    detection = 0.8

    def __init__(self, priorities: list[float]) -> None:
        self._priorities = iter(priorities)
        self.targets: tuple[str, ...] = ()

    def score(self, image_bytes: bytes, remember: bool = False) -> SimpleNamespace:
        assert remember
        tiles = (
            SimpleNamespace(left=0, top=0, size=100),
            SimpleNamespace(left=100, top=50, size=100),
        )
        return SimpleNamespace(
            priority=next(self._priorities), tiles=tiles, tile_scores=(0.1, 0.7), kept="kept"
        )

    def set_targets(self, phrases: tuple[str, ...]) -> None:
        self.targets = tuple(phrases)

    def rescore(self, frames: list[ImageFrame]) -> dict[int, float]:
        return {frame.frame_id: 0.25 for frame in frames}


def flown() -> Mission:
    labels = {2: {"person"}, 3: {"car"}}
    frames = tuple(
        MissionFrame(n, f"f{n}.jpg", (n - 1) * 0.5, frozenset(labels.get(n, ()))) for n in (1, 2, 3)
    )
    return Mission("m", "M", Path("."), Path("b"), frames, _sightings(frames))


def test_the_recorder_writes_down_what_each_frame_scored_under_which_query() -> None:
    run = RunRecord("r", "now", "m", "manual", 0, False, ("a person",), 0.8)
    recorder = Recorder(FakeTagger([0.5, 0.9, 0.85, 0.99]), run, flown(), size=(400, 200))

    first = recorder.tag(1, 100.0, b"one")
    assert (first.frame_id, first.priority, first.kept) == (1, 0.5, "kept")
    recorder.tag(2, 100.5, b"two")
    record = run.frames[2]
    assert (record.t_s, record.detection, record.truth, record.queried) == (
        0.5,
        True,
        ("person",),
        ("person",),
    )
    assert record.positive and record.known
    assert record.tile == (0.25, 0.25, 0.25, 0.5)  # the best tile, in fractions of 400 x 200
    assert list(recorder.detections) == [0.5] and recorder.latest == 2

    recorder.set_targets(("a car", "something odd"))
    assert recorder.active == ("a car", "something odd") and recorder.classes == ("car",)
    recorder.tag(3, 101.0, b"three")
    assert run.frames[3].positive and run.frames[3].queried == ("car",)

    # Rescoring changes the priority shown, never whether a frame counted as a detection.
    recorder.rescore([first, ImageFrame(2, 100.5, b"two", 0.9)])
    assert run.frames[2].priority == 0.25 and run.frames[2].detection is True

    recorder.close()
    recorder.tag(1, 102.0, b"late")  # a frame still being tagged when the run stopped
    assert run.frames[1].priority == 0.25


def test_free_text_queries_leave_frames_without_ground_truth() -> None:
    run = RunRecord("r", "now", "m", "manual", 0, False, ("a red jacket",), 0.8)
    recorder = Recorder(FakeTagger([0.9]), run, flown(), size=(400, 200))
    recorder.tag(2, 1.0, b"x")
    assert run.frames[2].known is False and run.frames[2].positive is False


def test_relays_of_one_link_change_state_together() -> None:
    async def scenario() -> None:
        link = Link(LinkRelay("127.0.0.1", 9), LinkRelay("127.0.0.1", 9))
        await link.start()
        link.set_state(LinkState(up=False, rate_kbps=300))
        assert all(relay.state == LinkState(False, 300) for relay in link.relays)
        assert link.state == LinkState(False, 300) and len(link.history) == 2
        assert link.bytes_up == 0 and link.bytes_down == 0
        await link.close()

    asyncio.run(scenario())
    with pytest.raises(ValueError):
        Link()


def test_a_saved_run_reads_back_into_the_same_debrief(tmp_path: Path) -> None:
    from tagurit.mission import debrief
    from tagurit.mission.debrief import QueryRecord
    from tagurit.mission.runner import Flight, _save, load_record

    mission = flown()
    run = RunRecord("r", "2026-11-26T10:00:00", "m", "random", 3, True, ("a person",), 0.8)
    recorder = Recorder(FakeTagger([0.5, 0.9, 0.85]), run, mission, size=(400, 200))
    for number in (1, 2, 3):
        recorder.tag(number, 100.0 + number, b"x")
    run.frames[2].delivered_s, run.frames[2].sent_from, run.frames[2].bytes = 4.5, "bank", 900
    run.deliveries.append(2)
    run.queries = [QueryRecord(0, ("a person",), 0.0, 0.0, 1), QueryRecord(1, ("a car",), 2.0)]
    run.points = [{"t_s": 0.0, "bank": 0}]
    run.link = [(0.0, True, None), (1.0, False, None), (3.0, True, 500.0)]
    run.frames_captured, run.bytes_sent, run.duration_s, run.ended = 3, 950, 6.0, "completed"
    run.encoder, run.encoder_name = "hardware", "h264 hardware QP 29"
    run.vitals = {"samples": 4, "power_w_mean": 14.5, "gpu_percent_mean": None}
    # What tagging cost is kept per frame: its time, and the size of the image held.
    assert all(frame.tag_ms is not None and frame.tag_ms >= 0 for frame in run.frames.values())
    assert [frame.stored_bytes for frame in run.frames.values()] == [1, 1, 1]
    run.frames[3].tag_ms = 365.4
    flight = Flight(run, mission, None, recorder, 0.0, 0)
    flight.debrief = debrief.build(run, mission)
    _save(tmp_path, flight)

    again = load_record(tmp_path)
    assert again == run
    assert debrief.build(again, mission) == flight.debrief


def test_the_live_queue_head_follows_the_clients_events(tmp_path: Path) -> None:
    import time

    from tagurit.mission import profiles
    from tagurit.mission.query import QueryOperator, QueryScout
    from tagurit.mission.runner import Flight, MissionRunner

    frames = tuple(MissionFrame(n, f"f{n}.jpg", (n - 1) * 0.5, frozenset()) for n in range(1, 10))
    mission = Mission("m", "M", Path("."), Path("b"), frames, ())
    run = RunRecord("r", "now", "m", "manual", 0, False, ("a person",), 0.8)
    recorder = Recorder(FakeTagger([0.5] * 9), run, mission, size=(400, 200))
    for number in range(1, 10):
        recorder.tag(number, 100.0, b"x")
    scheduler = SimpleNamespace(
        state=SimpleNamespace(value="DISCONNECTED"),
        live_count=lambda: 4,
        stored_count=lambda: 2,
        inflight_count=lambda: 0,
        window_size=2,
        stored_order=lambda limit: [9, 2][:limit],
        live_order=lambda limit: [7, 5, 6, 8][:limit],
    )

    async def scenario() -> dict:
        link = Link(LinkRelay("127.0.0.1", 9))
        runner = MissionRunner(
            {"m": mission},
            link,
            QueryScout("127.0.0.1", 1),
            QueryOperator("127.0.0.1", 1),
            tmp_path,
            load=lambda bundle: None,
        )
        flight = Flight(run, mission, profiles.Manual(), recorder, time.monotonic(), 0)
        runner._flight = flight
        events = [("ARRIVE", f"Frame {n} -> live") for n in (3, 1, 2, 4, 5, 6, 7, 8)]
        events += [
            ("ARRIVE", "Frame 9 -> bank"),
            ("SUBMIT", "Frame 1 from live | h264 | JPEG=9B wire=700B | inflight=1/2"),
            ("ACK", "Frame 1 received and retained by server | submit-to-receipt=12ms"),
            ("MIGRATE", "Frame 2 live -> bank | priority=0.50"),
            ("RESEND", "Frame 3 from live | h264 | JPEG=9B wire=710B | inflight=1/2"),
        ]
        for event, detail in events:
            runner._report(flight, event, detail, scheduler)
        before = runner.state()
        run.frames[9].priority = 0.9  # as a query change would rescore it
        rescored = runner.state()
        runner._report(flight, "LINK", "Connection unavailable: timed out", scheduler)
        return before, rescored, runner.state()

    state, rescored, lost = asyncio.run(scenario())
    # Frame 1 was delivered, 2 moved to the bank and 3 is in flight, which leaves 4 to 8 by the
    # events. The scheduler has already picked frame 4 for sending, and it is the scheduler
    # that says what comes next: here a detection, frame 7, ahead of the older frames.
    # Frame 3, picked from the live queue and awaiting its receipt, stays at the head.
    assert [item["id"] for item in state["live_head"]] == [3, 7, 5, 6, 8]
    assert [item["sending"] for item in state["live_head"]] == [True, False, False, False, False]
    assert [item["in_flight"] for item in state["live_head"]][:2] == [True, False]
    # Once its connection is lost it is held to be sent again, and is no longer being sent.
    assert (lost["live_head"][0]["id"], lost["live_head"][0]["sending"]) == (3, False)
    assert lost["live_head"][0]["in_flight"] is True
    assert set(state["live_head"][0]) == set(state["bank_head"][0])
    assert [item["id"] for item in state["bank_head"]] == [9, 2]
    assert state["queues"]["live"] == 4 and state["delivered"][0]["id"] == 1
    # Frames 2 and 9 are in the bank, both below the threshold of 0.8 until 9 is rescored.
    assert state["queues"]["bank_flagged"] == 0
    assert rescored["queues"]["bank_flagged"] == 1
    assert run.frames[3].bytes == 710 and run.frames[1].sent_from == "live"


def make_runner(tmp_path: Path, hardware: bool, speed: float = 1.0, load=None):
    """A runner over one tiny mission on disk, with a fake tagger and no cloudlet."""
    import json

    import cv2
    import numpy as np

    from tagurit.mission import catalogue
    from tagurit.mission.query import QueryOperator, QueryScout
    from tagurit.mission.runner import MissionRunner

    folder = tmp_path / "missions" / "field"
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / "f0.jpg"), np.zeros((90, 160, 3), dtype=np.uint8))
    (folder / "frames.csv").write_text("file,target,timestamp\nf0.jpg,0,0.0\n")
    (folder / "mission.json").write_text(json.dumps({"name": "A field", "bundle": "b"}))
    tagger = FakeTagger([0.5])
    tagger.reset = lambda: None
    return MissionRunner(
        catalogue.discover(tmp_path / "missions"),
        Link(LinkRelay("127.0.0.1", 9)),
        QueryScout("127.0.0.1", 1),
        QueryOperator("127.0.0.1", 1),
        tmp_path / "runs",
        load=load or (lambda bundle: tagger),
        hardware=hardware,
        speed=speed,
    )


def test_the_encoders_on_offer_depend_on_the_hardware_probe(tmp_path: Path) -> None:
    async def scenario() -> None:
        laptop = make_runner(tmp_path / "a", hardware=False)
        assert [(e["id"], e["available"]) for e in laptop.encoders] == [
            ("hardware", False),
            ("software", True),
        ]
        assert laptop.default_encoder == "software"
        jetson = make_runner(tmp_path / "b", hardware=True)
        assert all(entry["available"] for entry in jetson.encoders)
        assert jetson.default_encoder == "hardware"

        # An encoder that cannot be used here is refused before anything is loaded or started.
        for encoder, message in (("hardware", "not available"), ("turbo", "unknown encoder")):
            with pytest.raises(ValueError, match=message):
                await laptop.fly("field", "manual", 0, ["a person"], False, encoder=encoder)
        assert laptop.run_id is None and not (tmp_path / "a" / "runs").exists()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("hardware", "asked", "flown"),
    [
        (False, None, "software"),
        (True, None, "hardware"),
        (True, "software", "software"),
    ],
)
def test_a_flight_uses_the_chosen_encoder_and_records_what_the_client_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hardware: bool, asked: str | None, flown: str
) -> None:
    from tagurit.mission import runner as runner_module

    passed: dict = {}
    scheduler = SimpleNamespace(
        state=SimpleNamespace(value="CONNECTED"),
        live_count=lambda: 0,
        stored_count=lambda: 0,
        inflight_count=lambda: 0,
        pending_count=lambda: 0,
        window_size=2,
        stored_order=lambda limit: [],
        live_order=lambda limit: [],
    )

    async def fake_run(images, tagger, report, **options):
        passed.update(options)
        # The client reports the backend and quality it really selected when it starts.
        report("ENCODER", f"h264 {options['encoder']} test setting", scheduler)
        await asyncio.sleep(0.05)

    monkeypatch.setattr(runner_module.orchestrator, "run", fake_run)

    async def scenario() -> tuple[dict, dict, dict]:
        runner = make_runner(tmp_path, hardware)
        run_id = await runner.fly("field", "manual", 0, ["a person"], True, encoder=asked)
        await asyncio.sleep(0.01)
        flying = runner.state()["config"]
        await runner._flight.task
        return flying, runner.debrief["run"], runner_module.load_record(tmp_path / "runs" / run_id)

    flying, summary, saved = asyncio.run(scenario())
    assert passed["encoder"] == flown and passed["adaptive_window"] is True
    named = f"h264 {flown} test setting"
    assert (flying["encoder"], flying["encoder_name"]) == (flown, named)
    assert (summary["encoder"], summary["encoder_name"]) == (flown, named)
    assert (saved.encoder, saved.encoder_name) == (flown, named)


def test_a_bundle_asked_for_twice_at_once_is_loaded_once(tmp_path: Path) -> None:
    import time

    loads: list[Path] = []

    def slow_load(bundle: Path) -> object:
        loads.append(bundle)
        time.sleep(0.05)
        return object()

    async def scenario() -> None:
        runner = make_runner(tmp_path, hardware=False, load=slow_load)
        first, second = await asyncio.gather(runner.tagger(Path("b")), runner.tagger(Path("b")))
        assert first is second and loads == [Path("b")]

    asyncio.run(scenario())


def test_the_next_run_is_prepared_only_after_the_frame_still_being_scored(tmp_path: Path) -> None:
    import threading

    order: list[str] = []
    scoring, release = threading.Event(), threading.Event()

    class SlowTagger(FakeTagger):
        def score(self, image_bytes: bytes, remember: bool = False) -> SimpleNamespace:
            scoring.set()
            release.wait(2)
            order.append("scored")
            return super().score(image_bytes, remember)

        def reset(self) -> None:
            order.append("reset")

    async def scenario() -> None:
        runner = make_runner(tmp_path, hardware=False)
        tagger = SlowTagger([0.5])
        run = RunRecord("r", "now", "m", "manual", 0, False, ("a person",), 0.8)
        recorder = Recorder(tagger, run, flown(), (400, 200), runner._tagging)
        old = asyncio.create_task(asyncio.to_thread(recorder.tag, 1, 0.0, b"jpeg"))
        await asyncio.to_thread(scoring.wait, 2)
        prepare = asyncio.create_task(asyncio.to_thread(runner._prepare, tagger, ("a car",)))
        await asyncio.sleep(0.05)
        assert order == []  # the stopped run's frame is still being scored; nothing is reset yet
        release.set()
        await asyncio.gather(old, prepare)

    asyncio.run(scenario())
    assert order == ["scored", "reset"]


def test_a_link_profile_is_planned_in_mission_seconds_at_any_speed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tagurit.mission import runner as runner_module

    horizons: list[float] = []
    make = runner_module.profiles.make

    def spy(profile: str, seed: int, horizon: float):
        horizons.append(horizon)
        return make(profile, seed, horizon)

    async def fake_run(images, tagger, report, **options):
        await asyncio.sleep(0)

    monkeypatch.setattr(runner_module.profiles, "make", spy)
    monkeypatch.setattr(runner_module.orchestrator, "run", fake_run)

    async def scenario() -> float:
        runner = make_runner(tmp_path, hardware=False, speed=4.0)
        await runner.fly("field", "random", 1, ["a person"], True)
        await runner._flight.task
        return runner.missions["field"].duration_s

    duration = asyncio.run(scenario())
    assert len(horizons) == 1 and duration <= horizons[0] <= duration + 1.0


def test_a_run_that_dies_says_so_and_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tagurit.mission import runner as runner_module

    async def broken_run(images, tagger, report, **options):
        raise ValueError("Could not decode image frame")

    monkeypatch.setattr(runner_module.orchestrator, "run", broken_run)
    monkeypatch.setattr(runner_module.traceback, "print_exc", lambda: None)

    async def scenario() -> tuple[dict, dict, str]:
        runner = make_runner(tmp_path, hardware=False)
        run_id = await runner.fly("field", "manual", 0, ["a person"], True)
        await runner._flight.task
        return runner.state(), runner.debrief["run"], run_id

    state, summary, run_id = asyncio.run(scenario())
    assert state["phase"] == "ended" and "Could not decode" in state["error"]
    assert summary["ended"] == "failed" and summary["error"] == state["error"]
    saved = runner_module.load_record(tmp_path / "runs" / run_id)
    assert saved.ended == "failed" and saved.error == state["error"]


def test_the_transmission_status_follows_the_clients_events(tmp_path: Path) -> None:
    from tagurit.mission import runner as runner_module
    from tagurit.mission.runner import Flight

    runner = make_runner(tmp_path, hardware=False)
    run = RunRecord("r", "now", "m", "manual", 0, True, ("a person",), 0.8)
    flight = Flight(run, flown(), None, None, 0.0, 0)
    now = 0.0
    runner._clock = lambda _flight: now
    scheduler = SimpleNamespace()

    def tell(event: str, detail: str) -> str:
        runner._report(flight, event, detail, scheduler)
        return runner._transmission(flight, now)["status"]

    assert tell("CONNECT", "Attempt 1") == "connecting"
    assert tell("LINK", "Gabriel ready | client window=4") == "idle"
    assert (
        tell("SUBMIT", "Frame 1 from live | h264 | JPEG=9B wire=700B | inflight=1/4") == "sending"
    )
    now = 0.3
    assert (
        tell("ACK", "Frame 1 received and retained by server | submit-to-receipt=300ms") == "idle"
    )

    # A receipt that does not come: first overdue, then the connection is given up and retried.
    assert (
        tell("SUBMIT", "Frame 2 from live | h264 | JPEG=9B wire=700B | inflight=1/4") == "sending"
    )
    now = 0.3 + runner_module.AWAITING_SECONDS
    status = runner._transmission(flight, now)
    assert status["status"] == "waiting" and status["waiting_s"] == runner_module.AWAITING_SECONDS
    now = 10.5
    assert tell("LINK", "Connection unavailable: No matching receipt for frame 2") == "lost"
    assert tell("RETRY", "Next connection attempt in 2s") == "lost"
    assert tell("CONNECT", "Attempt 2") == "retrying"
    assert runner._transmission(flight, now)["unacknowledged"] == 0

    now = 13.0
    assert tell("LINK", "Gabriel ready | client window=2") == "idle"
    assert (
        tell("RESEND", "Frame 2 from live | h264 | JPEG=9B wire=700B | inflight=1/2") == "resending"
    )
    status = runner._transmission(flight, now)
    assert (status["resending"], status["resent"], status["attempt"]) == (1, 1, 2)
    now = 13.2
    tell("ACK", "Frame 2 received and retained by server | submit-to-receipt=13000ms")
    now = 13.0 + runner_module.RESENDING_SECONDS
    assert runner._transmission(flight, now)["status"] == "idle"


def test_a_run_ends_at_the_missions_last_frame_and_leaves_the_rest_on_the_scout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tagurit.mission import runner as runner_module

    scheduler = SimpleNamespace(
        state=SimpleNamespace(value="DISCONNECTED"),
        live_count=lambda: 0,
        stored_count=lambda: 1,
        inflight_count=lambda: 0,
        pending_count=lambda: 1,
        window_size=2,
        stored_order=lambda limit: [1],
        live_order=lambda limit: [],
    )

    async def never_delivers(images, tagger, report, **options):
        number = 0
        async for image in images:
            number += 1
            await asyncio.to_thread(tagger.tag, number, 0.0, image)
            report("ARRIVE", f"Frame {number} -> bank", scheduler)
        await asyncio.sleep(3600)  # the client would go on trying to send for ever

    monkeypatch.setattr(runner_module.orchestrator, "run", never_delivers)

    async def scenario() -> tuple[dict, dict]:
        runner = make_runner(tmp_path, hardware=False)
        await runner.start()
        try:
            await runner.fly("field", "manual", 0, ["a person"], True)
            flight = runner._flight
            await asyncio.wait_for(asyncio.shield(flight.task), 5.0)
            # A receipt that arrives after the end was not in time.
            runner._report(flight, "ACK", "Frame 1 received and retained by server", scheduler)
            return runner.state(), runner.debrief
        finally:
            await runner.close()

    state, built = asyncio.run(scenario())
    assert state["phase"] == "ended" and built["run"]["ended"] == "completed"
    headline = built["headline"]
    assert (headline["frames_tagged"], headline["frames_delivered"]) == (1, 0)
    assert headline["frames_stranded"] == 1


def test_a_run_begun_in_the_second_another_began_gets_its_own_folder(tmp_path: Path) -> None:
    from tagurit.mission.runner import _free_id

    assert _free_id(tmp_path, "20261130-120000") == "20261130-120000"
    (tmp_path / "20261130-120000").mkdir()
    assert _free_id(tmp_path, "20261130-120000") == "20261130-120000-2"
    (tmp_path / "20261130-120000-2").mkdir()
    assert _free_id(tmp_path, "20261130-120000") == "20261130-120000-3"


def test_the_link_stays_open_once_the_run_is_over(tmp_path: Path) -> None:
    from tagurit.mission.link import LinkState

    async def scenario() -> tuple[bool, list]:
        runner = make_runner(tmp_path, hardware=False)
        await runner.start()
        try:
            await runner.fly("field", "manual", 0, ["a person"], True)
            flight = runner._flight
            await asyncio.wait_for(asyncio.shield(flight.task), 5.0)
            history = list(flight.run.link)
            # A tick that lands after the end must not put the profile's link back.
            flight.plan.state_at = lambda now: LinkState(up=False)
            runner._apply_link(flight, 99.0)
            return runner.link.state.up, [history, list(flight.run.link)]
        finally:
            await runner.close()

    up, (before, after) = asyncio.run(scenario())
    assert up is True and before == after


@pytest.mark.parametrize(
    ("profile", "cap", "expected"),
    [
        ("steady", 2500.0, 2500.0),  # the cap applies while the profile has the link up
        ("low", 5000.0, 1000.0),  # the profile's own cap is the tighter one
        ("low", 500.0, 500.0),
    ],
)
def test_any_profile_takes_a_rate_cap_set_by_hand_but_only_manual_is_cut_by_hand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str, cap: float, expected: float
) -> None:
    from tagurit.mission import runner as runner_module

    async def idles(images, tagger, report, **options):
        await asyncio.sleep(3600)

    monkeypatch.setattr(runner_module.orchestrator, "run", idles)

    async def scenario() -> tuple[float | None, float | None, float | None, str]:
        runner = make_runner(tmp_path, hardware=False)
        await runner.start()
        try:
            await runner.fly("field", profile, 0, ["a person"], True)
            runner.set_link("rate", cap)
            capped = runner.link.state.rate_kbps
            chosen = runner.state()["link"]["cap_kbps"]
            with pytest.raises(ValueError, match="cuts and restores the link itself"):
                runner.set_link("down")
            runner.set_link("rate", None)
            return capped, chosen, runner.link.state.rate_kbps, runner.state()["link"]["manual"]
        finally:
            await runner.close()

    capped, chosen, cleared, manual = asyncio.run(scenario())
    assert (capped, chosen, manual) == (expected, cap, False)
    assert cleared == (1000.0 if profile == "low" else None)


def test_a_bank_cap_reaches_the_client_and_evictions_are_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tagurit.mission import runner as runner_module

    passed: dict = {}
    scheduler = SimpleNamespace(
        state=SimpleNamespace(value="DISCONNECTED"),
        live_count=lambda: 0,
        stored_count=lambda: 0,
        inflight_count=lambda: 0,
        pending_count=lambda: 0,
        window_size=2,
        stored_order=lambda limit: [],
        live_order=lambda limit: [],
    )

    async def evicting_run(images, tagger, report, **options):
        passed.update(options)
        async for image in images:
            await asyncio.to_thread(tagger.tag, 1, 0.0, image)
            report("ARRIVE", "Frame 1 -> bank", scheduler)
            report("EVICT", "Frame 1 dropped by bank capacity 5 | priority=0.50", scheduler)
        await asyncio.sleep(3600)

    monkeypatch.setattr(runner_module.orchestrator, "run", evicting_run)

    async def scenario() -> tuple[dict, dict, str]:
        runner = make_runner(tmp_path, hardware=False)
        for bad in (0, -1, 2.5, True):
            with pytest.raises(ValueError, match="bank cap"):
                await runner.fly("field", "manual", 0, ["a person"], True, bank_cap=bad)
        await runner.start()
        try:
            run_id = await runner.fly("field", "manual", 0, ["a person"], True, bank_cap=5)
            flight = runner._flight
            await asyncio.sleep(0.2)
            flying = runner.state()
            await asyncio.wait_for(asyncio.shield(flight.task), 5.0)
            return flying, runner.debrief, run_id
        finally:
            await runner.close()

    flying, built, run_id = asyncio.run(scenario())
    assert passed["bank_capacity"] == 5
    assert flying["config"]["bank_cap"] == 5 and flying["queues"]["bank_cap"] == 5
    assert flying["traffic"]["frames_evicted"] == 1
    headline = built["headline"]
    assert (headline["frames_evicted"], headline["frames_stranded"]) == (1, 0)
    assert built["run"]["bank_cap"] == 5
    saved = runner_module.load_record(tmp_path / "runs" / run_id)
    assert saved.bank_cap == 5 and saved.frames[1].evicted_s is not None
