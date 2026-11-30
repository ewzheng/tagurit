"""Tests for the debrief arithmetic on a small hand-made run."""

from __future__ import annotations

from pathlib import Path

import pytest

from tagurit.mission import debrief
from tagurit.mission.catalogue import Mission, MissionFrame, _sightings
from tagurit.mission.debrief import FrameRecord, QueryRecord, RunRecord


def mission() -> Mission:
    """Twenty frames a second apart: a person on 3-5, a car on 8-9, a person on 15-16."""
    labels = {3: {"person"}, 4: {"person"}, 5: {"person"}, 8: {"car"}, 9: {"car"}}
    labels.update({15: {"person"}, 16: {"person"}})
    frames = tuple(
        MissionFrame(number, f"f{number}.jpg", float(number - 1), frozenset(labels.get(number, ())))
        for number in range(1, 21)
    )
    return Mission("m", "M", Path("."), Path("bundle"), frames, _sightings(frames))


def run_of(flown: Mission, switch_at: int | None = None) -> RunRecord:
    """
    Every frame tagged under "a person", or under "a car" from frame ``switch_at`` on.

    Detections: frames 3 and 4 (first person), 7 (an empty frame), 9 (the car), and nothing
    on the second person. Delivered: frames 1, 4, 9 and 16, in that order.
    """
    run = RunRecord("r1", "2026-11-26T10:00:00", "m", "manual", 7, False, ("a person",), 0.8)
    for frame in flown.frames:
        car = switch_at is not None and frame.number >= switch_at
        queried = ("car",) if car else ("person",)
        run.frames[frame.number] = FrameRecord(
            id=frame.number,
            t_s=frame.t,
            priority=0.9 if frame.number in (3, 4, 7, 9) else 0.5,
            detection=frame.number in (3, 4, 7, 9),
            tile=(0.0, 0.0, 0.1, 0.1),
            truth=tuple(sorted(frame.labels)),
            queried=queried,
            known=True,
        )
    for at, number in ((1.5, 1), (30.0, 4), (31.0, 9), (33.0, 16)):
        run.frames[number].delivered_s = at
        run.frames[number].sent_from = "bank" if at > 10 else "live"
        run.frames[number].bytes = 1000
        run.deliveries.append(number)
    run.queries = [QueryRecord(0, ("a person",), 0.0, 0.0, 1)]
    run.link = [(0.0, True, None), (5.0, False, None), (25.0, True, 500.0), (40.0, True, None)]
    run.frames_captured = 20
    run.frames_stranded = 16
    run.bytes_sent = 4400
    run.duration_s = 44.0
    run.ended = "completed"
    return run


def test_a_query_names_a_class_only_exactly_after_dropping_its_article() -> None:
    classes = ("person", "duffel bag", "car")
    assert debrief.classes_for(["a person"], classes) == ("person",)
    assert debrief.classes_for(["The Duffel  Bag", "an car"], classes) == ("duffel bag", "car")
    assert debrief.classes_for(["a person in red", "people", "cars"], classes) == ()


def test_targets_follow_the_one_rule() -> None:
    flown = mission()
    rows = {row["id"]: row for row in debrief.targets(run_of(flown), flown)}
    first, car, second = rows[1], rows[2], rows[3]
    # First person: positive, detected on frame 3 (t=2), delivered through frame 4 at 30 s.
    assert (first["relevant"], first["found"], first["found_s"]) == (True, True, 2.0)
    assert (first["delivered"], first["delivered_s"], first["delay_s"]) == (True, 30.0, 28.0)
    assert first["frame_id"] == 4
    # The car was never asked for: not relevant, never "found", though a frame of it arrived.
    assert (car["relevant"], car["found"], car["delivered"]) == (False, False, True)
    # Second person: asked for, never detected, but frame 16 was delivered anyway.
    assert (second["relevant"], second["found"], second["delivered"]) == (True, False, True)
    assert debrief.target_counts(run_of(flown), flown) == {"seen": 2, "found": 1, "delivered": 2}


def test_tagging_counts_per_frame_and_per_target() -> None:
    flown = mission()
    run = run_of(flown)
    block = debrief.tagging(run, debrief.targets(run, flown))
    # Positives are the five person frames; detections are frames 3, 4, 7 and 9.
    assert block["frame"] == {
        "tp": 2,
        "fp": 2,
        "fn": 3,
        "tn": 13,
        "precision": 0.5,
        "recall": 0.4,
        "f1": pytest.approx(4 / 9),
        "accuracy": 0.75,
        "accuracy_if_all_empty": 0.75,
    }
    # Detections at t = 2, 3, 6 and 8 are all within 10 s: one encounter, and it is real.
    assert block["target"] == {
        "sightings": 2,
        "found": 1,
        "encounters": 1,
        "real": 1,
        "precision": 1.0,
        "recall": 0.5,
        "f1": pytest.approx(2 / 3),
    }


def test_a_query_change_moves_what_counts_from_then_on() -> None:
    flown = mission()
    run = run_of(flown, switch_at=7)  # "a car" from frame 7: the car is now asked for
    rows = {row["id"]: row for row in debrief.targets(run, flown)}
    assert (rows[2]["relevant"], rows[2]["found"], rows[2]["delivered"]) == (True, True, True)
    # The second person is seen under "a car", so it is no longer a target at all.
    assert rows[3]["relevant"] is False
    built = debrief.build(run, flown)
    assert built["headline"]["targets_present"] == 2
    assert built["headline"]["targets_delivered"] == 2
    block = built["tagging"]
    # Positive frames: persons 3-5 (under "a person") and cars 8-9 (under "a car").
    assert (block["frame"]["tp"], block["frame"]["fp"], block["frame"]["fn"]) == (3, 1, 2)
    assert block["target"]["sightings"] == 2 and block["target"]["found"] == 2
    assert {c["label"]: c["queried"] for c in built["classes"]} == {"person": True, "car": True}


def test_frames_tagged_under_free_text_have_no_ground_truth() -> None:
    flown = mission()
    run = run_of(flown)
    for record in run.frames.values():
        record.queried, record.known = (), False
    built = debrief.build(run, flown)
    assert built["tagging"] is None and built["headline"]["has_truth"] is False
    assert built["headline"]["targets_present"] == 0


def test_the_debrief_headline_and_tables() -> None:
    flown = mission()
    run = run_of(flown)
    built = debrief.build(run, flown)
    headline = built["headline"]
    assert headline["has_truth"] is True
    assert (headline["targets_present"], headline["targets_found"]) == (2, 1)
    # Delays: first person 30 - 2 = 28 s, second 33 - 14 = 19 s; the lower median is 19.
    assert (headline["delay_median_s"], headline["delay_worst_s"]) == (19.0, 28.0)
    assert (headline["frames_tagged"], headline["frames_delivered"]) == (20, 4)
    assert (headline["frames_stranded"], headline["bytes_sent"]) == (16, 4400)
    assert (headline["targets_stranded"], headline["targets_stranded_found"]) == (0, 0)
    assert headline["avg_kbps"] == round(4400 * 8 / 1000 / 44)
    assert headline["bytes_all_frames"] == 20_000 and headline["bytes_all_frames_estimated"]
    # Four frames of 1000 bytes arrived; the other 400 bytes sent delivered nothing.
    assert headline["bytes_delivered"] == 4000
    assert headline["bank_peak"] == 0
    run.points = [{"t_s": 10.0, "bank": 3}, {"t_s": 20.0, "bank": 12}, {"t_s": 30.0, "bank": 5}]
    assert debrief.build(run, flown)["headline"]["bank_peak"] == 12
    run.points = []
    assert (headline["outages"], headline["outage_s"]) == (1, 20)  # the cap is not an outage
    assert [d["id"] for d in built["deliveries"]] == [1, 4, 9, 16]
    assert [d["target"] for d in built["deliveries"]] == [False, True, False, True]
    person = next(c for c in built["classes"] if c["label"] == "person")
    assert (person["sightings"], person["sightings_delivered"]) == (2, 2)
    assert (person["frames"], person["frames_sent"]) == (5, 2)
    assert built["run"]["targets_present"] == 2 and built["run"]["ended"] == "completed"
    assert (built["run"]["encoder"], built["run"]["encoder_name"]) == ("software", "")
    run.encoder, run.encoder_name = "hardware", "h264 hardware QP 29"
    again = debrief.summary(run, flown)
    assert (again["encoder"], again["encoder_name"]) == ("hardware", "h264 hardware QP 29")
    assert built["downloads"]["log"] == "/api/runs/r1/log.csv"


def test_an_outage_still_open_at_the_end_is_counted_up_to_the_end() -> None:
    run = run_of(mission())
    run.link = [(0.0, True, None), (40.0, False, None)]
    assert debrief.outages(run) == (1, 4.0)


def test_an_object_beside_a_wanted_one_is_not_itself_a_target() -> None:
    flown = mission()
    run = run_of(flown)
    # Put a car on the first person's frames: those frames stay positive, for the person.
    frames = tuple(
        MissionFrame(f.number, f.file, f.t, f.labels | ({"car"} if f.number in (3, 4) else set()))
        for f in flown.frames
    )
    shared = Mission("m", "M", Path("."), Path("bundle"), frames, _sightings(frames))
    for number in (3, 4):
        run.frames[number].truth = ("car", "person")
    rows = debrief.targets(run, shared)
    beside = next(row for row in rows if row["label"] == "car" and row["first_s"] == 2.0)
    assert beside["relevant"] is False and beside["found"] is False
    assert beside["delivered"] is True  # frame 4 did arrive, and it holds the car
    assert debrief.target_counts(run, shared) == {"seen": 2, "found": 1, "delivered": 2}


def test_a_debrief_over_a_clip_counts_only_the_clip(tmp_path: Path) -> None:
    import json

    from tagurit.mission import catalogue

    # A flight of ten frames a second apart from 100 s, a person on the frames at 102-105 s.
    # The clip takes 104-108 s, so it sees the last two frames of that sighting.
    folder = tmp_path / "field"
    folder.mkdir()
    rows = ["file,target,timestamp"] + [f"f{i}.jpg,0,{100 + i}" for i in range(10)]
    (folder / "frames.csv").write_text("\n".join(rows) + "\n")
    boxes = ["file,label,dataset_label,left,top,width,height"]
    boxes += [f"f{i}.jpg,person,person,0,0,5,5" for i in (2, 3, 4, 5)]
    (folder / "boxes.csv").write_text("\n".join(boxes) + "\n")
    clip = {"name": "Tail of it", "start": "1:44", "end": 108}
    settings = {"name": "A field", "bundle": "models/x", "clips": [clip]}
    (folder / "mission.json").write_text(json.dumps(settings))
    flown = catalogue.load_all(folder)[0]
    assert [frame.file for frame in flown.frames] == [
        "f4.jpg",
        "f5.jpg",
        "f6.jpg",
        "f7.jpg",
        "f8.jpg",
    ]

    run = RunRecord("r", "now", flown.id, "manual", 0, False, ("a person",), 0.8)
    for frame in flown.frames:
        run.frames[frame.number] = FrameRecord(
            id=frame.number,
            t_s=frame.t,
            priority=0.9 if frame.number == 2 else 0.4,
            detection=frame.number == 2,
            tile=(0.0, 0.0, 0.1, 0.1),
            truth=tuple(sorted(frame.labels)),
            queried=("person",),
            known=True,
        )
    run.frames[2].delivered_s, run.frames[2].sent_from, run.frames[2].bytes = 3.5, "bank", 800
    run.deliveries, run.duration_s, run.ended, run.frames_captured = [2], 6.0, "completed", 5
    built = debrief.build(run, flown)

    summary = built["run"]
    assert (summary["mission"], summary["mission_name"]) == ("field-104-108", "Tail of it")
    assert (summary["video"], summary["group"]) == ("field", "A field")
    assert summary["clip"] == {"start_s": 104.0, "end_s": 108.0}
    # One sighting, two frames long here, first seen at the clip's own time 0.
    (target,) = built["targets"]
    assert (target["frames"], target["first_s"], target["last_s"]) == (2, 0.0, 1.0)
    assert (target["found"], target["delivered"], target["delay_s"]) == (True, True, 3.5)
    assert built["headline"]["frames_tagged"] == 5
    assert built["tagging"]["frame"]["tp"] == 1 and built["tagging"]["frame"]["fn"] == 1
    assert built["tagging"]["frame"]["tn"] == 3
    assert built["classes"] == [
        {
            "label": "person",
            "queried": True,
            "sightings": 1,
            "sightings_delivered": 1,
            "frames": 2,
            "frames_sent": 1,
        }
    ]


def test_a_target_whose_frames_all_stayed_on_the_scout_is_counted_as_left_there() -> None:
    flown = mission()
    run = run_of(flown)
    run.frames[16].delivered_s = None  # the only delivered frame of the second person
    run.deliveries.remove(16)
    headline = debrief.build(run, flown)["headline"]
    assert (headline["targets_present"], headline["targets_delivered"]) == (2, 1)
    assert headline["targets_stranded"] == 1
    # The tagger had not flagged that person, so this one is not the send order's doing.
    assert headline["targets_stranded_found"] == 0
    left = [frame for frame in run.frames.values() if frame.delivered_s is None]
    assert headline["frames_stranded_positive"] == sum(frame.positive for frame in left)


def test_a_target_whose_frames_the_bank_cap_removed_is_counted_as_evicted() -> None:
    flown = mission()
    run = run_of(flown)
    run.bank_cap = 3
    run.frames[16].delivered_s = None  # the only delivered frame of the second person
    run.deliveries.remove(16)
    second = next(s for s in flown.sightings if 16 in s.frames)
    for number in second.frames:
        run.frames[number].evicted_s = 20.0
    built = debrief.build(run, flown)
    headline = built["headline"]
    assert built["run"]["bank_cap"] == 3
    assert (headline["targets_evicted"], headline["targets_stranded"]) == (1, 0)
    assert headline["frames_evicted"] == len(second.frames)
    assert headline["frames_evicted_positive"] == len(second.frames)
    row = next(row for row in built["targets"] if row["id"] == second.id)
    assert row["evicted"] and not row["delivered"]

    # One frame still on the scout: the target was not lost to the cap, only left behind.
    run.frames[second.frames[0]].evicted_s = None
    headline = debrief.build(run, flown)["headline"]
    assert (headline["targets_evicted"], headline["targets_stranded"]) == (0, 1)


def test_the_baseline_is_the_same_slots_spent_in_capture_order() -> None:
    flown = mission()
    run = run_of(flown)
    # Four receipts, so four slots: capture order spends them on frames 1 to 4.
    assert debrief.baseline_arrivals(run) == {1: 1.5, 2: 30.0, 3: 31.0, 4: 33.0}
    built = debrief.build(run, flown)
    first, second = (row for row in built["targets"] if row["relevant"])
    # The first person is on frames 3 to 5: frame 3 leaves in the third slot, 31 - 2 = 29 s.
    assert (first["baseline_delivered_s"], first["baseline_delay_s"]) == (31.0, 29.0)
    assert (second["baseline_delivered_s"], second["baseline_delay_s"]) == (None, None)
    # The run delivered both people. The baseline never delivers the second, so over those
    # two its lower median is the 29 s and its worst is never.
    assert built["baseline"] == {
        "order": "capture",
        "targets_delivered": 1,
        "targets_missed": 1,
        "delay_median_s": 29.0,
        "delay_worst_s": None,
        "frames_delivered": 4,
    }
    assert built["headline"]["targets_delivered"] == 2


def test_baseline_delays_cover_only_the_targets_the_run_delivered() -> None:
    flown = mission()
    run = run_of(flown)
    # Without frame 16 the run never delivers the second person, and neither does the baseline.
    run.frames[16].delivered_s = None
    run.deliveries.remove(16)
    baseline = debrief.build(run, flown)["baseline"]
    assert (baseline["targets_delivered"], baseline["targets_missed"]) == (1, 0)
    assert (baseline["delay_median_s"], baseline["delay_worst_s"]) == (29.0, 29.0)


def test_a_baseline_under_a_bank_cap_holds_only_that_many_frames() -> None:
    run = run_of(mission())
    run.bank_cap = 2
    # Frame 2 waits from the first slot on; frame 3 joins it and frames 4 to 20 find it full.
    assert debrief.baseline_arrivals(run) == {1: 1.5, 2: 30.0, 3: 31.0}


def test_a_delay_is_also_given_without_the_time_the_link_was_down() -> None:
    flown = mission()
    run = run_of(flown)
    assert debrief.downtime(run, 0.0, 44.0) == 20.0
    assert debrief.downtime(run, 14.0, 33.0) == 11.0
    assert debrief.downtime(run, 26.0, 44.0) == 0.0
    built = debrief.build(run, flown)
    first, second = (row for row in built["targets"] if row["relevant"])
    # Seen at 2 and delivered at 30 with the link down from 5 to 25: 28 - 20 = 8 s.
    assert (first["delay_s"], first["delay_up_s"]) == (28.0, 8.0)
    # Seen at 14, inside the outage, and delivered at 33: 19 - 11 = 8 s.
    assert (second["delay_s"], second["delay_up_s"]) == (19.0, 8.0)
    headline = built["headline"]
    assert (headline["delay_up_median_s"], headline["delay_up_worst_s"]) == (8.0, 8.0)


def test_downtime_runs_on_while_the_last_link_state_is_down() -> None:
    run = run_of(mission())
    run.link = [(0.0, True, None), (40.0, False, None)]
    assert debrief.downtime(run, 30.0, 50.0) == 10.0


def test_each_outage_says_how_long_the_scout_took_to_notice_and_to_resume() -> None:
    flown = mission()
    run = run_of(flown)
    states = {4.0: "CONNECTED", 5.5: "CONNECTED", 15.5: "DISCONNECTED", 26.0: "REINTEGRATING"}
    run.points = [{"t_s": at, "scout": state} for at, state in states.items()]
    assert debrief.outage_rows(run) == [
        {"start_s": 5.0, "end_s": 25.0, "noticed_after_s": 10.5, "resumed_after_s": 5.0}
    ]
    headline = debrief.build(run, flown)["headline"]
    assert (headline["outage_noticed_s"], headline["outage_resumed_s"]) == (10.5, 5.0)


def test_an_outage_the_scout_never_noticed_or_never_recovered_from_has_no_lag() -> None:
    run = run_of(mission())
    run.points = [{"t_s": 4.0, "scout": "CONNECTED"}, {"t_s": 24.0, "scout": "CONNECTED"}]
    # A second outage begins at 28 before any receipt, and the last one runs to the end.
    run.link = [
        (0.0, True, None),
        (5.0, False, None),
        (25.0, True, None),
        (28.0, False, None),
        (29.0, True, None),
        (40.0, False, None),
    ]
    rows = debrief.outage_rows(run)
    assert [(row["start_s"], row["end_s"]) for row in rows] == [(5.0, 25.0), (28.0, 29.0), (40, 44)]
    assert [row["noticed_after_s"] for row in rows] == [None, None, None]
    assert [row["resumed_after_s"] for row in rows] == [None, 1.0, None]


def test_a_scout_that_already_believed_itself_disconnected_did_not_notice_anew() -> None:
    run = run_of(mission())
    run.points = [{"t_s": 4.0, "scout": "DISCONNECTED"}, {"t_s": 6.0, "scout": "DISCONNECTED"}]
    assert debrief.outage_rows(run)[0]["noticed_after_s"] is None


def test_the_scout_holds_a_frame_from_capture_until_it_is_delivered_or_evicted() -> None:
    flown = mission()
    run = run_of(flown)
    assert debrief.held_peak(run) == 0  # no image sizes recorded
    for frame in run.frames.values():
        frame.stored_bytes = 100
    # Frame 1 leaves at 1.5 s; frames 2 to 20 are all captured by 19 s and none leaves
    # before 30 s, so nineteen are held at once.
    assert debrief.held_peak(run) == 1900
    run.frames[2].evicted_s = 10.0
    assert debrief.held_peak(run) == 1800
    assert debrief.build(run, flown)["headline"]["held_peak_bytes"] == 1800


def test_tagging_time_is_given_as_a_median_and_a_95th_percentile() -> None:
    flown = mission()
    run = run_of(flown)
    headline = debrief.build(run, flown)["headline"]
    assert (headline["tag_ms_median"], headline["tag_ms_p95"]) == (None, None)
    for number, frame in run.frames.items():
        frame.tag_ms = float(number * 10)  # 10 to 200 ms
    headline = debrief.build(run, flown)["headline"]
    assert (headline["tag_ms_median"], headline["tag_ms_p95"]) == (100.0, 190.0)


def test_the_scouts_vitals_pass_into_the_debrief() -> None:
    flown = mission()
    run = run_of(flown)
    assert debrief.build(run, flown)["scout"] is None
    run.vitals = {"samples": 2, "power_w_mean": 14.0}
    assert debrief.build(run, flown)["scout"] == {"samples": 2, "power_w_mean": 14.0}


def test_a_run_without_outages_or_receipts_has_no_lags_and_an_empty_baseline() -> None:
    flown = mission()
    run = run_of(flown)
    run.link = [(0.0, True, None)]
    for frame in run.frames.values():
        frame.delivered_s = None
    run.deliveries = []
    built = debrief.build(run, flown)
    assert built["outage_rows"] == []
    assert built["headline"]["outage_noticed_s"] is None
    assert built["baseline"]["targets_delivered"] == 0
    assert built["baseline"]["targets_missed"] == 0
    assert built["baseline"]["delay_worst_s"] is None
