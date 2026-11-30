"""Tests for the mission catalogue: frames, mission time and sightings from a folder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tagurit.mission import catalogue


def write_mission(root: Path, name: str = "field", settings: dict | None = None) -> Path:
    """Six frames half a second apart, starting 18 s into the video, with two labelled spans."""
    folder = root / name
    folder.mkdir(parents=True)
    rows = ["file,target,timestamp"]
    for i in range(6):
        (folder / f"frame_{i}.jpg").write_bytes(b"jpeg")
        rows.append(f"frame_{i}.jpg,{int(i in (1, 2, 4))},{18.0 + i * 0.5}")
    (folder / "frames.csv").write_text("\n".join(rows) + "\n")
    boxes = ["file,label,dataset_label,left,top,width,height"]
    boxes += [f"frame_{i}.jpg,person,person,0,0,5,5" for i in (1, 2, 4)]
    boxes += ["frame_2.jpg,car,car,0,0,5,5", "frame_skipped.jpg,car,car,0,0,5,5"]
    (folder / "boxes.csv").write_text("\n".join(boxes) + "\n")
    settings = {"name": "A field", "bundle": "models/x"} if settings is None else settings
    (folder / "mission.json").write_text(json.dumps(settings))
    return folder


def test_a_mission_is_read_in_mission_time_with_frames_numbered_from_one(tmp_path: Path) -> None:
    mission = catalogue.load(write_mission(tmp_path))
    assert (mission.id, mission.name, mission.bundle) == ("field", "A field", Path("models/x"))
    assert [frame.number for frame in mission.frames] == [1, 2, 3, 4, 5, 6]
    assert mission.frames[0].t == 0.0 and mission.frames[-1].t == 2.5
    assert mission.interval_s == 0.5 and mission.duration_s == 3.0
    assert mission.frame(3).labels == {"person", "car"}
    assert mission.preview is None
    with pytest.raises(KeyError):
        mission.frame(7)


def test_sightings_are_runs_of_a_label_broken_by_a_gap(tmp_path: Path) -> None:
    mission = catalogue.load(write_mission(tmp_path))
    found = [(s.id, s.label, s.frames, s.first_s, s.last_s) for s in mission.sightings]
    # Frames 2 and 3 are half a second apart: one sighting. Frame 5 comes a full second
    # after frame 3, which is still within the gap, so it joins them.
    assert found == [(1, "person", (2, 3, 5), 0.5, 2.0), (2, "car", (3,), 1.0, 1.0)]
    assert mission.classes == ("person", "car")
    assert mission.poster.number == 3


def test_a_longer_gap_starts_a_new_sighting(tmp_path: Path) -> None:
    folder = write_mission(tmp_path)
    frames = (folder / "frames.csv").read_text().replace("20.0", "22.0").replace("20.5", "22.5")
    (folder / "frames.csv").write_text(frames)
    mission = catalogue.load(folder)
    assert [s.frames for s in mission.sightings if s.label == "person"] == [(2, 3), (5,)]


def test_only_folders_with_settings_are_missions_and_bad_settings_raise(tmp_path: Path) -> None:
    write_mission(tmp_path, "b")
    write_mission(tmp_path, "a")
    (tmp_path / "not-a-mission").mkdir()
    assert list(catalogue.discover(tmp_path)) == ["a", "b"]
    with pytest.raises(ValueError):
        catalogue.load(write_mission(tmp_path, "c", settings={"name": "no bundle"}))


def with_clips(folder: Path, clips: object) -> Path:
    settings = json.loads((folder / "mission.json").read_text())
    settings["clips"] = clips
    (folder / "mission.json").write_text(json.dumps(settings))
    return folder


def test_times_are_read_as_seconds_or_as_minutes_and_seconds() -> None:
    assert catalogue.parse_time("2:10") == 130.0
    assert catalogue.parse_time("0:18.5") == 18.5
    assert catalogue.parse_time("1:02:03") == 3723.0
    assert catalogue.parse_time(95) == 95.0 and catalogue.parse_time("95.5") == 95.5
    for bad in ("two", "1:xx", "1:2:3:4", "-5", -5, None, True, [10]):
        with pytest.raises(ValueError):
            catalogue.parse_time(bad)


def test_clips_are_missions_of_their_own_listed_before_the_full_flight(tmp_path: Path) -> None:
    # The video's frames are at 18.0, 18.5, ... 20.5 s; the person is on those at 18.5, 19.0
    # and 20.0, and a car on the one at 19.0.
    clips = [
        {"name": "Late", "start": "0:19.8", "end": 21},
        {"name": "Early", "start": 18.4, "end": "0:19.2"},
    ]
    folder = with_clips(write_mission(tmp_path), clips)
    late, early, full = catalogue.load_all(folder)
    assert [m.id for m in (late, early, full)] == ["field-20-21", "field-18-19", "field"]
    assert (early.name, early.group, early.video, early.clip) == (
        "Early",
        "A field",
        "field",
        (18.4, 19.2),
    )
    assert (full.name, full.group, full.video, full.clip) == ("A field", "A field", "field", None)

    # A clip holds only its frames, numbered from 1, in time from the clip's start.
    assert [(f.number, f.file) for f in early.frames] == [(1, "frame_1.jpg"), (2, "frame_2.jpg")]
    assert [f.t for f in early.frames] == pytest.approx([0.1, 0.6])
    assert early.frame(2).labels == {"person", "car"}
    assert early.duration_s == pytest.approx(1.1) and early.poster.number == 1
    # The preview video starts at the flight's first frame, 18 s into the source.
    assert early.preview_span == pytest.approx((0.4, 1.2)) and full.preview_span is None

    # Sightings are cut at the clip's edges: the person seen on three frames of the flight
    # is two frames here, and only one in the later clip.
    assert [(s.label, s.frames) for s in early.sightings] == [("person", (1, 2)), ("car", (2,))]
    assert [(s.label, s.frames, s.first_s) for s in late.sightings] == [
        ("person", (1,), pytest.approx(0.2))
    ]
    assert [s.frames for s in full.sightings if s.label == "person"] == [(2, 3, 5)]
    assert list(catalogue.discover(tmp_path)) == ["field-20-21", "field-18-19", "field"]


@pytest.mark.parametrize(
    "clips",
    [
        [{"start": 18, "end": 19}],  # no name
        [{"name": " ", "start": 18, "end": 19}],
        [{"name": "Backwards", "start": 19, "end": 18}],
        [{"name": "Nothing there", "start": 100, "end": 200}],
        [{"name": "Unreadable", "start": "soon", "end": 19}],
        [{"name": "No end", "start": 18}],
        ["2:10-4:10"],
        {"name": "Not a list", "start": 18, "end": 19},
    ],
)
def test_a_bad_clip_raises(tmp_path: Path, clips: object) -> None:
    with pytest.raises(ValueError):
        catalogue.load_all(with_clips(write_mission(tmp_path), clips))


def test_two_clips_with_one_span_raise(tmp_path: Path) -> None:
    clip = {"name": "Twice", "start": 18, "end": 19}
    with_clips(write_mission(tmp_path), [clip, {**clip, "name": "Again"}])
    with pytest.raises(ValueError):
        catalogue.discover(tmp_path)
