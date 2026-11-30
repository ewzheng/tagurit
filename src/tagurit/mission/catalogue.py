"""
The missions that can be flown: frames, labels and sightings read from ``data/missions``.

A mission is one folder, as ``scripts/label_mission.py`` writes it plus one
small file a person adds:

    <root>/<id>/frames.csv     file,target,timestamp   the frames of the mission, in order
    <root>/<id>/boxes.csv      file,label,...          one row per labelled object on a frame
    <root>/<id>/mission.json   {"name": ..., "bundle": ..., "clips": [...]}
    <root>/<id>/preview.mp4    optional: a small video for the setup screen
    <root>/<id>/<file>         the frames

``bundle`` is the tagger bundle the scout flies this mission with, a path
relative to the current directory. It is stated per mission on purpose: a
bundle is calibrated on other footage than the mission it scores, and
which one that is cannot be guessed. Mission time is seconds from the
first listed frame, whatever its time in the source video. Frame numbers
count from 1 in file order, which is the frame ID the pipeline gives the
same frame when it is replayed.

Most of a flight shows nothing, so ``clips`` may name the stretches worth
flying: ``{"name": "People in the grass", "start": "2:10", "end": "4:10"}``,
with times on the video's clock, the one ``frames.csv`` and the labels
files use, written as ``m:ss`` or plain seconds. Every clip is a mission
of its own, listed before the full flight: it holds only the frames
inside its span, numbered from 1, its mission time starts at 0 at the
clip's start, and its sightings are cut at its edges. Its id is the
video's id with the span in whole seconds, ``intermittent1-130-250``.

A sighting is one label on a run of frames with no gap longer than
``SIGHTING_GAP``; it is the unit the demo counts success in.
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

FRAMES_FILE = "frames.csv"
BOXES_FILE = "boxes.csv"
MISSION_FILE = "mission.json"
PREVIEW_FILE = "preview.mp4"
SIGHTING_GAP = 1.2  # seconds between two frames with a label that are still one sighting


@dataclass(frozen=True)
class MissionFrame:
    """
    One frame of a mission.

    Parameters:
        - number (int): position in the mission, counting from 1
        - file (str): file name inside the mission folder
        - t (float): seconds from the mission's first frame
        - labels (frozenset[str]): classes labelled on the frame
    """

    number: int
    file: str
    t: float
    labels: frozenset[str]


@dataclass(frozen=True)
class Sighting:
    """
    One object in view: a label on consecutive frames.

    Parameters:
        - id (int): position among the mission's sightings, counting from 1, in time order
        - label (str): the class
        - frames (tuple[int, ...]): numbers of the frames that hold it, ascending
        - first_s (float): mission time of its first frame
        - last_s (float): mission time of its last frame
    """

    id: int
    label: str
    frames: tuple[int, ...]
    first_s: float
    last_s: float


@dataclass(frozen=True)
class Mission:
    """
    One mission: its frames, its labelled sightings and the bundle it is flown with.

    Parameters:
        - id (str): the folder's name
        - name (str): what the page shows
        - folder (Path): where the frames are
        - bundle (Path): tagger bundle directory
        - frames (tuple[MissionFrame, ...]): the frames in order
        - sightings (tuple[Sighting, ...]): the labelled sightings in time order
        - video (str): id of the video the frames come from, which is the folder's name
        - group (str): the video's display name, shared by its clips and its full flight
        - clip (tuple[float, float] | None): start and end on the video's clock, or None
          for the full flight
        - preview_span (tuple[float, float] | None): the clip's start and end in the preview
          video's own time, or None for the full flight
    """

    id: str
    name: str
    folder: Path
    bundle: Path
    frames: tuple[MissionFrame, ...]
    sightings: tuple[Sighting, ...]
    video: str = ""
    group: str = ""
    clip: tuple[float, float] | None = None
    preview_span: tuple[float, float] | None = None

    @property
    def duration_s(self) -> float:
        """
        Length of the flight: the last frame's time plus one frame interval.

        Return: seconds
        """
        return self.frames[-1].t + self.interval_s

    @property
    def interval_s(self) -> float:
        """
        Typical seconds between frames.

        Return: the median gap, or 1.0 for a single frame
        """
        gaps = [b.t - a.t for a, b in zip(self.frames, self.frames[1:], strict=False)]
        return statistics.median(gaps) if gaps else 1.0

    @property
    def classes(self) -> tuple[str, ...]:
        """
        Every class labelled in the mission, in order of first appearance.

        Return: class names
        """
        return tuple(dict.fromkeys(sighting.label for sighting in self.sightings))

    @property
    def poster(self) -> MissionFrame:
        """
        A frame worth showing for the mission.

        Return: a clip's first frame; for a full flight the middle of its first sighting,
            or its first frame when it has none
        """
        if self.clip is not None or not self.sightings:
            return self.frames[0]
        numbers = self.sightings[0].frames
        return self.frame(numbers[len(numbers) // 2])

    @property
    def preview(self) -> Path | None:
        """
        The preview video, when the folder has one.

        Return: its path, or None
        """
        path = self.folder / PREVIEW_FILE
        return path if path.is_file() else None

    def frame(self, number: int) -> MissionFrame:
        """
        The frame with the given number. A number outside the mission RAISES KeyError.

        Parameters:
            - number (int): frame number, counting from 1

        Return: the frame
        """
        if not 1 <= number <= len(self.frames):
            raise KeyError(f"mission {self.id} has no frame {number}")
        return self.frames[number - 1]


def parse_time(value: object) -> float:
    """
    Read a time on the video's clock: a number of seconds, or text such as "2:10" or "1:02:03".

    Anything else, or a negative time, RAISES ValueError.

    Parameters:
        - value (object): the time as written in ``mission.json``

    Return: seconds
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"not a time: {value!r}")
    try:
        parts = [float(part) for part in str(value).split(":")]
    except ValueError:
        raise ValueError(f"not a time: {value!r}") from None
    if len(parts) > 3 or any(part < 0 for part in parts):
        raise ValueError(f"not a time: {value!r}")
    return sum(part * 60**place for place, part in enumerate(reversed(parts)))


def load(folder: Path) -> Mission:
    """
    Read one mission folder's full flight, without its clips.

    A missing file, a missing column or key, no frames, or a box naming a
    file that is not a listed frame of the mission's ``frames.csv`` is
    handled as follows: boxes on frames outside the mission are ignored,
    since a skipped span keeps its boxes on disk; everything else RAISES
    ValueError or the underlying OSError.

    Parameters:
        - folder (Path): the mission folder

    Return: the mission
    """
    settings = json.loads((folder / MISSION_FILE).read_text(encoding="utf-8"))
    if not {"name", "bundle"} <= set(settings):
        raise ValueError(f"{folder / MISSION_FILE} needs 'name' and 'bundle'")
    with (folder / FRAMES_FILE).open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not {"file", "timestamp"} <= set(reader.fieldnames or []):
            raise ValueError(f"{folder / FRAMES_FILE} needs 'file' and 'timestamp' columns")
        listed = [(row["file"], float(row["timestamp"])) for row in reader]
    if not listed:
        raise ValueError(f"{folder / FRAMES_FILE} lists no frames")
    labels: dict[str, set[str]] = defaultdict(set)
    boxes = folder / BOXES_FILE
    if boxes.is_file():
        with boxes.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                labels[row["file"]].add(row["label"])
    return _cut(folder, settings, listed, labels, None)[0]


def load_all(folder: Path) -> list[Mission]:
    """
    Read one mission folder as everything that can be flown from it.

    A clip without a name, with an end not after its start, with a time
    that cannot be read, or with no frame inside it RAISES ValueError, as
    does everything ``load`` raises for.

    Parameters:
        - folder (Path): the mission folder

    Return: its clips in the order ``mission.json`` lists them, then the full flight
    """
    full = load(folder)
    settings = json.loads((folder / MISSION_FILE).read_text(encoding="utf-8"))
    listed = [(frame.file, frame.t) for frame in full.frames]
    labels = {frame.file: set(frame.labels) for frame in full.frames}
    clips = settings.get("clips", [])
    if not isinstance(clips, list):
        raise ValueError(f"{folder / MISSION_FILE}: 'clips' must be a list")
    with (folder / FRAMES_FILE).open(newline="", encoding="utf-8") as fh:
        first = float(next(csv.DictReader(fh))["timestamp"])
    video = [(name, first + seconds) for name, seconds in listed]
    return [
        *(mission for clip in clips for mission in _cut(folder, settings, video, labels, clip)),
        full,
    ]


def _cut(
    folder: Path,
    settings: dict[str, object],
    listed: list[tuple[str, float]],
    labels: dict[str, set[str]],
    clip: object,
) -> list[Mission]:
    """
    Build the mission for one clip of a video, or for the whole of it.

    Parameters:
        - folder (Path): the mission folder
        - settings (dict[str, object]): the folder's ``mission.json``
        - listed (list[tuple[str, float]]): every frame's file and time on the video's clock
        - labels (dict[str, set[str]]): classes labelled per file
        - clip (object): a clip as ``mission.json`` gives it, or None for the full flight

    Return: a list holding the one mission
    """
    video, group = folder.name, str(settings["name"])
    if clip is None:
        origin, kept, span, mission_id, name = listed[0][1], listed, None, video, group
    else:
        if not isinstance(clip, dict) or not str(clip.get("name", "")).strip():
            raise ValueError(f"{folder / MISSION_FILE}: every clip needs a name")
        start, end = parse_time(clip.get("start")), parse_time(clip.get("end"))
        if end <= start:
            raise ValueError(
                f"{folder / MISSION_FILE}: clip {clip['name']!r} ends before it starts"
            )
        kept = [(file, seconds) for file, seconds in listed if start <= seconds <= end]
        if not kept:
            raise ValueError(f"{folder / MISSION_FILE}: clip {clip['name']!r} holds no frame")
        origin, span, name = start, (start, end), str(clip["name"]).strip()
        mission_id = f"{video}-{round(start)}-{round(end)}"
    frames = tuple(
        MissionFrame(number, file, seconds - origin, frozenset(labels.get(file, ())))
        for number, (file, seconds) in enumerate(kept, start=1)
    )
    first = listed[0][1]
    return [
        Mission(
            id=mission_id,
            name=name,
            folder=folder,
            bundle=Path(str(settings["bundle"])),
            frames=frames,
            sightings=_sightings(frames),
            video=video,
            group=group,
            clip=span,
            preview_span=None if span is None else (span[0] - first, span[1] - first),
        )
    ]


def discover(root: Path) -> dict[str, Mission]:
    """
    Load everything that can be flown under ``root``: each folder that has a ``mission.json``.

    Two clips of one video with the same span RAISE ValueError.

    Parameters:
        - root (Path): the missions folder

    Return: missions by id; per folder, in name order, its clips and then its full flight
    """
    found: dict[str, Mission] = {}
    for folder in sorted(path.parent for path in root.glob(f"*/{MISSION_FILE}")):
        for mission in load_all(folder):
            if mission.id in found:
                raise ValueError(f"{folder / MISSION_FILE}: two missions are both {mission.id}")
            found[mission.id] = mission
    return found


def _sightings(frames: tuple[MissionFrame, ...]) -> tuple[Sighting, ...]:
    """
    Group each label's frames into sightings.

    Parameters:
        - frames (tuple[MissionFrame, ...]): the mission's frames in order

    Return: sightings in order of first frame, numbered from 1
    """
    runs: list[tuple[str, list[MissionFrame]]] = []
    current: dict[str, list[MissionFrame]] = {}
    for frame in frames:
        for label in sorted(frame.labels):
            run = current.get(label)
            if run is not None and frame.t - run[-1].t <= SIGHTING_GAP:
                run.append(frame)
            else:
                current[label] = [frame]
                runs.append((label, current[label]))
    runs.sort(key=lambda item: (item[1][0].t, item[0]))
    return tuple(
        Sighting(
            id=number,
            label=label,
            frames=tuple(frame.number for frame in run),
            first_s=run[0].t,
            last_s=run[-1].t,
        )
        for number, (label, run) in enumerate(runs, start=1)
    )
