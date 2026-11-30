"""
Cut a mission video into frames and label which frames hold which objects, with a YOLO detector.

Usage:
    uv run --no-project --python 3.12 --with ultralytics python scripts/label_mission.py \
        missions/intermittent1.MP4
    ... scripts/label_mission.py missions/intermittent1.MP4 --propose --confidence 0.6

The demo only needs to know whether a frame it sent held an object of a
class, not where the object was, and labelling two long videos by hand is
not worth the time. A large COCO detector run offline is far stronger than
anything the scout runs and shares nothing with its CLIP tile scoring, so
its detections are the starting point. A person then corrects a short list
of sightings instead of labelling frames.

The labels live next to the video, in ``<video>.labels.csv``, one row per
sighting, and that file is the ground truth. Edit it freely:

    label,start,end,keep,detector,review
    person,2:26.6,2:33.7,1,person 0.94,
    tyre,2:07.1,2:08.2,1,bird 0.75,renamed by hand

- ``label`` is the class the frames get. Rename it, or add a row for
  something the detector missed.
- ``start`` and ``end`` bound the sighting as video timestamps, minutes
  and seconds as a player shows them (``12:36.2``), both inclusive. Plain
  seconds are read too. Widen them when the object is in view for longer.
- ``keep`` is 1 for a sighting that counts and 0 for one that does not. A
  wrong row is switched off, not deleted, so it is not proposed again.
- ``detector`` is what YOLO called it and how sure it was; it also says
  which detections supply the boxes. ``review`` is free text. Neither
  changes the labels.
- A kept row labelled ``skip`` is not an object: its span is cut out of
  the mission, and no frame inside it is written to ``frames.csv``. Use
  it for take-off and landing.

Three steps, each skipped when its output exists:

1. Detect. Every ``source fps / --fps``-th frame is written as a JPEG and
   every detection at or above ``--floor`` is saved to ``detections.csv``.
   Redone with ``--redetect``.
2. Propose. Per class, detections on consecutive sampled frames are joined
   into runs. Runs whose best detection reaches ``--review-floor`` go into
   the labels file, with ``keep`` set when the best detection reaches
   ``--confidence`` and the run spans ``--min-run`` frames: an object in
   view shows up in neighbouring frames, and a single-frame flash is
   usually a mistake. The labels file is NEVER overwritten unless
   ``--propose`` is given.
3. Apply. Every frame inside a kept row's span gets that row's label.

Output, under ``--out/<video name>/``, is a sequence in the format
``tagurit.sim.framelist`` reads: the frames, ``frames.csv`` (file, target,
timestamp in seconds from the start of the video) and ``boxes.csv``, whose
box is the detector's where it saw the object and the whole frame where a
person added or widened the sighting. ``review/`` holds, per row of the
labels file, the best frame with a close-up, and the two frames before and
after the sighting for checking whether its span is too short, plus one
contact sheet per label. This script imports nothing from ``tagurit`` and
needs ``ultralytics``, which the project does not depend on, hence the
``uv run --no-project --with`` above.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DETECTIONS_FILE = "detections.csv"
FRAMES_FILE = "frames.csv"
ALL_FRAMES_FILE = "all_frames.csv"
SKIP_LABEL = "skip"
TIME_SLACK = 0.05  # seconds; timestamps are written to a tenth, so a frame can sit just outside
BOXES_FILE = "boxes.csv"
REVIEW_DIR = "review"
LABEL_COLUMNS = ("label", "start", "end", "keep", "detector", "review")
JPEG_QUALITY = 90
THUMB = (480, 270)
OVERVIEW = (960, 540)
SHEET_COLUMNS = 4
EDGE_FRAMES = 2  # frames shown either side of a sighting
BOX_COLOUR = (0, 255, 255)


@dataclass(frozen=True)
class Detection:
    """
    One object the detector found on one frame.

    Parameters:
        - file (str): the frame's file name
        - label (str): COCO class name
        - confidence (float): the detector's confidence, 0 to 1
        - box (tuple[int, int, int, int]): left, top, width, height in pixels
    """

    file: str
    label: str
    confidence: float
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class Sighting:
    """
    One row of the labels file: an object in view for a span of the video.

    Parameters:
        - label (str): the class its frames get
        - start (float): first second of the span, inclusive
        - end (float): last second of the span, inclusive
        - keep (bool): whether the sighting counts as ground truth
        - detector (str): the detector's class and best confidence, or blank for a row
          a person added
        - review (str): free text from whoever checked it
    """

    label: str
    start: float
    end: float
    keep: bool
    detector: str
    review: str

    @property
    def detector_label(self) -> str:
        """
        The class the detector gave, without its confidence.

        Return: the class name, or an empty string for a row a person added
        """
        return self.detector.rsplit(" ", 1)[0] if self.detector else ""


def timestamp(seconds: float) -> str:
    """
    Seconds of video as a player shows them: minutes, seconds and tenths.

    Parameters:
        - seconds (float): time from the start of the video

    Return: text such as "12:36.2"
    """
    minutes, tenths = divmod(round(seconds * 10), 600)
    return f"{minutes}:{tenths // 10:02d}.{tenths % 10}"


def parse_time(text: str) -> float:
    """
    Read a time written as a timestamp ("12:36.2", "1:02:03") or as plain seconds.

    Text that is neither RAISES ValueError.

    Parameters:
        - text (str): the time as written in the labels file

    Return: seconds from the start of the video
    """
    return sum(float(part) * 60**place for place, part in enumerate(reversed(text.split(":"))))


def extract_frames(video: Path, folder: Path, fps: float) -> list[tuple[str, float]]:
    """
    Write every Nth frame of a video as a JPEG, N being the source rate over ``fps``.

    Frames are named by their number in the video, so a rerun at another
    rate overlaps where it can. A video that cannot be opened, or a rate
    that is not positive, RAISES ValueError.

    Parameters:
        - video (Path): the video file
        - folder (Path): where the JPEGs go; created if missing
        - fps (float): frames to keep per second of video

    Return: each written frame's file name and its time in seconds from the start
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"could not open {video}")
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    step = max(1, round(source_fps / fps))
    folder.mkdir(parents=True, exist_ok=True)
    frames = []
    index = 0
    while capture.grab():
        if index % step == 0:
            ok, image = capture.retrieve()
            if not ok:
                raise ValueError(f"{video}: frame {index} could not be decoded")
            name = f"frame_{index:06d}.jpg"
            cv2.imwrite(str(folder / name), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            frames.append((name, index / source_fps))
        index += 1
    capture.release()
    return frames


def detect(
    folder: Path, files: list[str], weights: Path, size: int, floor: float, device: str | None
) -> list[Detection]:
    """
    Run the detector over the frames and return everything it found at or above ``floor``.

    Parameters:
        - folder (Path): where the frames are
        - files (list[str]): frame file names, in order
        - weights (Path): YOLO weights; downloaded there on first use
        - size (int): longer image side the detector works at, pixels
        - floor (float): least confidence worth saving
        - device (str | None): torch device; None picks mps when present, else the default

    Return: detections in frame order
    """
    import torch
    from ultralytics import YOLO

    if device is None and torch.backends.mps.is_available():
        device = "mps"
    weights.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    found = []
    batch = 8
    for start in range(0, len(files), batch):
        names = files[start : start + batch]
        results = model.predict(
            [str(folder / name) for name in names],
            imgsz=size,
            conf=floor,
            device=device,
            verbose=False,
        )
        for name, result in zip(names, results, strict=True):
            for cls, confidence, xyxy in zip(
                result.boxes.cls.tolist(),
                result.boxes.conf.tolist(),
                result.boxes.xyxy.tolist(),
                strict=True,
            ):
                left, top, right, bottom = (round(value) for value in xyxy)
                found.append(
                    Detection(
                        name,
                        result.names[int(cls)],
                        float(confidence),
                        (left, top, right - left, bottom - top),
                    )
                )
        if (start // batch) % 20 == 0:
            print(f"  detected {min(start + batch, len(files))}/{len(files)} frames", flush=True)
    return found


def read_detections(path: Path) -> list[Detection]:
    """
    Read a ``detections.csv`` written by an earlier run.

    Parameters:
        - path (Path): the file

    Return: the detections, in file order
    """
    with path.open(newline="", encoding="utf-8") as fh:
        return [
            Detection(
                row["file"],
                row["label"],
                float(row["confidence"]),
                (int(row["left"]), int(row["top"]), int(row["width"]), int(row["height"])),
            )
            for row in csv.DictReader(fh)
        ]


def best_by_frame(detections: list[Detection]) -> dict[str, dict[str, Detection]]:
    """
    Each class's most confident detection on each frame.

    Parameters:
        - detections (list[Detection]): what the detector found

    Return: class name to frame file name to that frame's best detection of the class
    """
    best: dict[str, dict[str, Detection]] = defaultdict(dict)
    for detection in detections:
        current = best[detection.label].get(detection.file)
        if current is None or detection.confidence > current.confidence:
            best[detection.label][detection.file] = detection
    return best


def propose(
    frames: list[tuple[str, float]],
    detections: list[Detection],
    confidence: float,
    min_run: int,
    review_floor: float,
) -> list[Sighting]:
    """
    Turn the detections into sightings: each class's runs of consecutive sampled frames.

    A run is every consecutive frame on which the class was detected at
    all. Runs whose best detection is below ``review_floor`` are left out.
    The rest are kept when the best detection reaches ``confidence`` and
    the run spans at least ``min_run`` frames. Spans are rounded outwards
    to a tenth of a second so they still cover their first and last frame.

    Parameters:
        - frames (list[tuple[str, float]]): every frame's file name and time, in order
        - detections (list[Detection]): what the detector found
        - confidence (float): what a kept run's best detection must reach
        - min_run (int): fewest frames in a kept run
        - review_floor (float): what a run's best detection must reach to be listed at all

    Return: sightings ordered by start time
    """
    position = {name: i for i, (name, _) in enumerate(frames)}
    sightings = []
    for label, by_file in best_by_frame(detections).items():
        members: list[Detection] = []
        previous = None
        for at in sorted(position[name] for name in by_file) + [None]:
            if members and (at is None or at != previous + 1):
                peak = max(detection.confidence for detection in members)
                if peak >= review_floor:
                    sightings.append(
                        Sighting(
                            label=label,
                            start=math.floor(frames[position[members[0].file]][1] * 10) / 10,
                            end=math.ceil(frames[position[members[-1].file]][1] * 10) / 10,
                            keep=peak >= confidence and len(members) >= min_run,
                            detector=f"{label} {peak:.2f}",
                            review="",
                        )
                    )
                members = []
            if at is not None:
                members.append(by_file[frames[at][0]])
                previous = at
    return sorted(sightings, key=lambda sighting: (sighting.start, sighting.label))


def write_sightings(path: Path, sightings: list[Sighting]) -> None:
    """
    Write the labels file, replacing it.

    Parameters:
        - path (Path): the labels file
        - sightings (list[Sighting]): its rows, in order

    Return: void
    """
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(LABEL_COLUMNS)
        for sighting in sightings:
            writer.writerow(
                [
                    sighting.label,
                    timestamp(sighting.start),
                    timestamp(sighting.end),
                    int(sighting.keep),
                    sighting.detector,
                    sighting.review,
                ]
            )


def read_sightings(path: Path) -> list[Sighting]:
    """
    Read the labels file.

    Times may be timestamps or plain seconds. A missing column, a blank
    label, a ``keep`` that is not 0 or 1, or a span that ends before it
    starts RAISES ValueError naming the row.

    Parameters:
        - path (Path): the labels file

    Return: its rows, in file order
    """
    sightings = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        columns = set(reader.fieldnames or [])
        # Files written before timestamps named these columns start_s and end_s.
        first, last = ("start", "end") if "start" in columns else ("start_s", "end_s")
        if not {"label", first, last, "keep"} <= columns:
            raise ValueError(f"{path} needs columns {LABEL_COLUMNS[:4]}")
        for number, row in enumerate(reader, start=1):
            label = row["label"].strip()
            start, end = parse_time(row[first]), parse_time(row[last])
            if not label or row["keep"] not in ("0", "1") or end < start:
                raise ValueError(f"{path} row {number}: bad label, keep or span")
            sightings.append(
                Sighting(
                    label,
                    start,
                    end,
                    row["keep"] == "1",
                    (row.get("detector") or "").strip(),
                    (row.get("review") or "").strip(),
                )
            )
    return sightings


def covered(frames: list[tuple[str, float]], sighting: Sighting) -> list[str]:
    """
    The frames whose time falls inside a sighting's span, to within ``TIME_SLACK``.

    Parameters:
        - frames (list[tuple[str, float]]): every frame's file name and time, in order
        - sighting (Sighting): the sighting

    Return: file names in order
    """
    return [
        name
        for name, seconds in frames
        if sighting.start - TIME_SLACK <= seconds <= sighting.end + TIME_SLACK
    ]


def apply(
    folder: Path,
    frames: list[tuple[str, float]],
    detections: list[Detection],
    sightings: list[Sighting],
    size: tuple[int, int],
) -> dict[str, int]:
    """
    Write ``frames.csv`` and ``boxes.csv`` from the kept sightings.

    A frame is a target when a kept sighting covers it. Its box is the
    detector's best one of the sighting's original class on that frame, and
    the whole frame when the detector saw nothing there, so every label is
    carried by a box. Existing files are replaced.

    Parameters:
        - folder (Path): the sequence folder
        - frames (list[tuple[str, float]]): every frame's file name and time, in order
        - detections (list[Detection]): what the detector found
        - sightings (list[Sighting]): the labels file's rows
        - size (tuple[int, int]): frame width and height, pixels

    Return: label to how many frames carry it
    """
    best = best_by_frame(detections)
    boxes: dict[tuple[str, str], tuple[int, int, int, int]] = {}
    for sighting in sightings:
        if not sighting.keep:
            continue
        for name in covered(frames, sighting):
            seen = best.get(sighting.detector_label, {}).get(name)
            boxes[(name, sighting.label)] = seen.box if seen else (0, 0, *size)
    targets = {name for name, _ in boxes}
    with (folder / FRAMES_FILE).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "target", "timestamp"])
        for name, seconds in frames:
            writer.writerow([name, int(name in targets), f"{seconds:.3f}"])
    with (folder / BOXES_FILE).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "label", "dataset_label", "left", "top", "width", "height"])
        for (name, label), box in sorted(boxes.items()):
            writer.writerow([name, label, label, *box])
    counts: dict[str, int] = defaultdict(int)
    for _, label in boxes:
        counts[label] += 1
    return dict(counts)


def captioned(image: np.ndarray, text: str) -> np.ndarray:
    """
    Draw a caption bar across the top of an image.

    Parameters:
        - image (np.ndarray): BGR image, MUTATED
        - text (str): the caption

    Return: the same image
    """
    cv2.rectangle(image, (0, 0), (image.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(image, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BOX_COLOUR, 2)
    return image


def write_review(
    folder: Path,
    frames: list[tuple[str, float]],
    detections: list[Detection],
    sightings: list[Sighting],
) -> None:
    """
    Draw what a reviewer needs for each row of the labels file, and a contact sheet per label.

    ``row_NN.jpg`` is the sighting's best frame with the detector's box,
    beside a close-up of the box. ``row_NN_edges.jpg`` is the two frames
    before the sighting and the two after it, for checking that the span
    is not too short. NN is the row's number in the labels file, counting
    from 1. ``kept_<label>.jpg`` and ``off_<label>.jpg`` collect the best
    frames by label. The review folder's old images are removed first.

    Parameters:
        - folder (Path): the sequence folder; images go in its ``review`` folder
        - frames (list[tuple[str, float]]): every frame's file name and time, in order
        - detections (list[Detection]): what the detector found
        - sightings (list[Sighting]): the labels file's rows

    Return: void
    """
    review = folder / REVIEW_DIR
    review.mkdir(exist_ok=True)
    for old in review.glob("*.jpg"):
        old.unlink()
    best = best_by_frame(detections)
    position = {name: i for i, (name, _) in enumerate(frames)}
    sheets: dict[tuple[str, bool], list[np.ndarray]] = defaultdict(list)

    for number, sighting in enumerate(sightings, start=1):
        files = covered(frames, sighting)
        if not files or sighting.label == SKIP_LABEL:
            continue
        seen = [d for name in files if (d := best.get(sighting.detector_label, {}).get(name))]
        peak = max(seen, key=lambda detection: detection.confidence) if seen else None
        shown = peak.file if peak else files[len(files) // 2]
        image = cv2.imread(str(folder / shown))
        height, width = image.shape[:2]
        caption = (
            f"#{number} {sighting.label}  {timestamp(sighting.start)}-{timestamp(sighting.end)}"
        )
        if sighting.detector:
            caption += f"  yolo: {sighting.detector}"

        closeup = np.zeros((OVERVIEW[1], OVERVIEW[1], 3), dtype=np.uint8)
        marked = image.copy()
        if peak is not None:
            left, top, box_width, box_height = peak.box
            side = max(box_width, box_height) * 2 + 80
            centre_x, centre_y = left + box_width // 2, top + box_height // 2
            x0 = max(0, min(width - side, centre_x - side // 2))
            y0 = max(0, min(height - side, centre_y - side // 2))
            crop = image[y0 : y0 + side, x0 : x0 + side]
            scale = OVERVIEW[1] / max(crop.shape[:2])
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            closeup[: crop.shape[0], : crop.shape[1]] = crop
            cv2.rectangle(marked, (left, top), (left + box_width, top + box_height), BOX_COLOUR, 5)
        overview = captioned(cv2.resize(marked, OVERVIEW), caption)
        cv2.imwrite(str(review / f"row_{number:02d}.jpg"), np.hstack([overview, closeup]))
        sheets[(sighting.label, sighting.keep)].append(cv2.resize(overview, THUMB))

        first, last = position[files[0]], position[files[-1]]
        around = [first - 2, first - 1, last + 1, last + 2][: 2 * EDGE_FRAMES]
        tiles = []
        for at in around:
            if 0 <= at < len(frames):
                name, seconds = frames[at]
                side_of = "before" if at < first else "after"
                tile = cv2.resize(cv2.imread(str(folder / name)), OVERVIEW)
                tiles.append(captioned(tile, f"#{number} {side_of}: {timestamp(seconds)}"))
            else:
                tiles.append(np.zeros((OVERVIEW[1], OVERVIEW[0], 3), dtype=np.uint8))
        edges = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        cv2.imwrite(str(review / f"row_{number:02d}_edges.jpg"), edges)

    for (label, keep), tiles in sheets.items():
        while len(tiles) % SHEET_COLUMNS:
            tiles.append(np.zeros((THUMB[1], THUMB[0], 3), dtype=np.uint8))
        rows = [
            np.hstack(tiles[i : i + SHEET_COLUMNS]) for i in range(0, len(tiles), SHEET_COLUMNS)
        ]
        name = f"{'kept' if keep else 'off'}_{label.replace(' ', '_')}.jpg"
        cv2.imwrite(str(review / name), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main(argv: list[str] | None = None) -> None:
    """
    Detect unless already done, propose labels unless they exist, then apply them.

    Parameters:
        - argv (list[str] | None): arguments without the program name; None means sys.argv

    Return: void
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("--labels", type=Path, help="labels file; default <video>.labels.csv")
    parser.add_argument("--out", type=Path, default=Path("data/missions"))
    parser.add_argument("--fps", type=float, default=2.0, help="frames kept per second of video")
    parser.add_argument("--weights", type=Path, default=Path("data/models/yolo/yolo11x.pt"))
    parser.add_argument("--size", type=int, default=1280, help="detector's longer image side")
    parser.add_argument("--floor", type=float, default=0.2, help="least confidence saved")
    parser.add_argument(
        "--confidence", type=float, default=0.5, help="what a kept run's best detection reaches"
    )
    parser.add_argument("--min-run", type=int, default=2, help="fewest frames in a kept run")
    parser.add_argument(
        "--review-floor", type=float, default=0.4, help="least best detection of a listed run"
    )
    parser.add_argument("--device", help="torch device; default mps when present")
    parser.add_argument("--redetect", action="store_true", help="extract and detect again")
    parser.add_argument(
        "--propose", action="store_true", help="REPLACE the labels file with fresh proposals"
    )
    args = parser.parse_args(argv)
    if not 0.0 < args.floor <= args.review_floor <= args.confidence <= 1.0:
        parser.error("need 0 < --floor <= --review-floor <= --confidence <= 1")
    if args.min_run < 1:
        parser.error("--min-run must be at least 1")

    folder = args.out / args.video.stem
    labels = args.labels or args.video.with_suffix(".labels.csv")
    saved = folder / DETECTIONS_FILE
    every = folder / ALL_FRAMES_FILE
    if saved.is_file() and not args.redetect:
        # Sequences cut before skips existed list every frame in frames.csv.
        listed = every if every.is_file() else folder / FRAMES_FILE
        with listed.open(newline="", encoding="utf-8") as fh:
            frames = [(row["file"], float(row["timestamp"])) for row in csv.DictReader(fh)]
        detections = read_detections(saved)
        print(f"Using {len(detections)} saved detections on {len(frames)} frames from {saved}")
    else:
        print(f"Extracting frames of {args.video} at {args.fps:g} a second into {folder}")
        frames = extract_frames(args.video, folder, args.fps)
        files = [name for name, _ in frames]
        detections = detect(folder, files, args.weights, args.size, args.floor, args.device)
        with saved.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["file", "label", "confidence", "left", "top", "width", "height"])
            for detection in detections:
                writer.writerow(
                    [
                        detection.file,
                        detection.label,
                        f"{detection.confidence:.4f}",
                        *detection.box,
                    ]
                )

    with every.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "timestamp"])
        writer.writerows((name, f"{seconds:.3f}") for name, seconds in frames)

    if args.propose or not labels.is_file():
        proposals = propose(frames, detections, args.confidence, args.min_run, args.review_floor)
        write_sightings(labels, proposals)
        print(f"Proposed {len(proposals)} sightings in {labels}")
    sightings = read_sightings(labels)

    skipped = {
        name
        for sighting in sightings
        if sighting.keep and sighting.label == SKIP_LABEL
        for name in covered(frames, sighting)
    }
    mission = [frame for frame in frames if frame[0] not in skipped]
    objects = [sighting for sighting in sightings if sighting.label != SKIP_LABEL]
    if not mission:
        parser.error(f"{labels} skips every frame")
    sample = cv2.imread(str(folder / mission[0][0]))
    counts = apply(folder, mission, detections, objects, (sample.shape[1], sample.shape[0]))
    write_review(folder, frames, detections, sightings)
    kept = sum(sighting.keep for sighting in objects)
    print(
        f"{labels}: {len(objects)} sightings, {kept} kept, over {len(mission)} frames "
        f"({len(skipped)} skipped)"
    )
    for label, count in sorted(counts.items()):
        print(f"  {label:<16} {count:>4} frames")
    print(f"Review images in {folder / REVIEW_DIR}")


if __name__ == "__main__":
    main()
