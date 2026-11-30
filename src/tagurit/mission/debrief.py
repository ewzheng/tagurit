"""
What a finished mission amounted to: the run's record, and the debrief computed from it.

``RunRecord`` is everything the runner writes down while a mission flies:
one ``FrameRecord`` per tagged frame, the chart points, the query changes
and the link's history. ``build`` turns a record into the debrief the page
shows, and nothing in it reads the pipeline, so it can be tested by hand.

Success is counted per target. One rule decides what a target is, here and
in every number derived from it: a frame is POSITIVE only when it holds a
class the scout was looking for when that frame was tagged. A sighting is
relevant when its class was being looked for on at least one of its
frames, found when one of those frames was a detection, and delivered when
one of them reached the cloudlet. A query maps to a class by dropping a leading
article and matching a class name exactly; any other wording has no ground
truth, and frames tagged under it are left out of the tagging counts
rather than guessed at.

Two numbers separate what the scout did from what the link did to it. A
target's delay with the link's downtime taken out is the part the scout's
own ordering is answerable for, and ``baseline`` gives the same targets'
fate had the frames been sent in capture order instead.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from tagurit.mission.baseline import capture_order
from tagurit.mission.catalogue import Mission, Sighting

ARTICLES = ("a ", "an ", "the ")
ENCOUNTER_GAP = 10.0  # seconds between detections of one encounter, as tagging.order has it
LABELS_NOTE = "Ground truth: detector labels (YOLO11x), human-checked."


@dataclass
class FrameRecord:
    """
    What happened to one tagged frame.

    Parameters:
        - id (int): the frame's number in the mission, which is its frame ID in the client
        - t_s (float): mission time it was captured
        - priority (float): the tagger's priority, updated when a query change rescores it
        - detection (bool): whether its priority reached the threshold when it was tagged
        - tile (tuple[float, float, float, float]): the tile that set its priority, as
          left, top, width, height in fractions of the frame
        - truth (tuple[str, ...]): classes labelled on the frame
        - queried (tuple[str, ...]): classes the scout's query mapped to when it was tagged
        - known (bool): whether that query mapped to any class at all
        - delivered_s (float | None): mission time its receipt arrived
        - sent_from (str | None): "live" or "bank", the queue it was sent from
        - bytes (int): its size on the wire, once submitted
        - evicted_s (float | None): mission time the bank's capacity removed it, undelivered
        - tag_ms (float | None): milliseconds the tagger took to score it
        - stored_bytes (int): size of the image the scout holds until it is delivered
    """

    id: int
    t_s: float
    priority: float
    detection: bool
    tile: tuple[float, float, float, float]
    truth: tuple[str, ...]
    queried: tuple[str, ...]
    known: bool
    delivered_s: float | None = None
    sent_from: str | None = None
    bytes: int = 0
    evicted_s: float | None = None
    tag_ms: float | None = None
    stored_bytes: int = 0

    @property
    def positive(self) -> bool:
        """
        Whether the frame holds a class that was being looked for when it was tagged.

        Return: True for a positive frame
        """
        return any(label in self.queried for label in self.truth)


@dataclass
class QueryRecord:
    """
    One query the scout was asked to look for.

    Parameters:
        - id (int): 0 for the query the mission started with, then 1, 2, ...
        - phrases (tuple[str, ...]): the query phrases
        - requested_s (float): mission time the operator asked for it
        - delivered_s (float | None): mission time the scout acknowledged it
        - attempts (int): times the cloudlet sent it
    """

    id: int
    phrases: tuple[str, ...]
    requested_s: float
    delivered_s: float | None = None
    attempts: int = 0

    def message(self) -> dict[str, Any]:
        """
        The record as the page takes it.

        Return: a JSON-ready mapping
        """
        return {
            "id": self.id,
            "phrases": list(self.phrases),
            "requested_s": self.requested_s,
            "delivered_s": self.delivered_s,
            "attempts": self.attempts,
        }


@dataclass
class RunRecord:
    """
    Everything written down about one mission run.

    Parameters:
        - id (str): the run's name, also its folder
        - started_at (str): wall-clock start, ISO 8601
        - mission (str): mission id
        - profile (str): link profile id
        - seed (int): the profile's seed
        - adaptive_window (bool): whether adaptive flow control was on
        - query (tuple[str, ...]): the query the mission started with
        - threshold (float): priority from which a frame is a detection
        - frames (dict[int, FrameRecord]): tagged frames by id
        - deliveries (list[int]): frame ids in the order their receipts arrived
        - points (list[dict[str, Any]]): chart points, about one a second
        - queries (list[QueryRecord]): every query, the starting one first
        - link (list[tuple[float, bool, float | None]]): mission time, up, cap in kbps of
          each link state
        - frames_captured (int): frames the camera produced, tagged or dropped
        - frames_stranded (int): tagged frames still on the scout when the run ended, which
          is when the mission's last frame was captured unless it was stopped
        - bytes_sent (int): bytes that crossed the link towards the cloudlet
        - duration_s (float): mission time when the run ended
        - ended (str | None): "completed", "stopped" by the operator, "failed" on an error,
          or None while it flies
        - error (str | None): what went wrong, when the run failed
        - bank_cap (int | None): most frames the scout's bank could hold; None is no limit
        - encoder (str): the H.264 encoder asked for: "hardware" or "software"
        - encoder_name (str): what the client reported it selected, backend and quality
          setting, once it has started
        - vitals (dict[str, Any] | None): the scout's power, memory and GPU load over the
          run, from ``vitals.summarise``; None where the machine has no sampler
    """

    id: str
    started_at: str
    mission: str
    profile: str
    seed: int
    adaptive_window: bool
    query: tuple[str, ...]
    threshold: float
    frames: dict[int, FrameRecord] = field(default_factory=dict)
    deliveries: list[int] = field(default_factory=list)
    points: list[dict[str, Any]] = field(default_factory=list)
    queries: list[QueryRecord] = field(default_factory=list)
    link: list[tuple[float, bool, float | None]] = field(default_factory=list)
    frames_captured: int = 0
    frames_stranded: int = 0
    bytes_sent: int = 0
    duration_s: float = 0.0
    ended: str | None = None
    error: str | None = None
    bank_cap: int | None = None
    encoder: str = "software"
    encoder_name: str = ""
    vitals: dict[str, Any] | None = None


def classes_for(phrases: Sequence[str], classes: Sequence[str]) -> tuple[str, ...]:
    """
    The labelled classes a query asks for.

    A phrase names a class when, lower-cased and without a leading "a",
    "an" or "the", it equals the class name.

    Parameters:
        - phrases (Sequence[str]): the query phrases
        - classes (Sequence[str]): the mission's class names

    Return: the matching classes, in the mission's order
    """
    wanted = set()
    for phrase in phrases:
        text = " ".join(phrase.lower().split())
        for article in ARTICLES:
            if text.startswith(article):
                text = text[len(article) :]
                break
        wanted.add(text)
    return tuple(label for label in classes if label.lower() in wanted)


def targets(
    run: RunRecord, mission: Mission, arrivals: dict[int, float] | None = None
) -> list[dict[str, Any]]:
    """
    Every labelled sighting the camera has seen so far, and what became of it.

    A sighting is listed once one of its frames was tagged. ``relevant``,
    ``found`` and ``delivered`` follow the module's rule for a relevant
    sighting; for one that was never asked for, ``delivered`` says whether
    any of its frames reached the cloudlet and ``found`` is False.
    ``evicted`` marks a sighting none of whose frames arrived and all of
    whose frames the bank's capacity removed, so that none is left to send.
    ``delay_up_s`` is the delay without the time the link was down inside
    it. Given the baseline's ``arrivals``, each row also says when the
    sighting would have been delivered in capture order, under
    ``baseline_delivered_s`` and ``baseline_delay_s``.

    Parameters:
        - run (RunRecord): the run so far
        - mission (Mission): the mission it flies
        - arrivals (dict[int, float] | None): from ``baseline_arrivals``, to add the
          baseline's columns

    Return: one row per seen sighting, in time order
    """
    rows = []
    for sighting in mission.sightings:
        row = _target(run, sighting, arrivals)
        if row is not None:
            rows.append(row)
    return rows


def baseline_arrivals(run: RunRecord) -> dict[int, float]:
    """
    When each frame would have reached the cloudlet had the scout sent in capture order.

    The run's own deliveries are the slots, see ``baseline.capture_order``.
    A run with a bank capacity gives the baseline a queue of that many
    frames.

    Parameters:
        - run (RunRecord): the run

    Return: mission time of delivery by frame id, holding only the frames that are delivered
    """
    frames = list(run.frames.values())
    slots = [frame.delivered_s for frame in frames if frame.delivered_s is not None]
    arrivals = capture_order([frame.t_s for frame in frames], slots, run.bank_cap)
    return {frame.id: at for frame, at in zip(frames, arrivals, strict=True) if at is not None}


def downtime(run: RunRecord, start: float, end: float) -> float:
    """
    Seconds the link was down between two mission times.

    Reads the link's history as far as it goes: a link that is down in its
    last entry stays down. A slow link is up.

    Parameters:
        - run (RunRecord): the run
        - start (float): mission time the span begins
        - end (float): mission time it ends

    Return: seconds of the span during which the link was down
    """
    total = 0.0
    for index, (since, up, _) in enumerate(run.link):
        until = run.link[index + 1][0] if index + 1 < len(run.link) else end
        if not up:
            total += max(0.0, min(until, end) - max(since, start))
    return total


def _target(
    run: RunRecord, sighting: Sighting, arrivals: dict[int, float] | None = None
) -> dict[str, Any] | None:
    seen = [run.frames[number] for number in sighting.frames if number in run.frames]
    if not seen:
        return None
    # The sighting's own class must have been asked for: a car beside a wanted person is
    # on a positive frame without being a target itself.
    positive = [frame for frame in seen if sighting.label in frame.queried]
    counted = positive if positive else seen
    found = [frame.t_s for frame in positive if frame.detection]
    arrived = [frame for frame in counted if frame.delivered_s is not None]
    delivered_s = min((frame.delivered_s for frame in arrived), default=None)
    shown = max(arrived or counted, key=lambda frame: frame.priority)
    first_s = seen[0].t_s
    row = {
        "id": sighting.id,
        "label": sighting.label,
        "first_s": first_s,
        "last_s": seen[-1].t_s,
        "frames": len(seen),
        "relevant": bool(positive),
        "found": bool(found),
        "found_s": min(found, default=None),
        "delivered": delivered_s is not None,
        "delivered_s": delivered_s,
        "evicted": not arrived and all(frame.evicted_s is not None for frame in counted),
        "delay_s": None if delivered_s is None else delivered_s - first_s,
        "delay_up_s": None
        if delivered_s is None
        else delivered_s - first_s - downtime(run, first_s, delivered_s),
        "frame_id": shown.id,
    }
    if arrivals is not None:
        at = min((arrivals[frame.id] for frame in counted if frame.id in arrivals), default=None)
        row["baseline_delivered_s"] = at
        row["baseline_delay_s"] = None if at is None else at - first_s
    return row


def target_counts(run: RunRecord, mission: Mission) -> dict[str, int]:
    """
    How many relevant sightings were seen, found and delivered so far.

    Parameters:
        - run (RunRecord): the run so far
        - mission (Mission): the mission it flies

    Return: counts under "seen", "found" and "delivered"
    """
    relevant = [row for row in targets(run, mission) if row["relevant"]]
    return {
        "seen": len(relevant),
        "found": sum(row["found"] for row in relevant),
        "delivered": sum(row["delivered"] for row in relevant),
    }


def _ratio(part: float, whole: float) -> float | None:
    return part / whole if whole else None


def _median(values: Sequence[float]) -> float | None:
    ordered = sorted(values)
    return ordered[(len(ordered) - 1) // 2] if ordered else None


def _percentile(values: Sequence[float], percent: float) -> float | None:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percent / 100 * len(ordered)) - 1)] if ordered else None


def held_peak(run: RunRecord) -> int:
    """
    The most image data the scout held undelivered at one moment, in bytes.

    A frame is held from its capture until its receipt arrives or the
    bank's capacity removes it, and to the end of the run otherwise.

    Parameters:
        - run (RunRecord): the run

    Return: the peak, 0 for a run that recorded no image sizes
    """
    changes = []
    for frame in run.frames.values():
        changes.append((frame.t_s, frame.stored_bytes))
        gone = frame.delivered_s if frame.delivered_s is not None else frame.evicted_s
        if gone is not None:
            changes.append((gone, -frame.stored_bytes))
    held = peak = 0
    for _, change in sorted(changes):  # at one moment, what leaves is counted before what comes
        held += change
        peak = max(peak, held)
    return peak


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or precision + recall == 0:
        return None
    return 2 * precision * recall / (precision + recall)


def tagging(run: RunRecord, rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """
    Precision, recall, F1 and accuracy of the tagger's detections, per frame and per target.

    Only frames tagged under a query that maps to a class are counted. Per
    frame, a detection is a frame whose priority reached the threshold
    when it was tagged. Per target, recall is relevant sightings found over
    relevant sightings, and precision is encounters holding a positive
    frame over encounters, an encounter being detections at most
    ``ENCOUNTER_GAP`` seconds apart. A ratio with a zero denominator is
    None.

    Parameters:
        - run (RunRecord): the run
        - rows (Sequence[dict[str, Any]]): the run's rows from ``targets``

    Return: the tagging block, or None when no frame was tagged under a query with ground
        truth
    """
    known = sorted((f for f in run.frames.values() if f.known), key=lambda f: f.t_s)
    if not known:
        return None
    tp = sum(f.detection and f.positive for f in known)
    fp = sum(f.detection and not f.positive for f in known)
    fn = sum(not f.detection and f.positive for f in known)
    tn = len(known) - tp - fp - fn
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)

    encounters, real, last, holds = 0, 0, None, False
    for frame in known:
        if not frame.detection:
            continue
        if last is None or frame.t_s - last > ENCOUNTER_GAP:
            real += holds
            encounters += 1
            holds = False
        holds = holds or frame.positive
        last = frame.t_s
    real += holds
    relevant = [row for row in rows if row["relevant"]]
    found = sum(row["found"] for row in relevant)
    target_precision, target_recall = _ratio(real, encounters), _ratio(found, len(relevant))
    return {
        "frame": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "f1": _f1(precision, recall),
            "accuracy": _ratio(tp + tn, len(known)),
            "accuracy_if_all_empty": _ratio(tn + fp, len(known)),
        },
        "target": {
            "sightings": len(relevant),
            "found": found,
            "encounters": encounters,
            "real": real,
            "precision": target_precision,
            "recall": target_recall,
            "f1": _f1(target_precision, target_recall),
        },
    }


def outages(run: RunRecord) -> tuple[int, float]:
    """
    How often and for how long the link was down during the run.

    Parameters:
        - run (RunRecord): the run

    Return: number of outages and their total seconds, within the run's duration
    """
    spans = _outage_spans(run)
    return len(spans), sum(end - start for start, end in spans)


def _outage_spans(run: RunRecord) -> list[tuple[float, float]]:
    spans = []
    changes = [*run.link, (run.duration_s, True, None)]
    for (start, up, _), (end, _, _) in zip(changes, changes[1:], strict=False):
        start, end = min(start, run.duration_s), min(end, run.duration_s)
        if not up and end > start:
            spans.append((start, end))
    return spans


def outage_rows(run: RunRecord) -> list[dict[str, Any]]:
    """
    Each outage of the run, with how long the scout took to notice it and to resume.

    ``noticed_after_s`` runs from the link going down to the first chart
    point that shows the scout disconnected, so it is as fine as the
    points, about a second. It is None when the scout never noticed before
    the link returned, or already believed itself disconnected.
    ``resumed_after_s`` runs from the link returning to the next receipt,
    and is None when none arrived before the next outage or the run's end.

    Parameters:
        - run (RunRecord): the run

    Return: one row per outage, in time order, within the run's duration
    """
    spans = _outage_spans(run)
    receipts = sorted(f.delivered_s for f in run.frames.values() if f.delivered_s is not None)
    rows = []
    for index, (start, end) in enumerate(spans):
        before = [point for point in run.points if point["t_s"] < start]
        knew = bool(before) and before[-1].get("scout") == "DISCONNECTED"
        noticed = next(
            (
                point["t_s"]
                for point in run.points
                if start <= point["t_s"] <= end and point.get("scout") == "DISCONNECTED"
            ),
            None,
        )
        resumed = next((at for at in receipts if at >= end), None)
        limit = spans[index + 1][0] if index + 1 < len(spans) else run.duration_s
        open_ended = end >= run.duration_s
        rows.append(
            {
                "start_s": start,
                "end_s": end,
                "noticed_after_s": None if knew or noticed is None else noticed - start,
                "resumed_after_s": None
                if open_ended or resumed is None or resumed > limit
                else resumed - end,
            }
        )
    return rows


def summary(run: RunRecord, mission: Mission) -> dict[str, Any]:
    """
    The run as the list of earlier runs shows it.

    Parameters:
        - run (RunRecord): the run
        - mission (Mission): the mission it flew

    Return: a RunSummary, JSON-ready
    """
    counts = target_counts(run, mission)
    return {
        "id": run.id,
        "started_at": run.started_at,
        "mission": mission.id,
        "mission_name": mission.name,
        "video": mission.video or mission.id,
        "group": mission.group or mission.name,
        "clip": None
        if mission.clip is None
        else {"start_s": mission.clip[0], "end_s": mission.clip[1]},
        "profile": run.profile,
        "seed": run.seed,
        "adaptive_window": run.adaptive_window,
        "encoder": run.encoder,
        "encoder_name": run.encoder_name,
        "bank_cap": run.bank_cap,
        "query": list(run.query),
        "duration_s": round(run.duration_s),
        "ended": run.ended,
        "error": run.error,
        "targets_present": counts["seen"],
        "targets_delivered": counts["delivered"],
    }


def build(run: RunRecord, mission: Mission) -> dict[str, Any]:
    """
    Compute the debrief of a run.

    ``bytes_all_frames`` is an ESTIMATE: the mean wire size of the frames
    that were sent, times the frames tagged. Frames never sent were never
    encoded, so their true size is unknown. ``baseline`` is the same run
    replayed in capture order, see ``baseline_arrivals``. Its delays are
    taken over the targets this run delivered: ``targets_missed`` counts
    those the baseline never delivers, and a median or worst delay that
    falls on one of them is None. The outage lags in the headline are
    medians over ``outage_rows``. ``bytes_delivered`` is the wire size of
    the frames that arrived; what ``bytes_sent`` holds beyond it was spent
    on frames cut off before their receipt, plus a little framing.
    ``scout`` is the run's ``vitals``.

    Parameters:
        - run (RunRecord): the finished run
        - mission (Mission): the mission it flew

    Return: the Debrief, JSON-ready
    """
    arrivals = baseline_arrivals(run)
    rows = targets(run, mission, arrivals)
    relevant = [row for row in rows if row["relevant"]]
    delays = sorted(row["delay_s"] for row in relevant if row["delay_s"] is not None)
    delays_up = sorted(row["delay_up_s"] for row in relevant if row["delay_up_s"] is not None)
    # Delays are compared over the targets the run delivered, so a baseline that never
    # delivers one of them cannot look quicker for having skipped it.
    naive = sorted(
        math.inf if row["baseline_delay_s"] is None else row["baseline_delay_s"]
        for row in relevant
        if row["delay_s"] is not None
    )
    naive_median = _median(naive)
    lags = outage_rows(run)
    tag_times = [frame.tag_ms for frame in run.frames.values() if frame.tag_ms is not None]
    sent = [run.frames[number] for number in run.deliveries]
    sizes = [frame.bytes for frame in sent if frame.bytes]
    mean_size = sum(sizes) / len(sizes) if sizes else 0.0
    outage_count, outage_s = outages(run)
    evicted = [frame for frame in run.frames.values() if frame.evicted_s is not None]
    left = [
        frame
        for frame in run.frames.values()
        if frame.delivered_s is None and frame.evicted_s is None
    ]
    queried = {label for frame in run.frames.values() for label in frame.queried}

    classes = []
    for label in mission.classes:
        mine = [row for row in rows if row["label"] == label]
        holding = [frame for frame in run.frames.values() if label in frame.truth]
        classes.append(
            {
                "label": label,
                "queried": label in queried,
                "sightings": len(mine),
                "sightings_delivered": sum(row["delivered"] for row in mine),
                "frames": len(holding),
                "frames_sent": sum(frame.delivered_s is not None for frame in holding),
            }
        )
    return {
        "run": summary(run, mission),
        "headline": {
            "has_truth": any(frame.known for frame in run.frames.values()),
            "targets_present": len(relevant),
            "targets_found": sum(row["found"] for row in relevant),
            "targets_delivered": len(delays),
            "delay_median_s": _median(delays),
            "delay_worst_s": delays[-1] if delays else None,
            "delay_up_median_s": _median(delays_up),
            "delay_up_worst_s": delays_up[-1] if delays_up else None,
            "frames_captured": run.frames_captured,
            "frames_tagged": len(run.frames),
            "frames_delivered": len(sent),
            "frames_stranded": run.frames_stranded,
            "frames_stranded_positive": sum(frame.positive for frame in left),
            "targets_stranded": sum(
                not row["delivered"] and not row["evicted"] for row in relevant
            ),
            "targets_stranded_found": sum(
                row["found"] and not row["delivered"] and not row["evicted"] for row in relevant
            ),
            "frames_evicted": len(evicted),
            "frames_evicted_positive": sum(frame.positive for frame in evicted),
            "targets_evicted": sum(row["evicted"] for row in relevant),
            "targets_evicted_found": sum(row["found"] and row["evicted"] for row in relevant),
            "bytes_sent": run.bytes_sent,
            "bytes_delivered": sum(frame.bytes for frame in sent),
            "avg_kbps": round(run.bytes_sent * 8 / 1000 / run.duration_s) if run.duration_s else 0,
            "bytes_all_frames": round(mean_size * len(run.frames)),
            "bytes_all_frames_estimated": True,
            "bank_peak": max((point.get("bank", 0) for point in run.points), default=0),
            "held_peak_bytes": held_peak(run),
            "tag_ms_median": _median(tag_times),
            "tag_ms_p95": _percentile(tag_times, 95),
            "outages": outage_count,
            "outage_s": round(outage_s),
            "outage_noticed_s": _median(
                [row["noticed_after_s"] for row in lags if row["noticed_after_s"] is not None]
            ),
            "outage_resumed_s": _median(
                [row["resumed_after_s"] for row in lags if row["resumed_after_s"] is not None]
            ),
        },
        "baseline": {
            "order": "capture",
            "targets_delivered": sum(row["baseline_delivered_s"] is not None for row in relevant),
            "targets_missed": sum(delay == math.inf for delay in naive),
            "delay_median_s": None if naive_median == math.inf else naive_median,
            "delay_worst_s": None if not naive or naive[-1] == math.inf else naive[-1],
            "frames_delivered": len(arrivals),
        },
        "outage_rows": lags,
        "scout": run.vitals,
        "points": run.points,
        "queries": [query.message() for query in run.queries],
        "deliveries": [
            {
                "id": frame.id,
                "t_s": frame.t_s,
                "delivered_s": frame.delivered_s,
                "from": frame.sent_from,
                "priority": frame.priority,
                "bytes": frame.bytes,
                "truth": list(frame.truth),
                "target": frame.positive,
            }
            for frame in sent
        ],
        "targets": rows,
        "classes": classes,
        "tagging": tagging(run, rows),
        "labels_note": LABELS_NOTE,
        "downloads": {
            "log": f"/api/runs/{run.id}/log.csv",
            "debrief": f"/api/runs/{run.id}/debrief",
        },
    }
