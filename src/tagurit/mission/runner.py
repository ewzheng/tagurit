"""
Fly one mission at a time through the real pipeline, and say what is happening while it flies.

``MissionRunner`` owns the demo's moving parts for as long as the server
lives: the taggers, loaded once and kept; the emulated link; the query
channel's two ends. A run replays a mission's frames on the camera's
schedule into ``tagurit.orchestrator.run``, exactly as a camera would feed
it, so tagging, queueing, banking, sending and retrying are the real
system's. The runner only watches: it wraps the tagger to note what each
frame scored, follows the client's report events to see where each frame
is, polls the link profile and applies it to the relay, and turns all of
that into the state and chart points the page draws and the record the
debrief is computed from. A run ends when the mission's last frame has been
captured: nothing is drained afterwards, and whatever is still on the scout
then is counted as left there. A run can also be stopped or reset at any
moment. Either way the link is put back up first, so the client's
connections close at once, and nothing that arrives after that is counted.

The runner never reaches into the client: it reads the scheduler's public
counts and the report text, as ``sim.pipeline_view`` does. Tagging runs in
the orchestrator's worker thread, so ``Recorder`` only adds records and
appends to lists there, and everything else happens on the event loop.
"""

from __future__ import annotations

import asyncio
import csv
import dataclasses
import datetime
import functools
import json
import math
import re
import threading
import time
import traceback
from collections import deque
from collections.abc import AsyncIterator, Callable, Sequence
from pathlib import Path
from typing import Any

from tagurit import orchestrator
from tagurit.client.frame_scheduler import FrameScheduler
from tagurit.mission import debrief, profiles
from tagurit.mission.catalogue import Mission
from tagurit.mission.debrief import FrameRecord, QueryRecord, RunRecord
from tagurit.mission.link import Link, LinkState
from tagurit.mission.query import QueryOperator, QueryScout, QueryStatus
from tagurit.mission.vitals import Vitals, summarise
from tagurit.protocol import ImageFrame
from tagurit.shared.telemetry import EventLog
from tagurit.tagging.order import next_frame

ARRIVE = re.compile(r"\bFrame (\d+) -> (live|bank)\b")
MIGRATE = re.compile(r"\bFrame (\d+) live -> bank\b")
SUBMIT = re.compile(r"\bFrame (\d+) from (live|bank)\b.*\bwire=(\d+)B")
FRAME_ID = re.compile(r"\bFrame (\d+)\b")
ATTEMPT = re.compile(r"\bAttempt (\d+)\b")

STATE_INTERVAL = 0.25  # seconds between state messages
POINT_INTERVAL = 1.0  # seconds between chart points
RATE_WINDOW = 2.0  # seconds the "crossing now" rate is averaged over
AWAITING_SECONDS = 1.5  # a receipt later than this shows as awaited, not as sending
RESENDING_SECONDS = 3.0  # how long a resend stays on show
BANK_HEAD = 6
LIVE_HEAD = 6
DELIVERED_SHOWN = 8
EVENTS_FILE = "events.csv"
FRAMES_FILE = "frames.csv"
LINK_FILE = "link.csv"
DEBRIEF_FILE = "debrief.json"
RUN_FILE = "run.json"


class Recorder:
    """
    Tag through the real tagger and write down what each frame scored.

    Implements ``orchestrator.RetargetableTagger``. ``tag`` and ``rescore``
    run in a worker thread, one call at a time, while the event loop reads
    the records they add. After ``close`` nothing more is recorded, since a
    frame being tagged when a run stops still finishes. Every call into the
    tagger holds ``lock``, which the runner also holds while it prepares
    the tagger for the next run, so that frame cannot land in the next
    run's novelty window.

    Parameters:
        - tagger (Any): a ``tagging.Tagger`` whose query can change
        - run (RunRecord): MUTATED, gains one ``FrameRecord`` per tagged frame
        - mission (Mission): the mission being flown
        - size (tuple[int, int]): frame width and height, pixels
        - lock (threading.Lock | None): held around every call into the tagger; None makes
          one of its own
    """

    def __init__(
        self,
        tagger: Any,
        run: RunRecord,
        mission: Mission,
        size: tuple[int, int],
        lock: threading.Lock | None = None,
    ) -> None:
        self._tagger = tagger
        self._lock = threading.Lock() if lock is None else lock
        self._run = run
        self._mission = mission
        self._size = size
        self._closed = False
        self.active: tuple[str, ...] = run.query
        self.classes = debrief.classes_for(run.query, mission.classes)
        self.detections: deque[float] = deque()  # capture times, emptied by the runner's tick
        self.latest: int | None = None

    def close(self) -> None:
        """
        Stop recording.

        Return: void
        """
        self._closed = True

    def tag(self, frame_id: int, timestamp: float, image_bytes: bytes) -> ImageFrame:
        """
        Score one image and record its priority, best tile and ground truth.

        Parameters:
            - frame_id (int): the frame's number in the mission
            - timestamp (float): capture time in seconds since the Unix epoch
            - image_bytes (bytes): encoded image

        Return: the tagged frame
        """
        with self._lock:
            began = time.perf_counter()
            result = self._tagger.score(image_bytes, remember=True)
            spent = time.perf_counter() - began
        best = max(zip(result.tile_scores, result.tiles, strict=True), key=lambda pair: pair[0])[1]
        width, height = self._size
        frame = self._mission.frame(frame_id)
        threshold = self._tagger.detection
        record = FrameRecord(
            id=frame_id,
            t_s=frame.t,
            priority=result.priority,
            detection=threshold is not None and result.priority >= threshold,
            tile=(best.left / width, best.top / height, best.size / width, best.size / height),
            truth=tuple(sorted(frame.labels)),
            queried=self.classes,
            known=bool(self.classes),
            tag_ms=round(spent * 1000, 1),  # as the frame table keeps it
            stored_bytes=len(image_bytes),
        )
        if not self._closed:
            self._run.frames[frame_id] = record
            self.latest = frame_id
            if record.detection:
                self.detections.append(frame.t)
        return ImageFrame(frame_id, timestamp, image_bytes, result.priority, result.kept)

    def set_targets(self, phrases: Sequence[str]) -> None:
        """
        Switch the tagger's query for the frames tagged from now on.

        Parameters:
            - phrases (Sequence[str]): the new query phrases

        Return: void
        """
        with self._lock:
            self._tagger.set_targets(phrases)
        self.active = tuple(phrases)
        self.classes = debrief.classes_for(phrases, self._mission.classes)

    def rescore(self, frames: Sequence[ImageFrame]) -> dict[int, float]:
        """
        Rescore waiting frames under the current query and record their new priorities.

        Whether a frame counted as a detection stays as it was when it was
        tagged; only the priority shown and the bank's order change.

        Parameters:
            - frames (Sequence[ImageFrame]): frames this recorder tagged

        Return: frame ID to new priority
        """
        with self._lock:
            priorities = dict(self._tagger.rescore(frames))
        if not self._closed:
            for frame_id, priority in priorities.items():
                if frame_id in self._run.frames:
                    self._run.frames[frame_id].priority = priority
        return priorities


class Flight:
    """
    The state of the run in progress or just ended; the runner's working memory for one run.

    Parameters:
        - run (RunRecord): the record being written
        - mission (Mission): the mission flown
        - plan (Any): the link profile, with ``state_at`` and ``detection``
        - recorder (Recorder): the tagging wrapper
        - started (float): ``time.monotonic()`` at take-off
        - bytes_before (int): the link's upward byte count at take-off
    """

    def __init__(
        self,
        run: RunRecord,
        mission: Mission,
        plan: Any,
        recorder: Recorder,
        started: float,
        bytes_before: int,
    ) -> None:
        self.run = run
        self.mission = mission
        self.plan = plan
        self.recorder = recorder
        self.started = started
        self.bytes_before = bytes_before
        self.phase = "running"
        self.task: asyncio.Task[None] | None = None
        self.scheduler: FrameScheduler | None = None
        self.scout = ("STARTING", 0.0)  # what the scout believes, and since when
        self.lanes: dict[int, str] = {}  # frame id to "live", "bank", "inflight" or "sent"
        self.link_since = 0.0
        self.landed_at: float | None = None  # mission time the last frame was captured
        self.over_at: float | None = (
            None  # mission time the run was ended; later events are ignored
        )
        self.cap_kbps: float | None = None  # a cap set by hand over a profile that is not manual
        self.pending: QueryRecord | None = None
        self.rates: deque[tuple[float, int]] = deque()
        self.next_point = 0.0
        self.counts = {"seen": 0, "found": 0, "delivered": 0}
        self.debrief: dict[str, Any] | None = None
        self.event_log: EventLog | None = None
        self.landed = False  # the mission's end ended the run, not the operator
        self.error: str | None = None
        # The client's sending, as its events tell it: for the transmission indicator.
        self.attempt = 0  # connection attempts so far
        self.ready = False  # whether the connection in use has been accepted
        self.was_ready = False  # whether any connection has been
        self.trying = False  # whether a connection attempt is under way
        self.sent_at: dict[int, float] = {}  # frames awaiting a receipt, and since when
        self.resent = 0  # frames sent again after a lost connection
        self.resent_at: float | None = None
        self.resending = 0  # frames in the burst of resends on show


class MissionRunner:
    """
    Run missions one at a time and broadcast their state.

    ``start`` begins the background tick that polls the link profile and
    sends state; ``fly`` takes off; ``stop`` ends the run and keeps its
    debrief; ``reset`` returns to idle. ``listeners`` are called with every
    state and point message, as JSON-ready mappings. Everything MUST be
    called from the event loop the runner was started on.

    Parameters:
        - missions (dict[str, Mission]): the missions that can be flown
        - link (Link): the emulated link the client's traffic crosses
        - scout (QueryScout): the scout's end of the query channel
        - operator (QueryOperator): the operator's end of the query channel
        - runs (Path): folder the run logs and debriefs are written to
        - load (Callable[[Path], Any]): loads a tagger bundle; called once per bundle
        - speed (float): replay speed; anything but 1 is for development only, since the
          client's timeouts stay in real time
        - hardware (bool): whether the hardware H.264 encoder passed its probe on this
          machine; see ``hardware_available``
        - vitals (Vitals | None): the sampler of the scout's power, memory and GPU load;
          None makes one, which samples only where the machine has ``tegrastats``
    """

    def __init__(
        self,
        missions: dict[str, Mission],
        link: Link,
        scout: QueryScout,
        operator: QueryOperator,
        runs: Path,
        load: Callable[[Path], Any],
        speed: float = 1.0,
        hardware: bool = False,
        vitals: Vitals | None = None,
    ) -> None:
        if speed <= 0:
            raise ValueError(f"speed must be positive, got {speed}")
        self.missions = missions
        self.link = link
        self._scout = scout
        self._operator = operator
        self._runs = runs
        self._load = load
        self._speed = speed
        self._hardware = hardware
        self._vitals = Vitals() if vitals is None else vitals
        self._taggers: dict[Path, Any] = {}
        self._loading = asyncio.Lock()  # one bundle in memory at a time while loading
        self._tagging = threading.Lock()  # held around every call into a tagger
        self._flight: Flight | None = None
        self._ticker: asyncio.Task[None] | None = None
        self._busy = asyncio.Lock()
        self.listeners: set[Callable[[dict[str, Any]], None]] = set()
        operator.on_status = self._query_status

    # ---- lifecycle ----------------------------------------------------------------------

    async def start(self) -> None:
        """
        Begin sending state messages. Call once, before anything else.

        Return: void
        """
        self._ticker = asyncio.create_task(self._tick())
        await self._vitals.start()

    async def close(self) -> None:
        """
        Stop the run in progress, if any, and the state messages.

        Return: void
        """
        await self.reset()
        if self._ticker is not None:
            self._ticker.cancel()
            await asyncio.gather(self._ticker, return_exceptions=True)
        await self._vitals.close()

    async def tagger(self, bundle: Path) -> Any:
        """
        The tagger for a bundle, loaded in a worker thread the first time it is asked for.

        Callers that ask while it loads wait for that load instead of starting another.

        Parameters:
            - bundle (Path): the bundle directory

        Return: the tagger
        """
        async with self._loading:
            if bundle not in self._taggers:
                self._taggers[bundle] = await asyncio.to_thread(self._load, bundle)
        return self._taggers[bundle]

    @property
    def encoders(self) -> list[dict[str, Any]]:
        """
        The H.264 encoders a mission can be flown with, and whether each can be used here.

        Return: the hardware and the software encoder, as the setup screen lists them
        """
        return [
            {"id": "hardware", "name": "Hardware", "available": self._hardware},
            {"id": "software", "name": "Software", "available": True},
        ]

    @property
    def default_encoder(self) -> str:
        """
        The encoder a mission uses when none is asked for.

        Return: "hardware" where it is available, else "software"
        """
        return "hardware" if self._hardware else "software"

    @property
    def points(self) -> list[dict[str, Any]]:
        """
        The chart points of the current run, oldest first.

        Return: the points, empty when idle
        """
        return self._flight.run.points if self._flight else []

    @property
    def run_id(self) -> str | None:
        """
        The id of the current run.

        Return: the id, or None when idle
        """
        return self._flight.run.id if self._flight else None

    @property
    def mission_id(self) -> str | None:
        """
        The mission of the current run.

        Return: the mission id, or None when idle
        """
        return self._flight.run.mission if self._flight else None

    @property
    def debrief(self) -> dict[str, Any] | None:
        """
        The debrief of the current run, once it has ended.

        Return: the debrief, or None
        """
        return self._flight.debrief if self._flight else None

    async def fly(
        self,
        mission: str,
        profile: str,
        seed: int,
        query: Sequence[str],
        adaptive_window: bool,
        encoder: str | None = None,
        bank_cap: int | None = None,
    ) -> str:
        """
        Take off: start a run of a mission under a link profile.

        A run already in the air, an unknown mission, profile or encoder,
        an encoder that is not available on this machine, an empty query,
        or a bank cap that is not a positive whole number RAISES ValueError.

        Parameters:
            - mission (str): mission id
            - profile (str): link profile id
            - seed (int): the profile's seed
            - query (Sequence[str]): the phrases the scout starts out looking for
            - adaptive_window (bool): use adaptive flow control instead of a fixed window
            - encoder (str | None): "hardware" or "software"; None uses ``default_encoder``
            - bank_cap (int | None): most frames the scout's bank may hold; None is no limit

        Return: the new run's id
        """
        async with self._busy:
            if self._flight is not None and self._flight.phase != "ended":
                raise ValueError("a mission is already in flight; stop or reset it first")
            if mission not in self.missions:
                raise ValueError(f"unknown mission {mission!r}")
            phrases = tuple(phrase.strip() for phrase in query if phrase.strip())
            if not phrases:
                raise ValueError("the first query needs at least one phrase")
            if bank_cap is not None and (type(bank_cap) is not int or bank_cap < 1):
                raise ValueError(f"the bank cap must be a positive whole number, got {bank_cap!r}")
            encoder = self.default_encoder if encoder is None else encoder
            usable = {entry["id"]: entry["available"] for entry in self.encoders}
            if encoder not in usable:
                raise ValueError(f"unknown encoder {encoder!r}; choose hardware or software")
            if not usable[encoder]:
                raise ValueError(f"the {encoder} encoder is not available on this scout")
            flown = self.missions[mission]
            horizon = flown.duration_s + flown.interval_s  # mission seconds
            plan = profiles.make(profile, seed, horizon)
            tagger = await self.tagger(flown.bundle)
            await asyncio.to_thread(self._prepare, tagger, phrases)

            now = datetime.datetime.now()
            run = RunRecord(
                id=_free_id(self._runs, now.strftime("%Y%m%d-%H%M%S")),
                started_at=now.isoformat(timespec="seconds"),
                mission=mission,
                profile=profile,
                seed=seed,
                adaptive_window=adaptive_window,
                query=phrases,
                threshold=tagger.detection if tagger.detection is not None else 1.0,
                queries=[QueryRecord(0, phrases, 0.0, 0.0, 1)],
                encoder=encoder,
                bank_cap=bank_cap,
            )
            floor = 0
            if self._operator.connected:
                floor = await self._operator.reset()
            self._scout.begin(floor)
            folder = self._runs / run.id
            folder.mkdir(parents=True, exist_ok=False)
            size = await asyncio.to_thread(_frame_size, flown)
            recorder = Recorder(tagger, run, flown, size, self._tagging)
            flight = Flight(run, flown, plan, recorder, time.monotonic(), self.link.bytes_up)
            flight.event_log = EventLog(folder / EVENTS_FILE)
            self._apply_link(flight, 0.0)
            bank_order = None
            if tagger.detection is not None:
                bank_order = functools.partial(next_frame, threshold=tagger.detection)
            self._flight = flight
            for listener in list(self.listeners):
                listener({"type": "hello", "run_id": run.id, "points": []})
            flight.task = asyncio.create_task(self._fly(flight, bank_order, tagger.detection))
            return run.id

    def _prepare(self, tagger: Any, phrases: tuple[str, ...]) -> None:
        # Waits for a frame the run before is still scoring, which would otherwise be
        # remembered into the window this empties.
        with self._tagging:
            tagger.reset()
            tagger.set_targets(phrases)

    async def _fly(self, flight: Flight, bank_order: Any, threshold: float | None) -> None:
        run = flight.run
        how = "completed"
        try:
            await orchestrator.run(
                self._replay(flight),
                flight.recorder,
                functools.partial(self._report, flight),
                send_interval=0.0,
                bank_order=bank_order,
                missions=self._scout.changes(),
                adaptive_window=run.adaptive_window,
                encoder=run.encoder,
                event_log=flight.event_log,
                bank_capacity=run.bank_cap,
                detection_threshold=threshold,
            )
        except asyncio.CancelledError:
            how = "completed" if flight.landed else "stopped"
        except Exception as error:  # the run is over either way; keep the server and say why
            how = "failed"
            flight.error = run.error = f"{type(error).__name__}: {error}"
            traceback.print_exc()
        finally:
            self._finish(flight, how)

    async def _replay(self, flight: Flight) -> AsyncIterator[bytes]:
        """
        Release the mission's frames on the camera's schedule, then mark the flight over.

        Parameters:
            - flight (Flight): the run, MUTATED when the last frame has been released

        Return: asynchronous iterator of encoded images
        """
        mission = flight.mission
        for frame in mission.frames:
            wait = flight.started + frame.t / self._speed - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            flight.run.frames_captured += 1
            yield await asyncio.to_thread((mission.folder / frame.file).read_bytes)
        await asyncio.sleep(mission.interval_s / self._speed)
        flight.landed_at = self._clock(flight)

    def _finish(self, flight: Flight, how: str) -> None:
        if flight.phase == "ended":
            return
        run = flight.run
        flight.recorder.close()
        run.duration_s = flight.over_at if flight.over_at is not None else self._clock(flight)
        run.ended = how
        run.bytes_sent = self.link.bytes_up - flight.bytes_before
        run.vitals = summarise(self._vitals.since(flight.started))
        # Counted from the record, which stopped at the end, not from the client winding down.
        run.frames_stranded = sum(
            frame.delivered_s is None and frame.evicted_s is None for frame in run.frames.values()
        )
        flight.counts = debrief.target_counts(run, flight.mission)
        run.points.append(self._point(flight))
        self._record_link(flight, run.duration_s)
        self.link.set_state(LinkState())
        flight.phase = "ended"
        flight.debrief = debrief.build(run, flight.mission)
        if flight.event_log is not None:
            flight.event_log.close()
        _save(self._runs / run.id, flight)

    async def stop(self) -> None:
        """
        End the run now. Its debrief is still built and saved.

        Return: void
        """
        async with self._busy:
            await self._land()

    async def _land(self) -> None:
        flight = self._flight
        if flight is None or flight.phase == "ended" or flight.task is None:
            return
        if flight.over_at is None:
            flight.over_at = self._clock(flight)
        # A connection closes at once over a live link and waits out a timeout over a dead one.
        self.link.set_state(LinkState())
        flight.task.cancel()
        await asyncio.gather(flight.task, return_exceptions=True)

    async def reset(self) -> None:
        """
        Go back to idle from any phase, with the link up and nothing remembered.

        A run in the air is ended first, and its debrief is saved.

        Return: void
        """
        async with self._busy:
            await self._land()
            self._flight = None
            self.link.set_state(LinkState())

    # ---- operator actions ---------------------------------------------------------------

    def set_link(self, mode: str, kbps: float | None = None) -> None:
        """
        Cut, restore or cap the link by hand.

        The manual profile takes all three. Any other profile cuts and
        restores the link itself and takes only "rate": the cap holds while
        that profile has the link up, unless its own cap is tighter. No run
        in the air, or "up" or "down" outside the manual profile, RAISES
        ValueError.

        Parameters:
            - mode (str): "up", "down" or "rate"
            - kbps (float | None): the cap for "rate"; None removes it

        Return: void
        """
        flight = self._flight
        if flight is None or flight.phase == "ended":
            raise ValueError("the link is only set by hand during a mission")
        if isinstance(flight.plan, profiles.Manual):
            flight.plan.set(mode, kbps)
        elif mode == "rate":
            flight.cap_kbps = None if kbps is None else float(kbps)
        else:
            raise ValueError("this profile cuts and restores the link itself; only cap its rate")
        self._apply_link(flight, self._clock(flight))

    def request_query(self, phrases: Sequence[str]) -> None:
        """
        Ask the cloudlet to send the scout a new query.

        No run in the air RAISES ValueError; an unreachable query service
        RAISES ConnectionError.

        Parameters:
            - phrases (Sequence[str]): the new query phrases

        Return: void
        """
        flight = self._flight
        if flight is None or flight.phase == "ended":
            raise ValueError("there is no mission in flight to send a query to")
        cleaned = tuple(phrase.strip() for phrase in phrases if phrase.strip())
        record = QueryRecord(len(flight.run.queries), cleaned, self._clock(flight))
        self._operator.request(cleaned, f"{flight.run.id}:{record.id}")
        flight.run.queries.append(record)
        flight.pending = record

    def _query_status(self, status: QueryStatus) -> None:
        flight = self._flight
        if flight is None or flight.phase == "ended":
            return
        run_id, _, number = status.id.rpartition(":")
        if (
            run_id != flight.run.id
            or not number.isdigit()
            or int(number) >= len(flight.run.queries)
        ):
            return
        record = flight.run.queries[int(number)]
        record.attempts = max(record.attempts, status.attempts)
        if status.delivered and record.delivered_s is None:
            record.delivered_s = self._clock(flight)
            if flight.pending is record:
                flight.pending = None

    # ---- watching the run ---------------------------------------------------------------

    def _clock(self, flight: Flight) -> float:
        return (time.monotonic() - flight.started) * self._speed

    def _report(self, flight: Flight, event: str, detail: str, scheduler: FrameScheduler) -> None:
        """
        Follow one client event: which queue a frame is in, and how large it was on the wire.

        The lanes come from the event text alone, as ``sim.pipeline_view``
        reads them, so the live queue can be shown without reaching into
        the scheduler. A frame sent again after a lost connection stays
        "inflight" throughout, as the scheduler holds it.

        Parameters:
            - flight (Flight): the run, MUTATED
            - event (str): the event name
            - detail (str): the event's text as the client wrote it
            - scheduler (FrameScheduler): kept for its public counts

        Return: void
        """
        if flight.over_at is not None:
            return  # the run has ended; a receipt that still trickles in was not in time
        flight.scheduler = scheduler
        frames = flight.run.frames
        if event == "CONNECT" and (match := ATTEMPT.search(detail)):
            flight.attempt = int(match.group(1))
            flight.ready = False
            flight.trying = True
        elif event == "LINK":
            flight.ready = detail.startswith("Gabriel ready")
            flight.was_ready = flight.was_ready or flight.ready
            if not flight.ready:
                flight.trying = False  # the client closes this connection before it tries again
                flight.sent_at.clear()  # these wait to be sent again
        if event in ("SUBMIT", "RESEND") and (match := FRAME_ID.search(detail)):
            now = self._clock(flight)
            flight.sent_at[int(match.group(1))] = now
            if event == "RESEND":
                recent = flight.resent_at is not None and now - flight.resent_at < RESENDING_SECONDS
                flight.resending = flight.resending + 1 if recent else 1
                flight.resent += 1
                flight.resent_at = now
        elif event == "ACK" and (match := FRAME_ID.search(detail)):
            flight.sent_at.pop(int(match.group(1)), None)
        if event == "ARRIVE" and (match := ARRIVE.search(detail)):
            flight.lanes[int(match.group(1))] = match.group(2)
        elif event == "MIGRATE" and (match := MIGRATE.search(detail)):
            flight.lanes[int(match.group(1))] = "bank"
        elif event in ("SUBMIT", "RESEND") and (match := SUBMIT.search(detail)):
            flight.lanes[int(match.group(1))] = "inflight"
            record = frames.get(int(match.group(1)))
            if record is not None:
                record.sent_from = match.group(2)
                record.bytes = int(match.group(3))
        elif event == "EVICT" and (match := FRAME_ID.search(detail)):
            flight.lanes[int(match.group(1))] = "evicted"
            record = frames.get(int(match.group(1)))
            if record is not None:
                record.evicted_s = self._clock(flight)
        elif event == "ENCODER":
            flight.run.encoder_name = detail  # the backend and quality the client really chose
        elif event == "ACK" and (match := FRAME_ID.search(detail)):
            flight.lanes[int(match.group(1))] = "sent"
            record = frames.get(int(match.group(1)))
            if record is not None and record.delivered_s is None:
                record.delivered_s = self._clock(flight)
                flight.run.deliveries.append(record.id)

    def _apply_link(self, flight: Flight, now: float) -> None:
        if flight.over_at is not None:
            return  # the run is over and the link was opened so the client can close at once
        state = flight.plan.state_at(now)
        cap = flight.cap_kbps
        if cap is not None and state.up and (state.rate_kbps is None or cap < state.rate_kbps):
            state = LinkState(True, cap)  # the operator's cap, where it is the tighter one
        if state != self.link.state or not flight.run.link:
            self.link.set_state(state)
            flight.link_since = now
            self._record_link(flight, now)

    def _record_link(self, flight: Flight, now: float) -> None:
        state = self.link.state
        entry = (round(now, 2), state.up, state.rate_kbps)
        if not flight.run.link or flight.run.link[-1][1:] != entry[1:]:
            flight.run.link.append(entry)

    async def _tick(self) -> None:
        while True:
            try:
                flight = self._flight
                if flight is not None and flight.phase != "ended":
                    self._advance(flight)
                message = self.state()
                for listener in list(self.listeners):
                    listener(message)
            except Exception:  # one bad tick must not freeze the page for the rest of the demo
                traceback.print_exc()
            await asyncio.sleep(STATE_INTERVAL)

    def _advance(self, flight: Flight) -> None:
        now = self._clock(flight)
        recorder = flight.recorder
        while recorder.detections:
            recorder.detections.popleft()
            flight.plan.detection(now)  # the adversary acts when it learns of it, not before
        self._apply_link(flight, now)

        scheduler = flight.scheduler
        believed = scheduler.state.value if scheduler is not None else "STARTING"
        if flight.scout[0] == "STARTING" and believed == "DISCONNECTED":
            believed = "STARTING"  # before the first connection there is nothing to have lost
        if believed != flight.scout[0]:
            flight.scout = (believed, now)

        sent = self.link.bytes_up - flight.bytes_before
        flight.rates.append((time.monotonic(), sent))
        while flight.rates[0][0] < time.monotonic() - RATE_WINDOW:
            flight.rates.popleft()
        if now >= flight.next_point:
            flight.next_point = now + POINT_INTERVAL * self._speed
            flight.counts = debrief.target_counts(flight.run, flight.mission)
            point = self._point(flight)
            flight.run.points.append(point)
            for listener in list(self.listeners):
                listener({"type": "point", **point})
        if flight.landed_at is not None and flight.over_at is None and flight.task is not None:
            # The mission is over: no draining, so what is still on the scout stays there.
            flight.landed = True
            flight.over_at = flight.landed_at
            self.link.set_state(LinkState())  # so the client's connections close at once
            flight.task.cancel()

    def _rate(self, flight: Flight) -> float:
        if len(flight.rates) < 2:
            return 0.0
        (first_at, first), (last_at, last) = flight.rates[0], flight.rates[-1]
        return (last - first) * 8 / 1000 / (last_at - first_at) if last_at > first_at else 0.0

    def _queues(self, flight: Flight) -> dict[str, int]:
        scheduler = flight.scheduler
        if scheduler is None:
            return {"live": 0, "bank": 0, "inflight": 0, "window": 0}
        return {
            "live": scheduler.live_count(),
            "bank": scheduler.stored_count(),
            "inflight": scheduler.inflight_count(),
            "window": scheduler.window_size,
        }

    @staticmethod
    def _live_head(flight: Flight) -> list[dict[str, Any]]:
        """
        The next frames of the live queue, in the order the scheduler would send them.

        That is capture order, with detections ahead of the rest. The
        scheduler is asked, not the events: a frame leaves its live queue
        when it is picked for sending, a moment before the client reports
        the submission.

        Parameters:
            - flight (Flight): the run

        Return: at most ``LIVE_HEAD`` frames, the next to send first
        """
        if flight.scheduler is None:
            return []
        waiting = flight.scheduler.live_order(LIVE_HEAD)
        return _head(flight, "live", waiting)[:LIVE_HEAD]

    def _transmission(self, flight: Flight, now: float) -> dict[str, Any]:
        """
        What the client is doing with the link right now, for the page's indicator.

        "connecting" before the first connection, "lost" from a connection
        being given up until the next attempt starts, "retrying" while
        that attempt is under way, "resending" for a
        moment after frames went out again, "waiting" while the oldest
        unacknowledged frame has been out longer than ``AWAITING_SECONDS``,
        "sending" while any frame awaits its receipt, else "idle".

        Parameters:
            - flight (Flight): the run
            - now (float): mission time

        Return: a JSON-ready mapping
        """
        waits = [now - at for at in flight.sent_at.values()]
        oldest = max(waits, default=0.0)
        resending = flight.resent_at is not None and now - flight.resent_at < RESENDING_SECONDS
        if flight.phase == "ended":
            status = "idle"
        elif not flight.ready:
            if not flight.was_ready and flight.attempt <= 1:
                status = "connecting"
            else:
                status = "retrying" if flight.trying else "lost"
        elif resending:
            status = "resending"
        elif oldest >= AWAITING_SECONDS:
            status = "waiting"
        else:
            status = "sending" if waits else "idle"
        return {
            "status": status,
            "attempt": flight.attempt,
            "unacknowledged": len(waits),
            "waiting_s": round(oldest, 1),
            "resending": flight.resending if resending else 0,
            "resent": flight.resent,
        }

    def _point(self, flight: Flight) -> dict[str, Any]:
        state = self.link.state
        return {
            "t_s": round(self._clock(flight), 2),
            **self._queues(flight),
            "link_up": state.up,
            "kbps": state.rate_kbps,
            "scout": flight.scout[0],
            "sent_kbps": round(self._rate(flight)),
        }

    def state(self) -> dict[str, Any]:
        """
        The state message the page draws, for the run in progress or for idle.

        Return: a JSON-ready State
        """
        flight = self._flight
        link = self.link.state
        if flight is None:
            return {
                "type": "state",
                "run_id": None,
                "phase": "idle",
                "config": None,
                "elapsed_s": 0,
                "duration_s": 0,
                "threshold": 0,
                "error": None,
                "link": {
                    "up": link.up,
                    "kbps": link.rate_kbps,
                    "since_s": 0,
                    "manual": False,
                    "cap_kbps": None,
                },
                "scout": {"state": "STARTING", "since_s": 0},
                "query": {"active": [], "classes": [], "pending": None, "history": []},
                "frame": None,
                "queues": {
                    "live": 0,
                    "bank": 0,
                    "inflight": 0,
                    "window": 0,
                    "bank_cap": None,
                    "bank_flagged": 0,
                },
                "transmission": {
                    "status": "idle",
                    "attempt": 0,
                    "unacknowledged": 0,
                    "waiting_s": 0,
                    "resending": 0,
                    "resent": 0,
                },
                "bank_head": [],
                "live_head": [],
                "delivered": [],
                "traffic": {
                    "bytes": 0,
                    "now_kbps": 0,
                    "avg_kbps": 0,
                    "frames_tagged": 0,
                    "frames_delivered": 0,
                    "frames_evicted": 0,
                },
                "targets": {"seen": 0, "found": 0, "delivered": 0},
            }
        run, recorder = flight.run, flight.recorder
        ended = flight.phase == "ended"
        now = run.duration_s if ended else self._clock(flight)
        frames = run.frames
        latest = frames.get(recorder.latest) if recorder.latest is not None else None
        head: list[int] = []
        if flight.scheduler is not None and not ended:
            head = flight.scheduler.stored_order(BANK_HEAD)
        sent = run.bytes_sent if ended else self.link.bytes_up - flight.bytes_before
        pending = flight.pending
        return {
            "type": "state",
            "run_id": run.id,
            "phase": flight.phase,
            "config": {
                "mission": run.mission,
                "profile": run.profile,
                "seed": run.seed,
                "adaptive_window": run.adaptive_window,
                "encoder": run.encoder,
                "encoder_name": run.encoder_name,
                "bank_cap": run.bank_cap,
            },
            "elapsed_s": round(now, 2),
            "duration_s": round(flight.mission.duration_s),
            "threshold": run.threshold,
            "error": flight.error,
            "link": {
                "up": link.up,
                "kbps": link.rate_kbps,
                "since_s": flight.link_since,
                "manual": isinstance(flight.plan, profiles.Manual),
                # The cap the operator chose, which a profile's own state can undercut.
                "cap_kbps": flight.plan.state.rate_kbps
                if isinstance(flight.plan, profiles.Manual)
                else flight.cap_kbps,
            },
            "scout": {"state": flight.scout[0], "since_s": round(flight.scout[1], 2)},
            "query": {
                "active": list(recorder.active),
                "classes": list(recorder.classes),
                "pending": None
                if pending is None
                else {
                    "id": pending.id,
                    "phrases": list(pending.phrases),
                    "requested_s": pending.requested_s,
                    "attempts": pending.attempts,
                },
                "history": [q.message() for q in run.queries if q.delivered_s is not None],
            },
            "frame": None if latest is None else {**_lean(latest), "tile": list(latest.tile)},
            "queues": {
                **self._queues(flight),
                "bank_cap": run.bank_cap,
                # Banked frames the bank's order sends first: it keeps every frame.
                "bank_flagged": sum(
                    lane == "bank" and number in frames and frames[number].priority >= run.threshold
                    for number, lane in flight.lanes.items()
                ),
            },
            "transmission": self._transmission(flight, now),
            "bank_head": _head(flight, "bank", head)[:BANK_HEAD],
            "live_head": [] if ended else self._live_head(flight),
            "delivered": [
                {
                    **_lean(frames[number]),
                    "delivered_s": frames[number].delivered_s,
                    "from": frames[number].sent_from,
                }
                for number in reversed(run.deliveries[-DELIVERED_SHOWN:])
            ],
            "traffic": {
                "bytes": sent,
                "now_kbps": 0 if ended else round(self._rate(flight)),
                "avg_kbps": round(sent * 8 / 1000 / now) if now > 0 else 0,
                "frames_tagged": len(frames),
                "frames_delivered": len(run.deliveries),
                "frames_evicted": sum(frame.evicted_s is not None for frame in frames.values()),
            },
            "targets": flight.counts,
        }


def hardware_available() -> bool:
    """
    Whether the hardware H.264 encoder works on this machine, by the client's own probe.

    Asks ``client.encoder_selection`` for the hardware encoder, which
    encodes and decodes a test picture, and closes it again at once. A
    machine without it, such as a laptop, is the ordinary case and not an
    error. Blocking; call it off the event loop.

    Return: True when a mission can be flown with hardware encoding
    """
    from tagurit.client.config import IMAGE_CODEC, VIDEO_CRF
    from tagurit.client.encoder_selection import select_encoder

    try:
        selected = select_encoder("hardware", IMAGE_CODEC, VIDEO_CRF)
    except (RuntimeError, ValueError, OSError, ImportError):
        return False
    selected.close()
    return selected.backend == "hardware"


def _head(flight: Flight, queue: str, waiting: Sequence[int]) -> list[dict[str, Any]]:
    """
    The frames a queue's strip shows: those it has handed to the link, then those waiting.

    A frame the scout picked from the queue stays at its head until its
    receipt arrives. ``in_flight`` marks those, and ``sending`` the ones
    awaiting a receipt on a connection that is up; after a connection is
    lost they are held to be sent again, and ``sending`` is False.

    Parameters:
        - flight (Flight): the run
        - queue (str): "live" or "bank"
        - waiting (Sequence[int]): IDs of the queue's waiting frames, next to send first

    Return: the frames, as the page takes them
    """
    frames = flight.run.frames
    picked = [
        number
        for number, lane in flight.lanes.items()
        if lane == "inflight" and number in frames and frames[number].sent_from == queue
    ]
    # Those being sent, in the order they went out; then those held to go again, which the
    # client resends highest priority first.
    picked.sort(
        key=lambda number: (
            flight.sent_at.get(number, math.inf),
            -frames[number].priority,
            number,
        )
    )
    held = [
        {**_lean(frames[number]), "in_flight": True, "sending": number in flight.sent_at}
        for number in picked
    ]
    rest = [
        {**_lean(frames[number]), "in_flight": False, "sending": False}
        for number in waiting
        if number in frames
    ]
    return [*held, *rest]


def _lean(frame: FrameRecord) -> dict[str, Any]:
    return {
        "id": frame.id,
        "t_s": frame.t_s,
        "priority": frame.priority,
        "detection": frame.detection,
        "truth": list(frame.truth),
    }


def _frame_size(mission: Mission) -> tuple[int, int]:
    """
    Width and height of the mission's frames, read from the first one.

    Parameters:
        - mission (Mission): the mission

    Return: width and height in pixels
    """
    import cv2

    image = cv2.imread(str(mission.folder / mission.frames[0].file))
    if image is None:
        raise ValueError(f"could not read {mission.folder / mission.frames[0].file}")
    return image.shape[1], image.shape[0]


def _save(folder: Path, flight: Flight) -> None:
    """
    Write a finished run's debrief, per-frame table and link history beside its event log.

    Parameters:
        - folder (Path): the run's folder
        - flight (Flight): the finished run

    Return: void
    """
    run = flight.run
    (folder / DEBRIEF_FILE).write_text(json.dumps(flight.debrief), encoding="utf-8")
    scalars = {
        key: value
        for key, value in dataclasses.asdict(run).items()
        if key not in ("frames", "link")
    }
    (folder / RUN_FILE).write_text(json.dumps(scalars), encoding="utf-8")
    with (folder / FRAMES_FILE).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "frame",
                "file",
                "captured_s",
                "priority",
                "detection",
                "classes",
                "queried",
                "known",
                "positive",
                "delivered_s",
                "sent_from",
                "wire_bytes",
                "tile",
                "evicted_s",
                "tag_ms",
                "stored_bytes",
            ]
        )
        for record in sorted(run.frames.values(), key=lambda record: record.id):
            writer.writerow(
                [
                    record.id,
                    flight.mission.frame(record.id).file,
                    f"{record.t_s:.3f}",
                    f"{record.priority:.6f}",
                    int(record.detection),
                    "|".join(record.truth),
                    "|".join(record.queried),
                    int(record.known),
                    int(record.positive),
                    "" if record.delivered_s is None else f"{record.delivered_s:.3f}",
                    record.sent_from or "",
                    record.bytes,
                    "|".join(f"{value:.4f}" for value in record.tile),
                    "" if record.evicted_s is None else f"{record.evicted_s:.3f}",
                    "" if record.tag_ms is None else f"{record.tag_ms:.1f}",
                    record.stored_bytes,
                ]
            )
    with (folder / LINK_FILE).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["t_s", "up", "kbps"])
        for at, up, kbps in run.link:
            writer.writerow([at, int(up), "" if kbps is None else kbps])


def _free_id(runs: Path, wanted: str) -> str:
    """
    A run id no folder has yet: ``wanted``, or it with a count when a run began the same second.

    Parameters:
        - runs (Path): the runs folder
        - wanted (str): the id named after the start time

    Return: an id whose folder does not exist
    """
    name, count = wanted, 1
    while (runs / name).exists():
        count += 1
        name = f"{wanted}-{count}"
    return name


def load_record(folder: Path) -> RunRecord:
    """
    Read a saved run back into the record its debrief is computed from.

    The debrief of an earlier run can then be rebuilt with
    ``debrief.build`` after its rules change. A folder without ``run.json``,
    ``frames.csv`` and ``link.csv`` RAISES OSError.

    Parameters:
        - folder (Path): the run's folder

    Return: the record
    """
    scalars = json.loads((folder / RUN_FILE).read_text(encoding="utf-8"))
    queries = [
        QueryRecord(q["id"], tuple(q["phrases"]), q["requested_s"], q["delivered_s"], q["attempts"])
        for q in scalars.pop("queries")
    ]
    run = RunRecord(**{**scalars, "query": tuple(scalars["query"]), "queries": queries})
    with (folder / FRAMES_FILE).open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            queried = tuple(filter(None, row["queried"].split("|")))
            run.frames[int(row["frame"])] = FrameRecord(
                id=int(row["frame"]),
                t_s=float(row["captured_s"]),
                priority=float(row["priority"]),
                detection=row["detection"] == "1",
                tile=tuple(float(value) for value in row["tile"].split("|")),
                truth=tuple(filter(None, row["classes"].split("|"))),
                queried=queried,
                known=row["known"] == "1",
                delivered_s=float(row["delivered_s"]) if row["delivered_s"] else None,
                sent_from=row["sent_from"] or None,
                bytes=int(row["wire_bytes"]),
                # Runs saved before these were recorded have no such columns.
                evicted_s=float(row["evicted_s"]) if row.get("evicted_s") else None,
                tag_ms=float(row["tag_ms"]) if row.get("tag_ms") else None,
                stored_bytes=int(row.get("stored_bytes") or 0),
            )
    with (folder / LINK_FILE).open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cap = float(row["kbps"]) if row["kbps"] else None
            run.link.append((float(row["t_s"]), row["up"] == "1", cap))
    return run
