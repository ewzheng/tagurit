"""
Measure the flow-control comparison: the same frames under several uplink caps, once per mode.

Usage:
    uv run python -m tagurit.mission.sweep
    uv run python -m tagurit.mission.sweep --caps 2 5 10 --frames 120 --input-fps 4

Needs a cloudlet to send to (``python -m tagurit.mission.cloudlet``) and no
mission in flight on it. For each cap and each mode, a fixed window of 4
and adaptive tokens, the real client sends the same mission frames, at the
same input rate and encoder setting, through an emulated link capped at
that rate, and the run ends when every frame is acknowledged or the time
limit passes. From the client's own event log come the two figures the
comparison plots: acknowledged frames per second, and the median time from
a frame's first submission to its receipt. The result is one JSON file
under ``data/``, for whoever draws the figure; the mission server and its
page have nothing to do with it. Frames carry a constant priority: nothing
is tagged, since only transmission is being measured.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime
import json
import statistics
import tempfile
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from tagurit.client.encoder_selection import ENCODER_MODES
from tagurit.client.main import run_client
from tagurit.mission import catalogue, cloudlet
from tagurit.mission.link import LinkRelay, LinkState
from tagurit.protocol import ImageFrame
from tagurit.shared.telemetry import EventLog

FIXED_WINDOW = 4
MODES = (("adaptive", "Adaptive tokens"), ("fixed4", f"Fixed window of {FIXED_WINDOW}"))
OUT = Path("data/sweeps/flow_control.json")


async def paced(images: list[bytes], input_fps: float) -> AsyncIterator[ImageFrame]:
    """
    Hand the client the images at a fixed rate, as a camera would.

    Parameters:
        - images (list[bytes]): encoded images, in order
        - input_fps (float): images released per second

    Return: asynchronous iterator of frames with a constant priority
    """
    started = time.monotonic()
    for number, image in enumerate(images, start=1):
        wait = started + (number - 1) / input_fps - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        yield ImageFrame(number, time.time(), image, 0.5)


def measure(events: Path) -> dict[str, Any]:
    """
    Read one run's client event log into the comparison's figures.

    The rate counts from the first submission to the last receipt. The
    delay of a frame runs from its first submission, so a retry lengthens
    it. No acknowledged frame gives a rate of 0 and a median of None.

    Parameters:
        - events (Path): the client's event CSV

    Return: acked, seconds, acked_fps, median_ms and resends
    """
    first: dict[str, float] = {}
    submissions = 0
    delays: list[float] = []
    last_ack = None
    with events.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            at = float(row["monotonic_s"])
            if row["event"] == "submitted":
                submissions += 1
                first.setdefault(row["frame_id"], at)
            elif row["event"] == "ack" and row["frame_id"] in first:
                delays.append(1000 * (at - first[row["frame_id"]]))
                last_ack = at
    seconds = last_ack - min(first.values()) if last_ack is not None else 0.0
    return {
        "acked": len(delays),
        "seconds": round(seconds, 2),
        "acked_fps": round(len(delays) / seconds, 2) if seconds > 0 else 0.0,
        "median_ms": round(statistics.median(delays)) if delays else None,
        "resends": submissions - len(first),
    }


async def run_once(
    images: list[bytes],
    input_fps: float,
    cap_kbps: float,
    adaptive: bool,
    window: int,
    host: str,
    port: int,
    encoder: str,
    time_limit: float,
    folder: Path,
) -> dict[str, Any]:
    """
    Send the images through a link capped at one rate and measure the result.

    Parameters:
        - images (list[bytes]): encoded images, in order
        - input_fps (float): images released per second
        - cap_kbps (float): the emulated uplink cap, kilobits a second
        - adaptive (bool): use adaptive tokens; otherwise the fixed ``window``
        - window (int): frames in flight for the fixed mode
        - host (str): the cloudlet's host
        - port (int): the cloudlet's image receiver port
        - encoder (str): auto, software or hardware
        - time_limit (float): seconds after which the run is abandoned
        - folder (Path): where the run's event log is written

    Return: the figures from ``measure``, plus the encoder's description and whether the run
        finished
    """
    relay = LinkRelay(host, port)
    await relay.start()
    relay.set_state(LinkState(rate_kbps=cap_kbps))
    events = folder / f"{'adaptive' if adaptive else 'fixed'}-{cap_kbps:g}.csv"
    log = EventLog(events)
    described: list[str] = []

    def report(event: str, detail: str, scheduler: object) -> None:
        if event == "ENCODER":
            described.append(detail.split(" | ")[0])  # the choice, without why it was made

    finished = True
    try:
        await asyncio.wait_for(
            run_client(
                paced(images, input_fps),
                report,
                window_size=None if adaptive else window,
                adaptive_window=adaptive,
                encoder=encoder,
                send_interval=0.0,
                endpoint=f"ws://127.0.0.1:{relay.port}",
                event_log=log,
            ),
            time_limit,
        )
    except asyncio.TimeoutError:
        finished = False
    finally:
        log.close()
        await relay.close()
    return {**measure(events), "finished": finished, "encoder": described[0] if described else ""}


async def sweep(args: argparse.Namespace) -> dict[str, Any]:
    """
    Run every cap under every mode, one after another, and assemble the comparison.

    Parameters:
        - args (argparse.Namespace): the parsed command line

    Return: the comparison, JSON-ready: what was held fixed, the caps, and per mode the
        acknowledged frames per second and median delay at each cap
    """
    mission = catalogue.load(args.missions / args.mission)
    files = [mission.folder / frame.file for frame in mission.frames[: args.frames]]
    images = [path.read_bytes() for path in files]
    caps = sorted(args.caps)
    modes = []
    encoder = ""
    with tempfile.TemporaryDirectory() as scratch:
        for mode, name in MODES:
            rates, delays = [], []
            for cap in caps:
                result = await run_once(
                    images,
                    args.input_fps,
                    cap * 1000,
                    mode == "adaptive",
                    FIXED_WINDOW,
                    args.cloudlet_host,
                    args.cloudlet_port,
                    args.encoder,
                    args.time_limit,
                    Path(scratch),
                )
                encoder = result["encoder"] or encoder
                rates.append(result["acked_fps"])
                delays.append(result["median_ms"])
                print(f"{name:<18} {cap:>5g} Mbps | {result}", flush=True)
            modes.append({"id": mode, "name": name, "acked_fps": rates, "median_ms": delays})
    return {
        "measured_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "fixed": {
            "sequence": mission.id,
            "input_fps": args.input_fps,
            "encoder": encoder,
            "frames": len(images),
        },
        "caps_mbps": caps,
        "modes": modes,
        "command": "uv run python -m tagurit.mission.sweep "
        f"--caps {' '.join(f'{cap:g}' for cap in caps)} --frames {len(images)} "
        f"--input-fps {args.input_fps:g}",
    }


def main(argv: list[str] | None = None) -> None:
    """
    Parse arguments, run the sweep and write its result.

    Parameters:
        - argv (list[str] | None): arguments without the program name; None means sys.argv

    Return: void
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cloudlet-host", default="127.0.0.1")
    parser.add_argument("--cloudlet-port", type=int, default=cloudlet.IMAGE_PORT)
    parser.add_argument("--missions", type=Path, default=Path("data/missions"))
    parser.add_argument("--mission", default="intermittent1", help="mission whose frames are sent")
    parser.add_argument("--frames", type=int, default=120, help="frames sent in each run")
    parser.add_argument("--input-fps", type=float, default=4.0, help="frames released a second")
    parser.add_argument("--caps", type=float, nargs="+", default=[2.0, 5.0, 10.0], help="Mbps")
    parser.add_argument("--encoder", choices=ENCODER_MODES, default="auto")
    parser.add_argument("--time-limit", type=float, default=600.0, help="seconds per run")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    if args.frames < 1 or args.input_fps <= 0 or min(args.caps) <= 0:
        parser.error("--frames, --input-fps and --caps must be positive")
    result = asyncio.run(sweep(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
