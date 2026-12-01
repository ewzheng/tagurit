"""
The scout's side of the demo: the emulated link, the mission runner, and the page's server.

Usage:
    uv run python -m tagurit.mission.server --cloudlet-host 127.0.0.1
    uv run python -m tagurit.mission.server --cloudlet-host 192.168.1.20 --http-port 8080

Start the cloudlet side first (``python -m tagurit.mission.cloudlet`` on
the laptop). This process then:

- listens where the client already sends, ``client.config.GABRIEL_ENDPOINT``,
  and relays to the cloudlet's image receiver under the emulated link, so
  the client needs no setting changed;
- relays the query channel under the same link, and keeps a direct line
  to the query service for the operator's requests;
- flies missions from ``data/missions`` with ``mission.runner`` and logs
  each run under ``data/runs``;
- serves the page in ``mission/static`` and the endpoints its ``mock.js``
  documents.

Open ``http://<this machine>:<http port>/`` on the laptop. The page and
its control traffic do not cross the emulated link: they are the demo's
instrumentation, not part of the system being shown. Needs the ``demo``
and ``model`` extras: ``uv sync --extra model --extra demo``.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import functools
import json
import signal
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import cv2
from aiohttp import WSCloseCode, WSMsgType, web

from tagurit.client.config import GABRIEL_ENDPOINT
from tagurit.mission import catalogue, cloudlet, profiles
from tagurit.mission.catalogue import Mission
from tagurit.mission.link import Link, LinkRelay
from tagurit.mission.query import QueryOperator, QueryScout
from tagurit.mission.runner import (
    DEBRIEF_FILE,
    EVENTS_FILE,
    FRAMES_FILE,
    MissionRunner,
    hardware_available,
)

STATIC = Path(__file__).parent / "static"
PRESETS = ("a person", "a car", "a bicycle", "a bottle", "a duffel bag")
BANK_CAPS = (None, 50, 25, 10)  # frames the bank may hold, as the setup screen offers them
THUMB_WIDTH = 320
POSTER_WIDTH = 960
SOCKET_BACKLOG = 200  # messages a slow page may fall behind before the oldest are dropped

RUNNER = web.AppKey("runner", MissionRunner)
RUNS = web.AppKey("runs", Path)
SOCKETS = web.AppKey("sockets", set)  # the pages connected now


@functools.lru_cache(maxsize=4096)
def small_jpeg(path: str, width: int) -> bytes:
    """
    A frame scaled down to ``width`` pixels wide, as JPEG bytes. Cached by path and width.

    A file that cannot be read RAISES FileNotFoundError.

    Parameters:
        - path (str): the frame's file
        - width (int): width of the copy, pixels

    Return: the encoded image
    """
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(path)
    height = round(image.shape[0] * width / image.shape[1])
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ValueError(f"could not encode {path}")
    return encoded.tobytes()


def refusal(error: Exception | str) -> web.Response:
    """
    The answer to a request the runner refused, in the shape the page shows as a message.

    Parameters:
        - error (Exception | str): why it was refused

    Return: a JSON response with ``ok`` false
    """
    return web.json_response({"ok": False, "error": str(error)})


def mission_entry(mission: Mission) -> dict[str, Any]:
    """
    A mission as the setup screen lists it.

    A clip's preview is the whole flight's preview file with a media
    fragment, ``#t=start,end`` in the preview's own time, so the browser
    plays only the clip.

    Parameters:
        - mission (Mission): the mission

    Return: a JSON-ready mapping
    """
    preview = f"/media/{mission.id}/preview.mp4" if mission.preview else None
    if preview and mission.preview_span is not None:
        start, end = (max(0.0, seconds) for seconds in mission.preview_span)
        preview += f"#t={start:.1f},{end:.1f}"
    return {
        "id": mission.id,
        "name": mission.name,
        "duration_s": round(mission.duration_s),
        "frames": len(mission.frames),
        "fps": round(1 / mission.interval_s, 2),
        "classes": list(mission.classes),
        "targets": len(mission.sightings),
        "group": mission.group or mission.name,
        "clip": None
        if mission.clip is None
        else {"start_s": mission.clip[0], "end_s": mission.clip[1]},
        "preview_url": preview,
        "poster_url": f"/media/{mission.id}/poster.jpg",
    }


async def options(request: web.Request) -> web.Response:
    """
    What the setup screen offers: missions, link profiles, rate presets, encoders and defaults.

    Parameters:
        - request (web.Request): the request

    Return: the options as JSON
    """

    runner = request.app[RUNNER]
    missions = list(runner.missions.values())
    return web.json_response(
        {
            "missions": [mission_entry(mission) for mission in missions],
            "profiles": [
                {
                    "id": profile.id,
                    "name": profile.name,
                    "description": profile.description,
                    "manual": profile.manual,
                }
                for profile in profiles.CATALOGUE
            ],
            "presets": list(PRESETS),
            "bank_caps": list(BANK_CAPS),
            "encoders": runner.encoders,
            "defaults": {
                "mission": missions[0].id,
                "profile": "manual",
                "seed": 7,
                "query": ["a person"],
                "adaptive_window": True,
                "encoder": runner.default_encoder,
                "bank_cap": None,
            },
        }
    )


async def body(request: web.Request) -> dict[str, Any]:
    """
    A request's JSON object. Anything else RAISES ValueError.

    Parameters:
        - request (web.Request): the request

    Return: the object, empty for an empty body
    """
    if not request.can_read_body:
        return {}
    try:
        data = await request.json()
    except json.JSONDecodeError as error:
        raise ValueError(f"the request is not JSON: {error}") from None
    if not isinstance(data, dict):
        raise ValueError("the request must be a JSON object")
    return data


async def start(request: web.Request) -> web.Response:
    """
    Take off with the mission, profile, seed, query, flow control and encoder the body names.

    A missing field, or anything ``MissionRunner.fly`` refuses, is answered
    with a refusal instead of an error.

    Parameters:
        - request (web.Request): the request

    Return: the new run's id, or a refusal
    """

    try:
        data = await body(request)
        run_id = await request.app[RUNNER].fly(
            mission=str(data["mission"]),
            profile=str(data["profile"]),
            seed=int(data.get("seed", 0)),
            query=list(data["query"]),
            adaptive_window=bool(data.get("adaptive_window", False)),
            encoder=None if data.get("encoder") is None else str(data["encoder"]),
            bank_cap=None if data.get("bank_cap") is None else int(data["bank_cap"]),
        )
    except KeyError as error:
        return refusal(f"the request is missing {error}")
    except (ValueError, TypeError, OSError) as error:
        return refusal(error)
    return web.json_response({"ok": True, "run_id": run_id})


async def stop(request: web.Request) -> web.Response:
    """
    End the run in flight and keep its debrief.

    Parameters:
        - request (web.Request): the request

    Return: an acknowledgement
    """

    await request.app[RUNNER].stop()
    return web.json_response({"ok": True})


async def reset(request: web.Request) -> web.Response:
    """
    Go back to idle from any phase.

    Parameters:
        - request (web.Request): the request

    Return: an acknowledgement
    """

    await request.app[RUNNER].reset()
    return web.json_response({"ok": True})


async def query(request: web.Request) -> web.Response:
    """
    Ask the cloudlet to send the scout the phrases the body names.

    No run in flight, bad phrases or an unreachable query service is
    answered with a refusal.

    Parameters:
        - request (web.Request): the request

    Return: an acknowledgement, or a refusal
    """

    try:
        data = await body(request)
        request.app[RUNNER].request_query(list(data["phrases"]))
    except KeyError as error:
        return refusal(f"the request is missing {error}")
    except (ValueError, TypeError, ConnectionError) as error:
        return refusal(error)
    return web.json_response({"ok": True})


async def link(request: web.Request) -> web.Response:
    """
    Cut, restore or cap the link by hand, as the body's ``mode`` and ``kbps`` say.

    Without a run in flight, or for cutting and restoring outside the manual profile, the
    answer is a refusal; a rate cap is taken under every profile.

    Parameters:
        - request (web.Request): the request

    Return: an acknowledgement, or a refusal
    """

    try:
        data = await body(request)
        kbps = data.get("kbps")
        request.app[RUNNER].set_link(str(data["mode"]), None if kbps is None else float(kbps))
    except KeyError as error:
        return refusal(f"the request is missing {error}")
    except (ValueError, TypeError) as error:
        return refusal(error)
    return web.json_response({"ok": True})


def saved_debrief(runs: Path, run_id: str) -> dict[str, Any]:
    """
    Read an earlier run's debrief from disk.

    A run id that is not a plain folder name, or has no debrief, RAISES
    ``web.HTTPNotFound``.

    Parameters:
        - runs (Path): the runs folder
        - run_id (str): the run's id

    Return: the debrief
    """
    path = runs / run_id / DEBRIEF_FILE
    if Path(run_id).name != run_id or not path.is_file():
        raise web.HTTPNotFound(text=f"no debrief for run {run_id}")
    return json.loads(path.read_text(encoding="utf-8"))


async def current_debrief(request: web.Request) -> web.Response:
    """
    The debrief of the current run. Before it has ended this RAISES ``web.HTTPNotFound``.

    Parameters:
        - request (web.Request): the request

    Return: the debrief as JSON
    """

    found = request.app[RUNNER].debrief
    if found is None:
        raise web.HTTPNotFound(text="no run has ended yet")
    return web.json_response(found)


async def run_debrief(request: web.Request) -> web.Response:
    """
    The saved debrief of the run the path names; see ``saved_debrief``.

    Parameters:
        - request (web.Request): a request with ``run_id``

    Return: the debrief as JSON
    """

    return web.json_response(saved_debrief(request.app[RUNS], request.match_info["run_id"]))


async def run_list(request: web.Request) -> web.Response:
    """
    The summaries of every saved run, newest first.

    Parameters:
        - request (web.Request): the request

    Return: the summaries as JSON
    """

    runs = request.app[RUNS]
    summaries = []
    for path in sorted(runs.glob(f"*/{DEBRIEF_FILE}"), reverse=True):
        summaries.append(json.loads(path.read_text(encoding="utf-8"))["run"])
    return web.json_response(summaries)


async def run_log(request: web.Request) -> web.StreamResponse:
    """
    The event log of the run the path names, as a download.

    A run id that is not a plain folder name, or has no log, RAISES
    ``web.HTTPNotFound``.

    Parameters:
        - request (web.Request): a request with ``run_id``

    Return: the CSV file
    """

    run_id = request.match_info["run_id"]
    path = request.app[RUNS] / run_id / EVENTS_FILE
    if Path(run_id).name != run_id or not path.is_file():
        raise web.HTTPNotFound(text=f"no event log for run {run_id}")
    return web.FileResponse(
        path, headers={"Content-Disposition": f'attachment; filename="{run_id}-events.csv"'}
    )


def frame_path(request: web.Request) -> Path:
    """
    The file of the frame a request names by run and frame number.

    The current run's frames come from its mission. An earlier run's come
    from its own per-frame table, so they still resolve after the
    mission's clips have been edited. An unknown run, video or frame
    RAISES ``web.HTTPNotFound``.

    Parameters:
        - request (web.Request): a request with ``run_id`` and ``frame_id``

    Return: the frame's path
    """
    runner = request.app[RUNNER]
    run_id = request.match_info["run_id"]
    try:
        number = int(request.match_info["frame_id"])
        if run_id == runner.run_id:
            mission = runner.missions[runner.mission_id]
            return mission.folder / mission.frame(number).file
        run = saved_debrief(request.app[RUNS], run_id)["run"]
        video = run.get("video", run["mission"])
        folder = next(m.folder for m in runner.missions.values() if (m.video or m.id) == video)
        return folder / saved_files(str(request.app[RUNS] / run_id / FRAMES_FILE))[number]
    except (KeyError, ValueError, StopIteration, OSError):
        raise web.HTTPNotFound(text="no such frame") from None


@functools.lru_cache(maxsize=64)
def saved_files(table: str) -> dict[int, str]:
    """
    Frame number to file name, from a saved run's per-frame table. Cached by path.

    Parameters:
        - table (str): the run's ``frames.csv``

    Return: the mapping
    """
    with open(table, newline="", encoding="utf-8") as fh:
        return {int(row["frame"]): row["file"] for row in csv.DictReader(fh)}


async def frame(request: web.Request) -> web.StreamResponse:
    """
    One frame of a run at full size; see ``frame_path``.

    Parameters:
        - request (web.Request): a request with ``run_id`` and ``frame_id``

    Return: the JPEG file
    """

    return web.FileResponse(frame_path(request))


async def thumb(request: web.Request) -> web.Response:
    """
    One frame of a run, ``THUMB_WIDTH`` pixels wide; see ``frame_path``.

    Parameters:
        - request (web.Request): a request with ``run_id`` and ``frame_id``

    Return: the JPEG
    """

    data = await asyncio.to_thread(small_jpeg, str(frame_path(request)), THUMB_WIDTH)
    return web.Response(
        body=data, content_type="image/jpeg", headers={"Cache-Control": "max-age=3600"}
    )


async def media(request: web.Request) -> web.StreamResponse:
    """
    A mission's preview video or poster frame.

    An unknown mission or any other name RAISES ``web.HTTPNotFound``.

    Parameters:
        - request (web.Request): a request with ``mission`` and ``name``

    Return: the video file or the poster JPEG
    """

    runner = request.app[RUNNER]
    mission = runner.missions.get(request.match_info["mission"])
    name = request.match_info["name"]
    if mission is None:
        raise web.HTTPNotFound(text="no such mission")
    if name == "preview.mp4" and mission.preview is not None:
        return web.FileResponse(mission.preview)
    if name == "poster.jpg":
        path = str(mission.folder / mission.poster.file)
        data = await asyncio.to_thread(small_jpeg, path, POSTER_WIDTH)
        return web.Response(body=data, content_type="image/jpeg")
    raise web.HTTPNotFound(text="no such file")


async def socket(request: web.Request) -> web.WebSocketResponse:
    """
    Send one page the chart so far, then every state and point message until it leaves.

    A page that falls more than ``SOCKET_BACKLOG`` messages behind loses
    the oldest ones; state is sent whole each time, so it recovers.

    Parameters:
        - request (web.Request): the upgrade request

    Return: the finished WebSocket response
    """
    runner = request.app[RUNNER]
    ws = web.WebSocketResponse(heartbeat=20)
    await ws.prepare(request)
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=SOCKET_BACKLOG)

    def listen(message: dict[str, Any]) -> None:
        if queue.full():
            queue.get_nowait()
        queue.put_nowait(message)

    async def send() -> None:
        await ws.send_json({"type": "hello", "run_id": runner.run_id, "points": runner.points})
        await ws.send_json(runner.state())
        while True:
            await ws.send_json(await queue.get())

    runner.listeners.add(listen)
    request.app[SOCKETS].add(ws)
    sender = asyncio.create_task(send())
    try:
        async for message in ws:
            if message.type == WSMsgType.ERROR:
                break
    finally:
        request.app[SOCKETS].discard(ws)
        runner.listeners.discard(listen)
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)
    return ws


async def hang_up(app: web.Application) -> None:
    """
    Close every page's connection when the server stops.

    Without this the server waits out its shutdown timeout for each open
    page, and its ports stay taken for a minute after it was told to stop.

    Parameters:
        - app (web.Application): the application being shut down

    Return: void
    """
    for ws in list(app[SOCKETS]):
        await ws.close(code=WSCloseCode.GOING_AWAY, message=b"mission control is stopping")


async def index(request: web.Request) -> web.StreamResponse:
    """
    The mission control page.

    Parameters:
        - request (web.Request): the request

    Return: the page's HTML file
    """

    return web.FileResponse(STATIC / "index.html")


def build_app(runner: MissionRunner, runs: Path) -> web.Application:
    """
    The web application: the page, and the endpoints ``static/mock.js`` documents.

    Parameters:
        - runner (MissionRunner): the runner the endpoints drive
        - runs (Path): folder of saved runs

    Return: the application, not yet started
    """
    app = web.Application()
    app[RUNNER] = runner
    app[RUNS] = runs
    app[SOCKETS] = set()
    app.on_shutdown.append(hang_up)
    app.add_routes(
        [
            web.get("/", index),
            web.get("/api/options", options),
            web.post("/api/mission/start", start),
            web.post("/api/mission/stop", stop),
            web.post("/api/mission/reset", reset),
            web.post("/api/query", query),
            web.post("/api/link", link),
            web.get("/api/frame/{run_id}/{frame_id}.jpg", frame),
            web.get("/api/thumb/{run_id}/{frame_id}.jpg", thumb),
            web.get("/api/debrief", current_debrief),
            web.get("/api/runs", run_list),
            web.get("/api/runs/{run_id}/debrief", run_debrief),
            web.get("/api/runs/{run_id}/log.csv", run_log),
            web.get("/media/{mission}/{name}", media),
            web.get("/ws", socket),
            web.static("/", STATIC),
        ]
    )
    return app


async def serve(args: argparse.Namespace) -> None:
    """
    Start the relays, the query channel, the runner and the web server, and run until cancelled.

    Parameters:
        - args (argparse.Namespace): the parsed command line

    Return: void
    """
    from tagurit.tagging import load_bundle

    missions = catalogue.discover(args.missions)
    if not missions:
        raise SystemExit(f"no missions under {args.missions}: each needs a mission.json")
    endpoint = urlparse(GABRIEL_ENDPOINT)
    images = LinkRelay(args.cloudlet_host, args.cloudlet_port, "127.0.0.1", endpoint.port)
    queries = LinkRelay(args.cloudlet_host, args.query_port)
    radio = Link(images, queries)
    await radio.start()
    scout = QueryScout("127.0.0.1", queries.port)
    operator = QueryOperator(args.cloudlet_host, args.query_port)
    args.runs.mkdir(parents=True, exist_ok=True)
    runner = MissionRunner(
        missions,
        radio,
        scout,
        operator,
        args.runs,
        load=functools.partial(load_bundle, device=args.device),
        speed=args.speed,
        hardware=await asyncio.to_thread(hardware_available),
    )
    channel = [asyncio.create_task(scout.run()), asyncio.create_task(operator.run())]
    await runner.start()
    # A page's video download can still be open at shutdown; do not wait a minute for it.
    web_runner = web.AppRunner(build_app(runner, args.runs), shutdown_timeout=2.0)
    await web_runner.setup()
    await web.TCPSite(web_runner, args.http_host, args.http_port).start()
    print(
        f"Mission control on http://{args.http_host}:{args.http_port}/ | client traffic on "
        f"port {endpoint.port} relayed to {args.cloudlet_host}:{args.cloudlet_port}",
        flush=True,
    )
    for mission in missions.values():
        print(f"Loading the tagger for {mission.name} from {mission.bundle}", flush=True)
        await runner.tagger(mission.bundle)
    print(f"Ready | default encoder: {runner.default_encoder}", flush=True)
    # A plain kill must still land the run in flight and save its debrief.
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    try:
        await asyncio.Event().wait()
    finally:
        await runner.close()
        await web_runner.cleanup()
        for task in channel:
            task.cancel()
        await asyncio.gather(*channel, return_exceptions=True)
        await radio.close()


def main(argv: list[str] | None = None) -> None:
    """
    Parse arguments and serve until interrupted.

    Parameters:
        - argv (list[str] | None): arguments without the program name; None means sys.argv

    Return: void
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cloudlet-host", default="127.0.0.1", help="where the cloudlet runs")
    parser.add_argument("--cloudlet-port", type=int, default=cloudlet.IMAGE_PORT)
    parser.add_argument("--query-port", type=int, default=cloudlet.QUERY_PORT)
    parser.add_argument("--http-host", default="0.0.0.0", help="interface the page is served on")
    parser.add_argument("--http-port", type=int, default=8080)
    parser.add_argument("--missions", type=Path, default=Path("data/missions"))
    parser.add_argument("--runs", type=Path, default=Path("data/runs"))
    parser.add_argument("--device", help="torch device; default cuda, then mps, then cpu")
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="replay speed, for development only: the client's timeouts stay in real time",
    )
    args = parser.parse_args(argv)
    if args.speed <= 0:
        parser.error("--speed must be positive")
    with contextlib.suppress(KeyboardInterrupt, asyncio.CancelledError):
        asyncio.run(serve(args))
    print("\nMission control stopped")


if __name__ == "__main__":
    main()
