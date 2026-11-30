"""Tests for the mission server's routes, against a stand-in runner. Skipped without aiohttp."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

pytest.importorskip("aiohttp")

from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

from tagurit.mission import catalogue, server  # noqa: E402


class StandInRunner:
    """Answers what the routes ask of ``MissionRunner`` and remembers what it was told."""

    def __init__(self, missions: dict[str, catalogue.Mission]) -> None:
        self.missions = missions
        self.listeners: set[Any] = set()
        self.run_id: str | None = None
        self.mission_id = "field"
        self.default_encoder = "software"
        self.encoders = [
            {"id": "hardware", "name": "Hardware", "available": False},
            {"id": "software", "name": "Software", "available": True},
        ]
        self.points: list[dict[str, Any]] = [{"t_s": 0.0}]
        self.debrief: dict[str, Any] | None = None
        self.calls: list[tuple[Any, ...]] = []

    def state(self) -> dict[str, Any]:
        return {"type": "state", "run_id": self.run_id, "config": {"mission": "field"}}

    async def fly(self, **config: Any) -> str:
        if config["mission"] not in self.missions:
            raise ValueError(f"unknown mission {config['mission']!r}")
        if config["encoder"] == "hardware":
            raise ValueError("the hardware encoder is not available on this scout")
        self.calls.append(("fly", config))
        self.run_id = "run-1"
        return "run-1"

    async def stop(self) -> None:
        self.calls.append(("stop",))

    async def reset(self) -> None:
        self.calls.append(("reset",))

    def request_query(self, phrases: list[str]) -> None:
        if not self.run_id:
            raise ValueError("there is no mission in flight to send a query to")
        self.calls.append(("query", phrases))

    def set_link(self, mode: str, kbps: float | None) -> None:
        if mode not in ("up", "down", "rate"):
            raise ValueError(f"unknown link mode {mode!r}")
        self.calls.append(("link", mode, kbps))


def make_mission(root: Path) -> catalogue.Mission:
    folder = root / "field"
    folder.mkdir(parents=True)
    rows = ["file,target,timestamp"]
    for i in range(3):
        image = np.full((90, 160, 3), 40 * i, dtype=np.uint8)
        cv2.imwrite(str(folder / f"frame_{i}.jpg"), image)
        rows.append(f"frame_{i}.jpg,0,{i * 0.5}")
    (folder / "frames.csv").write_text("\n".join(rows) + "\n")
    (folder / "mission.json").write_text(json.dumps({"name": "A field", "bundle": "models/x"}))
    return catalogue.load(folder)


def run(scenario: Any, tmp_path: Path) -> None:
    """Run ``scenario(client, runner, runs)`` against the app, on a fresh event loop."""

    async def body() -> None:
        runs = tmp_path / "runs"
        runs.mkdir()
        runner = StandInRunner({"field": make_mission(tmp_path / "missions")})
        async with TestClient(TestServer(server.build_app(runner, runs))) as client:
            await scenario(client, runner, runs)

    asyncio.run(body())


def test_options_list_missions_and_profiles(tmp_path: Path) -> None:
    async def scenario(client: TestClient, runner: StandInRunner, runs: Path) -> None:
        options = await (await client.get("/api/options")).json()
        mission = options["missions"][0]
        assert (mission["id"], mission["frames"], mission["fps"]) == ("field", 3, 2.0)
        assert mission["preview_url"] is None  # the folder has no preview.mp4
        assert mission["poster_url"] == "/media/field/poster.jpg"
        assert [p["id"] for p in options["profiles"]][-1] == "manual"
        assert options["defaults"]["mission"] == "field" and "sweep_command" not in options
        poster = await client.get(mission["poster_url"])
        assert poster.status == 200 and poster.content_type == "image/jpeg"
        assert (mission["group"], mission["clip"]) == ("A field", None)
        # On a machine without the hardware encoder it is listed, marked unavailable, and
        # the software one is the default.
        assert options["encoders"] == [
            {"id": "hardware", "name": "Hardware", "available": False},
            {"id": "software", "name": "Software", "available": True},
        ]
        assert options["defaults"]["encoder"] == "software"

    run(scenario, tmp_path)


def test_a_clip_is_listed_with_its_span_and_a_preview_fragment(tmp_path: Path) -> None:
    async def scenario(client: TestClient, runner: StandInRunner, runs: Path) -> None:
        folder = runner.missions["field"].folder
        (folder / "preview.mp4").write_bytes(b"video")
        settings = json.loads((folder / "mission.json").read_text())
        settings["clips"] = [{"name": "The end", "start": "0:00.5", "end": 1}]
        (folder / "mission.json").write_text(json.dumps(settings))
        runner.missions = catalogue.discover(folder.parent)
        listed = (await (await client.get("/api/options")).json())["missions"]
        clip, full = listed
        assert (clip["id"], clip["name"], clip["group"]) == ("field-0-1", "The end", "A field")
        assert clip["clip"] == {"start_s": 0.5, "end_s": 1.0} and clip["frames"] == 2
        assert clip["preview_url"] == "/media/field-0-1/preview.mp4#t=0.5,1.0"
        assert (full["id"], full["clip"], full["frames"]) == ("field", None, 3)
        assert full["preview_url"] == "/media/field/preview.mp4"
        assert (await client.get("/media/field-0-1/preview.mp4")).status == 200
        # A clip's poster is its first frame, the video's second.
        poster = await (await client.get(clip["poster_url"])).read()
        assert poster == server.small_jpeg(str(folder / "frame_1.jpg"), server.POSTER_WIDTH)

    run(scenario, tmp_path)


def test_actions_reach_the_runner_and_refusals_come_back_as_messages(tmp_path: Path) -> None:
    async def scenario(client: TestClient, runner: StandInRunner, runs: Path) -> None:
        async def post(path: str, data: Any = None) -> dict[str, Any]:
            return await (await client.post(path, json=data)).json()

        early = await post("/api/query", {"phrases": ["a car"]})
        assert early["ok"] is False and "no mission in flight" in early["error"]
        config = {"mission": "field", "profile": "manual", "seed": 3, "query": ["a person"]}
        assert await post("/api/mission/start", {**config, "mission": "moon"}) == {
            "ok": False,
            "error": "unknown mission 'moon'",
        }
        missing = await post("/api/mission/start", {"mission": "field"})
        assert missing["ok"] is False and "missing" in missing["error"]
        refused = await post("/api/mission/start", {**config, "encoder": "hardware"})
        assert refused == {
            "ok": False,
            "error": "the hardware encoder is not available on this scout",
        }
        assert await post("/api/mission/start", config) == {"ok": True, "run_id": "run-1"}
        assert runner.calls[-1][1]["encoder"] is None  # no choice sent: the runner's default
        chosen = await post("/api/mission/start", {**config, "encoder": "software"})
        assert chosen["ok"] is True and runner.calls.pop()[1]["encoder"] == "software"
        assert runner.calls[-1][1]["bank_cap"] is None  # no cap unless one is asked for
        capped = await post("/api/mission/start", {**config, "bank_cap": 25})
        assert capped["ok"] is True and runner.calls.pop()[1]["bank_cap"] == 25
        assert (await post("/api/mission/start", {**config, "bank_cap": "many"}))["ok"] is False
        assert await post("/api/query", {"phrases": ["a car"]}) == {"ok": True}
        assert await post("/api/link", {"mode": "rate", "kbps": 300}) == {"ok": True}
        assert (await post("/api/link", {"mode": "sideways"}))["ok"] is False
        assert await post("/api/mission/stop") == {"ok": True}
        assert await post("/api/mission/reset") == {"ok": True}
        assert [call[0] for call in runner.calls] == ["fly", "query", "link", "stop", "reset"]
        assert runner.calls[0][1]["adaptive_window"] is False
        assert runner.calls[2] == ("link", "rate", 300.0)

    run(scenario, tmp_path)


def test_frames_and_small_thumbnails_are_served_by_run_and_frame_number(tmp_path: Path) -> None:
    async def scenario(client: TestClient, runner: StandInRunner, runs: Path) -> None:
        runner.run_id = "run-1"
        full = await client.get("/api/frame/run-1/2.jpg")
        assert full.status == 200
        assert await full.read() == (runner.missions["field"].folder / "frame_1.jpg").read_bytes()
        thumb = await client.get("/api/thumb/run-1/2.jpg")
        image = cv2.imdecode(np.frombuffer(await thumb.read(), np.uint8), cv2.IMREAD_COLOR)
        assert image.shape[:2] == (180, 320)  # scaled to 320 wide, not the stored 160
        assert (await client.get("/api/frame/run-1/9.jpg")).status == 404
        assert (await client.get("/api/frame/other-run/1.jpg")).status == 404

    run(scenario, tmp_path)


def test_saved_runs_are_listed_newest_first_and_reopened(tmp_path: Path) -> None:
    async def scenario(client: TestClient, runner: StandInRunner, runs: Path) -> None:
        assert (await client.get("/api/debrief")).status == 404
        for run_id in ("20261126-100000", "20261126-110000"):
            (runs / run_id).mkdir()
            saved = {"run": {"id": run_id, "mission": "field"}, "headline": {}}
            (runs / run_id / "debrief.json").write_text(json.dumps(saved))
            (runs / run_id / "events.csv").write_text("event\nstart\n")
            (runs / run_id / "frames.csv").write_text("frame,file\n1,frame_2.jpg\n")
        listed = await (await client.get("/api/runs")).json()
        assert [entry["id"] for entry in listed] == ["20261126-110000", "20261126-100000"]
        reopened = await (await client.get("/api/runs/20261126-100000/debrief")).json()
        assert reopened["run"]["id"] == "20261126-100000"
        log = await client.get("/api/runs/20261126-100000/log.csv")
        assert "attachment" in log.headers["Content-Disposition"]
        assert (await log.text()).startswith("event")
        # An earlier run's frames resolve through its own per-frame table: its frame 1 was
        # the video's third frame, as in a run of a clip.
        earlier = await client.get("/api/frame/20261126-100000/1.jpg")
        assert (
            await earlier.read() == (runner.missions["field"].folder / "frame_2.jpg").read_bytes()
        )
        assert (await client.get("/api/thumb/20261126-100000/1.jpg")).status == 200
        assert (await client.get("/api/thumb/20261126-100000/2.jpg")).status == 404
        assert (await client.get("/api/runs/nope/debrief")).status == 404
        assert (await client.get("/api/runs/..%2F..%2Fetc/debrief")).status == 404
        runner.debrief = {"run": {"id": "now"}}
        assert (await (await client.get("/api/debrief")).json())["run"]["id"] == "now"

    run(scenario, tmp_path)


def test_a_page_gets_the_chart_so_far_then_state_and_what_follows(tmp_path: Path) -> None:
    async def scenario(client: TestClient, runner: StandInRunner, runs: Path) -> None:
        assert (await client.get("/")).status == 200
        assert (await client.get("/app.js")).status == 200
        socket = await client.ws_connect("/ws")
        hello = await socket.receive_json()
        assert hello == {"type": "hello", "run_id": None, "points": [{"t_s": 0.0}]}
        assert (await socket.receive_json())["type"] == "state"
        for listener in list(runner.listeners):
            listener({"type": "point", "t_s": 1.0})
        assert await socket.receive_json() == {"type": "point", "t_s": 1.0}
        await socket.close()
        await asyncio.sleep(0.05)
        assert not runner.listeners

    run(scenario, tmp_path)
