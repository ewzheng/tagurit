# tagurit

15-821 Mobile Computing project: data foraging in disconnected environments.
A robot or drone streams images to a cloudlet. When the network drops, an
on-device pipeline tags what matters and caches it. When the link returns, the
backlog drains alongside the live stream.

`architecture.md` in this directory has the current module map, dataflow,
state machine and stack. Read it before touching `src/`.
`experiments.md` in this directory records the model experiments so far, their
results, the Jetson setup and the open next steps. Read it before working on
`model/`, `tagging/` or the experiment scripts.
The checkpoint 1 deck in `docs/materials/` provides the original project design.

## Goals

- A tagging and caching system light enough to run on the edge device (NVIDIA
  Jetson Orin NX 8GB), demoed end to end against a cloudlet.
- Score every frame on the device and use those scores to guide prioritized
  retention and transmission.
- Then experiment: caching and transmission policies, and caching embeddings
  instead of raw images.

## Milestones

| Milestone | Deliverable |
|---|---|
| Checkpoint 1 (done) | Goals and architecture |
| Checkpoint 2 | Working prototype with prioritized caching |
| Final | Experiments: embedding transmission, live learning on the cloudlet, transmission and compression |

Fallback tiers, in order. Finish one before starting the next.

1. Stream everything while connected, cache everything while disconnected,
   interleave cached and live while reintegrating.
2. A tagging heuristic and a cache inclusion policy.
3. The experiments above.

## Layout

- `src/tagurit/` — Python package
  - `protocol.py` — shared image handoff datatype
  - `model/` and `tagging/` — perception and priority scoring
  - `client/` — queues, scheduling, operating states and Gabriel transmission
  - `cloudlet/` — image receiver, duplicate tracking and receipts
  - `shared/` — wire message types, encoding, decoding and hashes
  - `sim/` — sample image input, scheduled connectivity and demo entry point
  - `orchestrator.py` — edge pipeline: tags captured images and runs the client
  - `mission/` — the live demo's mission control, kept apart from the system: emulated
    link and its profiles, query channel, mission runner, debrief, web server and page
- `tests/` — pytest checks for package imports, client, cloudlet and simulation
- `docs/specs/` — design docs, named `YYYY-MM-DD-<topic>-design.md`
- `docs/plans/` — implementation plans
- `docs/materials/` — course deliverables, including checkpoint decks
- `scripts/` — dev helpers, trace tools, network emulation, model experiments
  (`experiment_*.py`) and Jetson-side scripts (`jetson/`)
- `data/` — gitignored local traces, sample images and manifests
- `native/` — planned C implementations for selected systems components

## Commands

- `make sync` — install dependencies into `.venv` using `uv sync`
- `make sync-model` — also install the `model` extra (anomalib, torch);
  a plain `make sync` afterwards removes it again
- `make sync-jetson` — on the Jetson: Python 3.10 with the model extra and
  JetPack 6 CUDA torch
- `uv sync --extra model --extra demo` — also install the `demo` extra (aiohttp), which
  only `mission/server.py` needs
- `make test` — `uv run pytest`
- `make lint` — check lint rules and formatting
- `make fmt` — `uv run ruff format .`
- `uv run python3 -m tagurit.cloudlet.image_receiver` — start the receiver
- `uv run python3 -m tagurit.sim.run_client` — start the sample-image client demo
- `uv run python scripts/fetch_data.py seadronessee` — fetch a dataset into `data/`
- `uv run python scripts/make_sparse.py seadronessee` — build a synthetic sparse
  stream of crops in `data/sparse-seadronessee`, about 1% holding a target
- `uv run python scripts/make_sparse.py visdrone --size 512x512 --crops-per-frame 8 --classes car`
  — the same for one class: empty crops avoid only cars, in `data/sparse-visdrone-car`
- `uv run python scripts/fit_patchcore.py seadronessee --out data/models/seadronessee`
  — fit a PatchCore tagger bundle on target-free tiles
- `uv run python scripts/calibrate_clip.py sparse-seadronessee --out data/models/clip-sds-224`
  — set up a query-only CLIP tagger bundle with novelty over a window of tagged frames,
  scaled on target-free tiles, with the fixed detection threshold (0.798) for the send order
- `uv run python scripts/score_trace.py data/models/seadronessee --manifest data/demo/manifest.csv`
  — score held-out frames, print ranking metrics, write a demo manifest
- `uv run python3 -m tagurit.sim.run_pipeline data/models/sparse-seadronessee --empty-stride 5`
  — end-to-end demo: replay held-out frames through tagging and the real client, with a
  live dashboard window (`--video out.mp4` records it, `--no-view` for headless runs)

- `uv run python -m tagurit.mission.cloudlet` — the live demo's laptop side: the image
  receiver on port 9199 (forwarded to the receiver's own loopback port, since Gabriel's
  server accepts local connections only) and the query service on 9198
- `uv run python -m tagurit.mission.server --cloudlet-host HOST` — the live demo's scout
  side: relays the client's traffic to the cloudlet under an emulated link, flies missions
  from `data/missions`, and serves mission control on `http://<scout>:8080/`
- `uv run python -m tagurit.mission.sweep` — measure the flow-control comparison (adaptive
  tokens against a fixed window of 4 under uplink caps) into `data/sweeps/flow_control.json`;
  it needs the cloudlet side running and is no part of mission control's page

The demo requires `data/demo/manifest.csv` and its referenced images.
These files are local and are not included in a fresh clone.

## Conventions

- Python 3.10+, managed by `uv`. Add dependencies with `uv add`. The Jetson
  runs 3.10, so avoid newer language features and standard library APIs
  such as `asyncio.timeout` or `datetime.UTC`.
- One module, one responsibility. Each package's `__init__.py` docstring states it.
- `protocol.py` defines the perception-to-client handoff. Keep Gabriel messages,
  receipts and wire encoding out of it.
- `shared/image_protocol.py` defines the wire contract used by both client
  and cloudlet.
- Keep scheduler states and internal priority bank entries in
  `client/scheduler_datatypes.py`.
- The scheduler owns queues, arbitration, state transitions and the unresolved
  frame. The transport reports communication availability and validated receipts.
- Retain unresolved images until acknowledged. Retries preserve their identity
  and contents; the receiver suppresses duplicate acceptance.
- `client/` and `orchestrator.py` must not import `sim/`. Demos in `sim/` supply
  frames or images through the same interfaces real input will use.
- Use public interfaces instead of importing another component's private internals.
- `mission/` may import the rest of the package; nothing outside it imports `mission/`
  or changes for it. Its web dependency stays in the optional `demo` extra.
- Keep heavy imports such as torch and ultralytics out of package `__init__.py`
  files so `import tagurit` stays cheap and tests stay fast.
- Unit tests run offline with temporary or generated inputs: no network,
  model weight downloads or dependency on local demo files.
- Code and docstring style is in `style.md` in this directory.
  Read it before writing code.
- Known limitations are documented in `architecture.md`.
- `.llm/` is the single source of agent context. Root `AGENTS.md` is a symlink
  into it and root `CLAUDE.md` imports it. Edit the files here, not the root ones.
