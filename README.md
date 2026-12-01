# tagurit

15-821 Mobile Computing project.

A robot or drone streams images to a cloudlet. When the network drops, an
on-device pipeline tags what matters and caches it. When the link returns, the
backlog drains alongside the live stream.

## Setup

```
uv sync
make test
```

On the Jetson (JetPack 6), `make sync-jetson` installs Python 3.10 with the
`model` extra and CUDA PyTorch built for the device.
## Layout

- `src/tagurit/`
  - `protocol.py` — shared image handoff datatype
  - `client/` — queues, scheduling and Gabriel transmission
  - `cloudlet/` — image receiver and duplicate tracking
  - `shared/` — wire messages, encoding and receipts
  - `model/` and `tagging/` — perception and priority scoring
  - `sim/` — sample image input and simulation helpers
  - `orchestrator.py` — reserved for top-level integration
  - `mission/` — mission control for the live demo, see below
- `data/` — local demo images and manifest, gitignored
- `tests/` — pytest
- `docs/` — design specs and implementation plans
- `scripts/` — dev helpers
- `.llm/` — shared context for coding agents

The client sends one independently decodable H.264 frame per image.
`--encoder auto` probes the Jetson hardware encoder at startup and uses QP 29
when it works; otherwise it uses software encoding at CRF 32. `--encoder software`
forces the portable path, and `--encoder hardware` requires the Jetson encoder
or exits with an error. The selected backend is printed as an `ENCODER` event.
The client retains the original JPEG in the
scheduler and the encoded wire payload until a matching receipt arrives.
`src/tagurit/client/config.py` holds the codec and CRF settings. The cloudlet
decodes H.264 before acknowledging it. The hardware backend keeps a GStreamer
pipeline alive across images of the same dimensions and rebuilds it when the
dimensions change. It uses JetPack's system PyGObject bindings on the Jetson.

## Live demo: mission control

A web page served from the scout flies a recorded drone mission through the
real pipeline: frames are tagged on the scout, sent to the cloudlet over an
emulated radio link, banked while the link is down and drained by priority
when it returns. The operator picks the mission, the link's behaviour and the
query, can cut or throttle the link and change the query in flight, and gets a
debrief of every run.

It takes two processes, normally on two machines.

**What each machine needs**

- Cloudlet: this repository and `uv sync`. No model is loaded there.
- Scout: `uv sync --extra model --extra demo`, the missions in `data/missions/`
  and the tagger bundles they name in `data/models/`. Both folders are local
  and gitignored, so copy them over (for example with `rsync`). The CLIP weights
  must be in the Hugging Face cache; without internet set `HF_HUB_OFFLINE=1`.
- Jetson as the scout: keep the environment from `make sync-jetson`, make sure
  the web server's one dependency is in it (`uv pip install "aiohttp>=3.14.4"`),
  and start the server with `.venv/bin/python` instead of `uv run`, which would
  try to re-resolve the environment.

**1. Start the cloudlet side**

```sh
uv run python -m tagurit.mission.cloudlet
```

It listens on port 9199 for images and 9198 for query changes; the scout must
be able to reach both. It keeps every delivered frame in memory, so restart it
before a long session.

**2. Start the scout side**

Run one of these two commands, depending on the machine. On the Jetson:

```sh
cd ~/tagurit && HF_HUB_OFFLINE=1 .venv/bin/python -m tagurit.mission.server --cloudlet-host cloudlet029.elijah.cs.cmu.edu
```

On a laptop standing in for the scout:

```sh
uv run python -m tagurit.mission.server --cloudlet-host cloudlet029.elijah.cs.cmu.edu
```

Wait for the line `Ready`: the taggers are loaded first, which can take a
minute or two. To rehearse on one machine, start both there and pass
`--cloudlet-host 127.0.0.1`.

**3. Open the page**

Browse to `http://192.168.55.1:8080/` from the laptop on the Jetson's USB-C cable, or
to port 8080 of the scout's address from any other machine that can reach it.
The page talks to the scout directly, not through the emulated link.

**4. Fly a mission**

1. Choose a mission clip, a link profile, flow control, the encoder, a bank cap
   and the first query, then press Start mission. The hardware encoder is
   offered only where it passed its probe.
2. In flight, the scout is on the left, the link in the middle and the cloudlet
   on the right. Frames outlined green are detections, grey ones are not. With
   the Manual profile the link column has Cut, Restore and rate buttons; the
   other profiles drive the link by themselves, from the seed.
3. Send a new query from the cloudlet side at any time. It crosses the same
   link, so during an outage it arrives when the link returns, and the frames
   still waiting are rescored.
4. The run ends when the clip ends, or at End mission. Nothing is drained
   afterwards: frames still on the scout are reported as left there.
5. The debrief has three tabs: whether each target was delivered and how that
   compares with sending in capture order (FIFO), how good the tagger's
   detections were and what tagging cost, and what the link did. Compare with
   an earlier run from the menu at the top.
6. New mission or Reset returns to setup. Nothing needs restarting between runs.

Each run is saved in `data/runs/RUN_ID/` on the scout: `debrief.json`, the
per-frame table `frames.csv`, the link's history `link.csv` and the client's
event log `events.csv`.

**Our setup, start to finish**

The scout is the Jetson, reached from the laptop over USB-C at `192.168.55.1`.
The cloudlet side runs on `cloudlet029.elijah.cs.cmu.edu` and is normally left
running, so steps 1 to 3 are all a demo needs.

1. Log in to the Jetson, with USB-C plugged in and ethernet too if there is one:

   ```sh
   ssh jetson@192.168.55.1
   ```

2. Start the server on the Jetson and wait for the line `Ready`. Keep this
   terminal open: the server stops when its SSH session closes.

   ```sh
   cd ~/tagurit && HF_HUB_OFFLINE=1 .venv/bin/python -m tagurit.mission.server --cloudlet-host cloudlet029.elijah.cs.cmu.edu
   ```

   Without ethernet the Jetson has no network of its own. Route the cloudlet
   through the laptop instead, which must be on the campus network. On the
   laptop:

   ```sh
   ssh -f -N -R 9199:cloudlet029.elijah.cs.cmu.edu:9199 -R 9198:cloudlet029.elijah.cs.cmu.edu:9198 jetson@192.168.55.1
   ```

   then start the server on the Jetson with `--cloudlet-host 127.0.0.1`.

3. Open `http://192.168.55.1:8080/` on the laptop.

Checks and recovery:

```sh
# Is the cloudlet up? From the laptop, or from the Jetson to test its ethernet.
nc -z cloudlet029.elijah.cs.cmu.edu 9199 && echo ok

# Restart the cloudlet side, only if that check fails. From the Jetson, with a network.
ssh 15821cloud 'cd ~/tagurit-demo && PYTHONPATH=src nohup ~/tagurit/.venv/bin/python -m tagurit.mission.cloudlet > cloudlet.log 2>&1 < /dev/null &'
```

Stop the server with Ctrl+C in its terminal. Of the rate buttons, 1 Mbps is the
one to show: at 500 kbps with the Jetson's hardware frames the scout
disconnects once, about half a minute after the cap, before it settles.

**Without a scout**

The page also runs against a built-in simulator, which is how its layout can be
checked on a laptop with nothing else running. Serve the repository root and
add `?mock` (the corner of the page then says "mock data"):

```sh
python3 -m http.server 8000
# then open http://127.0.0.1:8000/src/tagurit/mission/static/index.html?mock
```

**If something looks wrong**

- Nothing is delivered and the link column stays on "connecting", or Start is
  refused with "the query service did not answer": the cloudlet side is not
  reachable. Check both ports, then restart it.
- The scout shows DISCONNECTED while the link is up: it has just reconnected or
  is about to. After an outage the client retries on its own schedule, which
  can take around twenty seconds.
- A rate cap delivers almost nothing: one frame is about 0.3 to 0.4 MB, so
  500 kbps carries one every five to seven seconds.
- A run ends as failed: the reason is in the debrief's subtitle and in the
  scout's terminal.

## Lossless H.264 size experiment

Fetch the VisDrone validation images with
`uv run python scripts/fetch_data.py visdrone --split val`, then run
`uv run python scripts/benchmark_h264.py`.
The experiment decodes each JPEG, encodes its pixels as one independent
lossless H.264 frame with `libx264rgb`, decodes that frame in isolation, and
compares every reconstructed pixel value. Per-image byte counts and timings go
to `data/compression/visdrone-val.csv`. The run resumes from existing rows.
Use `--limit 100` for a quick sample or `--workers 1` to reduce CPU and memory
usage. Encoded frame bytes are discarded after measurement.

To compare lossy, independently decodable frames, run
`uv run python scripts/compare_lossy_codecs.py`. It samples two frames from
each VisDrone sequence and compares H.264 and H.265 at CRF 18, 23, and 28.
The CSV in `data/compression/lossy-sample.csv` records size, PSNR, and
grayscale SSIM against the pixels decoded from the source JPEG. Side-by-side
images and full-resolution crops are saved in `data/compression/previews/`.
Use `--limit 1 --crf 23` for a quick check. CRF values are codec-specific;
compare codecs at similar measured quality, not just the same CRF number.

## Configurable flow-control window

Run the normal demo with matching window and server credit limits:

```sh
# Terminal 1: server credits; queue defaults to at least this size
uv run python -m tagurit.cloudlet.image_receiver --tokens 2

# Terminal 2: maximum reserved images (encoding or waiting for a receipt)
uv run python -m tagurit.sim.run_client --window 2 --send-interval 0
```

Change both values to 4 to use four credits. The effective sending limit is
bounded by the client window and server credits; a server configured with one
token will still serialize submissions. `--queue-size` on the server must be
at least `--tokens`; this sizing assumes one producer.

Each frame retains its bytes until a matching receipt releases its own slot.
On reconnect all unresolved frames are replayed before new work. Receipts may
arrive out of order. Cached frames awaiting acknowledgment keep the scheduler
in reintegration mode even when the waiting bank is empty.

The client prints each frame's submit-to-receipt delay at its validated receipt.
Every two seconds, `METRICS` prints the mean delay and acknowledged frames per
second over the most recent ten seconds. At startup, the rate uses the shorter
elapsed time; with no recent receipts, delay is `n/a` and the rate is zero.
Change the periods with `--metrics-window` and `--metrics-interval`. The demo
also writes raw per-frame events to a newly named CSV in `data/flow-control/`;
pass `--events PATH` to choose its location. The CSV path is printed at startup.
These measurements do not change the token allowance in fixed-window mode.

## Adaptive client window

Start the receiver with `--tokens 16`, then run a client with
`--adaptive-window`. Adaptive mode starts at four in-flight frames by default
and probes window sizes 1, 2, 4 and 8. Its client-side limit may change while
the server credit limit remains fixed. Outstanding frames are retained when
the limit shrinks; new submissions wait until enough receipts arrive.

```sh
uv run python -m tagurit.sim.run_client --adaptive-window
```

Every ten seconds, the controller checks recent validated receipt delay and
acknowledged frames per second. It probes a larger window only when frames are
waiting, and keeps the probe only when throughput improves by at least 3% and
mean receipt delay stays at or below one second. Longer delays or a connection
failure reduce the window. A failed probe waits 4 seconds before another
growth attempt, and a decision needs at least three receipts in the window. These are initial heuristic settings, not a measured link
bandwidth estimate. `WINDOW` lines and `window_change` CSV events show every
change and its reason.

The scored-image pipeline can use the same controller. With a fitted model
bundle, local dataset images, a receiver with at least eight tokens, and the
SSH tunnel running, start it from the repository root:

```sh
uv run --extra model python -m tagurit.sim.run_pipeline BUNDLE_PATH \
  --dataset visdrone --sequences val/uav0000086_00000_v \
  --all-frames --limit 20 --interval 0.5 --no-view \
  --adaptive-window --events data/flow-control/pipeline-client-events.csv
```

Replace `BUNDLE_PATH` with the directory containing `tagger.json`. The model
scores every replayed image before it enters the client. `WINDOW` lines show
client-limit changes, and the event CSV preserves receipt and window events.
Use a new `--events` filename for each run. A short 20-frame run checks the
handoff and delivery; a longer run with waiting frames is needed to exercise
window changes.

For a finite run while manually changing a Network Link Conditioner profile,
use a new output directory and allow enough time for all frames to drain. The
receiver needs at least eight server tokens to exercise the full adaptive
range:

```sh
uv run python scripts/benchmark_flow_control.py \
  --adaptive-window --interactive-markers --initial-condition off \
  --count 600 --arrival-interval 0.1 --timeout 600 \
  --output data/flow-control/adaptive-live-1
```

After changing the NLC profile, return to the client terminal, type its name
(`mild`, `medium`, `strong`, or `off`) and press Enter. The client prints recent
receipt delay, acknowledged frames per second, current window, and any window
change. The profile markers and window changes share timestamps in
`client-events.csv`; `live-console.log` saves the readable terminal lines.
Markers represent the time Enter was pressed, which may be a few seconds after
the actual NLC switch. Other per-frame events remain in the CSV even though
the interactive console filters them out.

The benchmark records the chosen initial window and adaptive mode in
`config.json`. The same command without `--adaptive-window` remains a fixed
window benchmark.

## One-token flow-control baseline

The regular demo records timing events. It uses its configured
send interval; the finite benchmark defaults to **zero artificial send delay**.
The regular client and cloudlet now default to two outstanding frames with no
artificial send delay. The benchmark defaults to `--window 1` to preserve the
one-token baseline; pass `--window 2` or `--window 4` for larger fixed windows.
Adaptive mode is optional; these baseline commands remain fixed-window runs.

Start the cloudlet in terminal 1 (choose a new event filename for each run):

```sh
uv run python -m tagurit.cloudlet.image_receiver --tokens 1 --events data/flow-control/server-events.csv
```

In terminal 2, send 28 deterministically sampled VisDrone validation images at
10 arrivals/second. The source is preloaded before timing and assigns each frame
an explicit priority of 0.5; it does not run perception or priority scoring.

```sh
uv run python scripts/benchmark_flow_control.py \
  --count 28 --arrival-interval 0.1 --send-interval 0 \
  --output data/flow-control/one-token-run
```

The client stops after all frames are acknowledged, or fails after `--timeout`
seconds (default 120), preserving partial data. The server runs until Ctrl+C.
Use a fresh output directory for each run. `--images` changes the JPEG directory;
`--endpoint ws://HOST:9099` targets another machine. The server supports `--port`.
Both paths currently use software H.264 at the configured CRF (default 32).

Outputs under the gitignored `data/` directory:

- `config.json`: run settings, codec, CRF and application in-flight limit.
- `inputs.csv`: exact source paths, JPEG sizes, hashes and test priorities.
- `client-events.csv`: arrival, scheduler selection, encode start/end, submission
  and validated acknowledgment events, plus queue sizes at those events.
- `frames.csv`: one row per arrival, including unfinished frames and retry counts.
- `summary.json`: counts, delay median/p95/max, observed throughput and peak queue.
- The separate server CSV records acceptance or duplicate handling, correlated
  with client rows by session UUID and frame ID.

Metric definitions:

| Metric | Measurement |
|---|---|
| `queue_ms` | Client arrival to scheduler selection; excludes encoding |
| `encode_ms` | Completed encoding attempts, including JPEG decode and FFmpeg startup |
| `arrival_to_submit_ms` | Client arrival to first encoded-payload handoff to Gabriel |
| `send_to_receipt_ms` | Last handoff to validated receipt; includes Gabriel scheduling, network and server decoding |
| `first_submit_to_receipt_ms` | First handoff to validated receipt, including retry and reconnect time |
| `arrival_to_receipt_ms` | Total time from client arrival until validated acknowledgment |
| `attempts` | Number of submissions, including retries |

Submission is the application handoff to Gabriel, not a packet-capture timestamp.
Send-to-receipt is not pure network RTT. All durations use the client's monotonic
clock. Server Unix timestamps provide correlation only: do not subtract clocks
across hosts without synchronization. Retry-free send-to-receipt percentiles
exclude retried frames because a response may belong to an earlier attempt.
Unfinished frames remain visible and are excluded from completed-frame delays.
CSV logging is synchronous and adds a small amount of overhead; keep it enabled
consistently across comparisons.

Throughput counts acknowledged application bytes including our image header,
excluding WebSocket/TCP/IP overhead and retransmissions. It measures this workload,
not available link capacity. A growing client queue means offered work exceeds
completion rate; it does not by itself identify a network bottleneck. The local
baseline includes software encode/decode costs and the configured arrival rate.

For the two-token benchmark, start the receiver with `--tokens 2`, and add
`--window 2` to the benchmark command with a fresh output directory.
`max_submitted_frames` in the summary reports the observed peak number of
submitted images awaiting a receipt; it can be smaller than the configured
window when encoding or input arrival is slower than server responses.

## Compare fixed client windows

For a normal-network comparison, turn Network Link Conditioner off. Run the
receiver on the cloudlet with `--tokens 16`, then keep an SSH tunnel open on the
laptop so local port 9099 forwards to the cloudlet receiver:

```sh
ssh -N -L 9099:127.0.0.1:9099 ubuntu@cloudlet029.elijah.cs.cmu.edu
```

In another laptop terminal, run the sweep. Confirm that port 9099 belongs to
the SSH tunnel rather than a local receiver:

```sh
uv run python scripts/benchmark_window_sweep.py \
  --condition "normal (conditioner off)" \
  --output data/flow-control/normal-trial-1
```

The sweep uses the same 100 JPEGs at 10 arrivals per second for client windows
1, 2, 4, 8 and 16. It prints a comparison table and saves
`window-results.csv` for a spreadsheet. Each `window-N/` folder preserves
the raw client events, per-frame rows, input hashes, configuration and summary;
`window-N-console.log` preserves terminal output. The mean delay is calculated
from acknowledged per-frame first-submit-to-receipt measurements. The frame
rate comes from the benchmark's full arrival-to-last-receipt duration. Retries
and incomplete runs are marked in the comparison table. Use a fresh output
directory and a matching condition label for each Network Link Conditioner
profile. Keep the profile fixed during each sweep, and leave server tokens at
least as high as the largest client window.
