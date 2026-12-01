# Architecture

Source: the checkpoint 1 deck, `docs/materials/DataForaging_Checkpoint1Presentation.pdf`.
Vocabulary follows it. *Data foraging* is the whole problem, the cache is the
*hoard*, and draining it after a link returns is *reintegration*.

## Pipeline

```
images ──> model ──> tagging ──> [route by state] ──> transfer ──> cloudlet
                                        │                 ▲
                                        └────> cache ─────┘
                                                 (drains while reintegrating)

link drives the state. sim wraps everything with traces and metrics.
```

`model` and `tagging` run in every state. Every frame leaves `tagging` as a
**scored frame**: image + priority + metadata, defined in `protocol.py`. That
scored frame is the boundary between perception and everything downstream.
Downstream decides whether to keep it, when to send it, and how.

## Modules (`src/tagurit/`)

| Module | Responsibility |
|---|---|
| `protocol.py` | Shared image handoff datatype, priority validation, and the opaque state a tagger keeps with a frame for rescoring |
| `orchestrator.py` | Edge pipeline: stamps captured image bytes, tags the newest one off the event loop into an `ImageFrame` whenever the tagger is free, dropping images that go stale while it is busy, and runs the client on the tagged frames |
| `model/` | Tile-scoring models behind `scorer.TileScorer`, and `scorer.WindowedTileScorer` for scorers that remember recent frames: anomalib PatchCore, query-only CLIP with window novelty through `transformers`, the novelty window and its scale, shared tile preprocessing, tiling, device choice; owned by Elias |
| `tagging/` | Frame priority from the most unusual tile, frames fed in capture order to windowed scorers, a non-saturating score mapping, saved bundles, and the time-aware send order for banked frames (`order`); owned by Elias |
| `client/frame_scheduler.py` | State transitions, live queue (capture order, detections first), priority bank with an optional caller-supplied send order, arbitration and in-flight frame ownership |
| `client/adaptive_window.py` | Optional client-window probing from recent receipt delay and throughput |
| `client/scheduler_datatypes.py` | Operating states, internal priority bank entries and the bank order's signature |
| `client/rolling_metrics.py` | Recent validated receipt delay and acknowledged frame rate |
| `client/gabriel_transport.py` | One Gabriel image producer, receipt matching, timeouts, retries and communication-health reporting |
| `client/encoder_selection.py` | Startup selection of Jetson H.264 hardware or portable software encoding |
| `client/jetson_h264.py` | Persistent Jetson GStreamer V4L2 H.264 encoder of independent images at QP 29 |
| `client/main.py` | Runs the scheduler and transport with a caller-supplied asynchronous frame source |
| `cloudlet/` | Gabriel receiver, image validation, duplicate tracking and receipts |
| `shared/image_protocol.py` | Wire message and receipt types, encoding, decoding and content hashes |
| `shared/telemetry.py` | Optional CSV event recording for timing experiments |
| `sim/flow_metrics.py` | Per-frame and aggregate baseline timing summaries |
| `shared/image_codec.py` | Software H.264/H.265 encoding and decoding of independent frames |
| `mission/` | Mission control for the live demo, outside the system it shows: `link` (TCP relay that emulates the radio), `profiles` (when the link is up, down or capped), `query` (query changes from cloudlet to scout over the link), `catalogue` (missions on disk), `runner` (flies one mission through `orchestrator.run` and watches it), `debrief` (the run's record and results), `baseline` (the same run replayed in capture order), `vitals` (the scout's power, memory and GPU load from `tegrastats`), `server` (aiohttp, serves `static/`), `cloudlet` (launcher for the laptop side) and `sweep` (a standalone flow-control measurement under uplink caps, written to `data/sweeps/`) |
| `sim/` | Manifest image feeder, scheduled connectivity, console demo, dataset trace loaders (box-annotated and frame-labelled), synthetic sparse crops, normal-tile sampling and ranking metrics |

`sim/run_client.py` starts the queueing demo by supplying pre-scored sample
frames to `client/main.py`. `sim/run_pipeline.py` is the end-to-end demo: it
replays a dataset as captured image bytes into `orchestrator.run`, which tags
each one with a bundle and feeds the same client, while `sim/pipeline_view.py`
draws a live dashboard of the latest frame and the bank and live queue in
send order, the latest frame sent marked, optionally recorded to MP4. The orchestrator takes
images from any source and never imports `sim/`, so a camera source plugs in
the same way.
The pipeline accepts `--adaptive-window` and `--events` so scored frames use
the same optional client controller and event log as the queueing demo.

## Tagging

A frame is decoded and cut into a grid of square tiles (512 px by default
for PatchCore, 224 px for CLIP), because aerial targets are a few dozen
pixels across and would vanish if the whole frame were resized to the
model's input. A `TileScorer` gives each tile
a raw score. The frame's raw score is its highest tile score, and
`s / (s + reference)` maps it into [0, 1). The mapping never saturates, so
the bank's highest-score-first order is preserved instead of collapsing into
ties at 1.0. `reference` is a high percentile of scores on target-free tiles,
so 0.5 means "as unusual as the most unusual normal tiles".

The CLIP scorer (`model/clip.py`) embeds each tile once and scores it on two
terms. The query term is the tile's best dot product with "an aerial photo
of {phrase}." minus "an aerial photo.", with no reject phrases. The novelty
term is its distance to the nearest tile of the last 20 tagged frames
(`model/novelty.py`, `ClipConfig.window_frames`), so a target that stays in
view fades. The window counts frames, not seconds: its memory and search
cost are fixed at any frame rate, it is never empty after a flight's first
frame, and a recorded flight scores the same at any replay speed. On arrival
each term becomes a percentile: the query against target-free calibration
tiles saved in the bundle, novelty against a sample of the flight's earlier
novelty. A tile scores the mean of the two percentiles, as a non-saturating
log-odds. `Tagger.tag` scores each frame as the next one of the flight, so
frames must be tagged in capture order. Scoring reads no clock, so only
`Tagger.reset` starts a new flight. The scorer keeps the text encoder, so `set_targets`
switches the query on board, and `retarget` rescores stored tile
embeddings and novelty percentiles against a new query with one matrix
product. `scripts/calibrate_clip.py` builds a bundle.

A mission change is a new set of query phrases. `orchestrator.run` takes
them as `missions`: for each one it switches the tagger's query
(`Tagger.set_targets`), so frames tagged from then on use it, and hands the
client a rescorer. The client gives the rescorer every frame still waiting
in the live queue or the bank and replaces their priorities
(`FrameScheduler.reprioritize`), then again for any frame that arrived
meanwhile. Rescoring reads no image: a CLIP-tagged `ImageFrame` carries
`kept`, the frame's tile embeddings in half precision and the novelty its
tiles had on arrival, about 25 KB for 24 tiles, and `Tagger.rescore` turns
those into new priorities with one matrix product (`clip.retarget`). The
client holds `kept` as long as it holds the frame and never looks inside
or transmits it. Encounters regroup on their own, since the bank order
derives them from priorities on every turn.

`tagging/order.py` says which banked frame to send next, from capture
times and priorities alone. A frame at or above the bundle's detection
threshold (`Tagger.detection`) is a detection, and detections at most 10 s
apart form an encounter. Unlike the novelty window, the gap is in seconds
of capture time: how long ago something was seen is what the order is
about. Detections go first, in passes: each encounter
gets one frame, its best, before any gets a second, and the newest
encounter goes first within a pass. A recent sighting is sent before an
old one, and an old sighting seen once still goes before any repeat and
before every frame below the threshold; those follow by priority.
Encounters are derived from the frames on every call, so rescoring the
bank for a new query regroups them. The threshold is a fixed 0.798
(`tagging.order.DETECTION_THRESHOLD`), which `calibrate_clip.py` writes into
every bundle and which needs no labelled flight: priority is already a
normalised score. Calibrated the old way, at the 99.5th percentile of the
priorities of target-free frames, two mission flights came to 0.801 and
0.803, and for "a person" a fixed 0.80 found the same 7 of 7 sightings
with the same false encounters. It is set a little lower, at 0.798, because
one sighting's best frame scores 0.7998 on the Jetson and 0.8001 on a laptop,
so 0.80 found it on one machine and missed it on the other. A percentile over unlabelled frames, of
another flight or rolling over the flight itself, did worse, because it
flags a fixed share of frames whatever the share that holds a target.
`--detection-percentile` still calibrates from labelled frames. A bundle whose novelty window is
still in seconds does not load; rebuild it with `calibrate_clip.py`.

PatchCore runs through anomalib: a frozen WideResNet-50
embeds patches, and a tile's score is its largest distance to a memory bank
of patches from normal tiles. `scripts/fit_patchcore.py` builds the bank
from tiles that no ground-truth box comes near and saves a bundle directory;
`scripts/score_trace.py` scores held-out frames, reports frame-level and
tile-level ranking metrics, and can write a manifest the client demo replays. Fitting holds
every embedding in memory, so it runs on a laptop or the cloudlet; the edge
device only loads a bundle and scores. Fitting always runs in float32; a
bundle can score in float16, which matters on tensor-core GPUs such as the
Jetson's and changes scores by well under one percent.

Evaluation needs only frame-level labels: does a frame hold something worth
sending. `TraceFrame.target` carries such a label, and `TraceFrame.has_target`
falls back to boxes for box-annotated datasets. `sim/framelist.py` reads
frame-labelled sequences from folders with a `frames.csv`. Public aerial
datasets put a target in almost every frame, so `scripts/make_sparse.py`
builds sparse streams from them by cutting fixed-size crops of real frames:
mostly windows no target box comes near, and a set share that hold one whole
target. Targets are every labelled object by default, or only the classes
given with `--classes`, so a stream for one query keeps other objects in its
empty crops.

## States

| State | Incoming frames | Transmission |
|---|---|---|
| Connected | Enter the live queue | Send live frames in arrival order, detections first |
| Disconnected | Enter the priority bank | Select no new frames for transmission |
| Reintegrating | Enter the live queue | Share turns between live traffic and the priority bank |

The live queue is sent in arrival order. Given a detection threshold
(`detection_threshold` through `orchestrator.run`, which mission control sets
from the bundle), a waiting live frame at or above it goes before the live
frames below it, which keep arrival order. Among the waiting live detections
the supplied bank order chooses, as it does in the bank: one frame per
encounter before any repeat, newest encounter first, counting frames already
sent. Without a bank order the oldest detection goes. On a link that keeps up
the queue holds a frame or two and this changes nothing; on a slow link that
stays connected it is what gets a sighting out ahead of the backlog.

The priority bank selects the highest score first, with arrival order
breaking ties. When the orchestrator's caller supplies a bank order, the
bank asks it instead on every stored turn, passing the capture time and
priority of each waiting frame and of every frame already acknowledged
or still in flight, from either queue. The demo supplies `tagging.order.next_frame` whenever
the bundle has a detection threshold, so the bank sends one frame per
encounter before any repeat, newest encounter first, and a detection that
already went out live counts towards its encounter. The scheduler never
imports `tagging/`; the order is passed in. The default reintegration ratio is two live turns per
stored turn. Stored traffic can use a live turn when the live queue is empty.

The bank can be given a capacity in frames (`client.config.BANK_CAPACITY`, or
`bank_capacity` through `orchestrator.run`; none by default). A frame
entering a full bank, on arrival or moved over from the live queue, evicts
the lowest priority held only when its own is higher; otherwise the entering
frame is the one not kept. Evicted frames are gone for good and are reported
as `EVICT` events. The capacity never applies to the live queue or to frames
in flight.

The transport reports communication availability to the scheduler:

- Connection errors, closed connections or receipt timeouts trigger Disconnected
- Successful Gabriel registration restores availability
- Restored availability triggers Reintegrating if stored work remains,
  otherwise Connected
- Reintegrating returns to Connected after the final stored frame is acknowledged
- Another communication failure returns Reintegrating to Disconnected

A stored frame awaiting acknowledgment still counts as stored work.

The current demo uses actual transport health. The schedule in
`sim/connectivity.py` is available for separate simulation tests.

## Delivery and recovery

The fixed client window is configurable and defaults to two reserved images.
Optional adaptive mode starts at four and probes limits 1, 2, 4 and 8.
It counts both encoding and awaiting-receipt work. Each frame remains in a map
owned by the scheduler until its matching receipt; acknowledgments may arrive
out of order. Gabriel grants a separate server credit budget at registration.
The effective sending limit is bounded by both budgets. A validated receipt
releases exactly one application slot; invalid receipts halt the transport.
Shrinking the client limit retains outstanding frames and blocks new
reservations until receipts bring the count below the limit. Replayed frames
also respect the new active-submission limit. Default artificial send pacing
is zero.

Each transmission includes a session UUID, frame ID and image hash.
The client releases a frame only after receiving a matching receipt.
The default selects a hardware H.264 encoder at QP 29 after a successful
startup encode/decode probe, or falls back to software H.264 at CRF 32.
`--encoder software` forces the portable encoder and `--encoder hardware`
requires the Jetson backend. Each JPEG becomes an independent H.264 frame.
The wire header identifies its codec and original dimensions. The
encoded bytes are retained unchanged across retries, and the cloudlet decodes
them before returning a receipt.

Connection failures and receipt timeouts cause the client to clean up the
old connection, wait, and reconnect. All unresolved images are replayed in reservation order before new work, using
the same identities and encoded bytes. Each submitted frame has its own receipt
deadline. Reconnection resets connection credits and submission times, while
retaining payloads; callbacks from old connections are ignored.

The receiver validates and decodes a new image, then retains it and its
receipt before returning the acknowledgment. Matching retries return the
original receipt without accepting another copy. Reusing an identity with
different contents is rejected.

Queues and accepted-image records are memory-only. Delivery recovery assumes
both applications remain running, sufficient memory remains available, and
communication eventually allows the retained work to be delivered.

## Mission control

`mission/` is the live demo's control room. It drives the real system and
changes none of it: nothing outside `mission/` imports it, and the client,
cloudlet and orchestrator run exactly as they do without it.

Two processes. On the laptop, `python -m tagurit.mission.cloudlet` starts the
unchanged image receiver and a query service. Gabriel's server accepts local
connections only, so the receiver listens on a loopback port and a plain
forwarder on the public port carries the scout's connections to it. On the scout,
`python -m tagurit.mission.server` listens on the port the client already
sends to (`client.config.GABRIEL_ENDPOINT`) and relays to the cloudlet, so the
client needs no setting; it also flies the missions and serves the page. The
page and its control traffic do not cross the emulated link: they are
instrumentation, and the page says which of its panels a real operator would
not have.

The link (`mission/link.py`) is a TCP relay. Down is a blackhole: nothing is
forwarded and nothing refused, so the client learns of an outage only from its
own receipt timeout. Bytes already accepted wait and cross when the link
returns; a connection attempted during an outage is held, and dropped
unanswered if the caller gives up. A rate cap paces each direction as a serial
line. A profile (`mission/profiles.py`) says what the link is at each mission
second: steady, random (exponential spells, some of them caps), Weibull
(heavy-tailed outages), malicious (cut when a detection is tagged, short
windows given back), low bandwidth (a constant cap), or manual. Seeded
profiles repeat for a seed.

A query change crosses the link for real (`mission/query.py`). The cloudlet's
query service sends the new phrases to the scout and resends every 2 s until
the scout acknowledges, counting attempts; the scout's end hands each new
query to `orchestrator.run` as its `missions`. The operator's request reaches
the service directly, since the operator sits at the cloudlet.

A mission is a folder under `data/missions/<id>/`: frames, `frames.csv`,
`boxes.csv`, an optional `preview.mp4`, and a `mission.json` naming the tagger
bundle it is flown with. Most of a flight shows nothing, so `mission.json` may
also list `clips`, each a name with a start and an end on the video's clock;
every clip is a mission of its own (`<id>-<start>-<end>`), listed before the
full flight, with its own frames, mission time from 0 and sightings cut at its
edges, and a run of it is logged and debriefed over the clip alone. The runner (`mission/runner.py`) loads each bundle
once, replays the frames on the camera's schedule into `orchestrator.run` with
the encounter bank order, and watches through public interfaces only: a
wrapper around the tagger, the client's report text and the scheduler's
counts. Which queue each frame is in comes from that report text, which is
how the page shows the head of the live queue beside the bank's. Each run names its H.264 encoder, hardware or software; the
server probes for the hardware one once at start, as the client does, and
refuses a run that asks for it where it is missing. The run records the
choice and what the client reported it selected. A run can be stopped or
reset at any time. A run ends when the mission's last frame has been
captured: nothing is drained afterwards, and frames still on the scout are
counted as left there, with the targets that were only in them. Each run writes `data/runs/<run>/`: the client's event CSV, the link
history, a per-frame table and the debrief.

The debrief (`mission/debrief.py`) counts success per target, by one rule: a
frame is positive only if it holds a class the scout was looking for when
that frame was tagged. A sighting (a label on consecutive frames) is relevant
when one of its frames is positive, found when a positive frame was a
detection, delivered when one reached the cloudlet. A query maps to a class
by dropping a leading article and matching the class name exactly; frames
tagged under any other wording have no ground truth and are left out of the
precision, recall, F1 and accuracy counts.

The debrief also separates what the scout did from what the link did to it.
`mission/baseline.py` replays the run first in, first out: every receipt of
the run is a slot spent on the oldest frame held, so the baseline sees the
same link and differs only in order (with a bank cap its queue holds that
many frames and drops arrivals while full). Each target's delay is also given
without the link's downtime inside it, and each outage with how long the
scout took to notice it and to resume. Per run the debrief records tagging
time per frame, the most image data the scout held at once, the bytes spent
on frames that never arrived and, on a Jetson, power, memory and GPU load
sampled by one `tegrastats` process kept for the server's lifetime.

## Stack

- Edge target: NVIDIA Jetson Orin NX 8GB; currently a laptop
- Cloudlet target: remote compute node; currently tested locally
- Models: PatchCore anomaly scoring through anomalib, and query-only CLIP with
  window novelty through Hugging Face `transformers` (optional `model` extra).
  New models load through `transformers` rather than model-specific packages
- Middleware: Gabriel client and server using WebSockets over TCP
- Mission control: aiohttp, in the optional `demo` extra; a static page with no
  build step and no external assets
- Python: 3.10+, with dependencies managed by uv. The Jetson runs 3.10,
  the only Python with CUDA PyTorch on JetPack 6

## Timing experiments

`scripts/benchmark_flow_control.py` runs a finite, preloaded JPEG sample with
explicit test priorities against a separately started cloudlet. Client event
logging and the send interval are optional parameters of `run_client`; the
regular demo accepts `--window` and `--send-interval` and records a per-frame
client CSV by default. It prints recent mean submit-to-receipt delay and
acknowledged frames per second at a configurable reporting interval. The
measurement horizon is separate from the in-flight limit. The baseline sets the interval to
zero and accepts `--window N` (default one for baseline compatibility). Raw events, input hashes, settings,
per-frame delays and summary statistics are saved under gitignored `data/`.
`scripts/benchmark_window_sweep.py` runs that benchmark sequentially for
multiple fixed windows, saving each run plus a comparison CSV. It requires a
separately running receiver and records the operator's network-condition label;
it does not change the network profile itself.
The finite benchmark also has an interactive marker mode. The operator changes
Network Link Conditioner manually and types the new profile into the client
terminal. A marker in the same client event CSV and a concise console log align
those switch times with the rolling measurements and adaptive window changes.
The cloudlet's optional `--events` CSV records acceptance using the same session
and frame identity without changing the image wire format.

Queue delay ends at scheduler selection; encoding is measured separately.
Send-to-receipt starts at the encoded payload handoff to Gabriel, after encoding,
and includes transport scheduling and cloudlet decoding. It is not network RTT.
Durations use client monotonic time, never subtraction of server/client clocks.
Retries preserve bytes and the original arrival event; retry-free latency
percentiles exclude them. Incomplete runs retain unfinished rows.

The cloudlet accepts `--tokens N` and `--queue-size N`. Its queue defaults to
at least N and rejects smaller explicit values. Capacity sizing assumes one
producer; additional clients share the server queue and may cause overload.
The server allowance must be at least the desired client window to exercise
that window fully. Optional adaptive mode changes only the client limit.
Every measurement window (five seconds through `orchestrator.run`, ten in
`sim.run_client`) with at least three receipts it checks them, reducing the limit
when mean first-submit-to-receipt delay exceeds one second and probing upward
only when waiting frames can use another slot. A probe is kept only if
acknowledged frames per second improves by at least three percent without
exceeding the delay target, and a failed probe or a step down waits four
seconds before the next probe. Connection failures cause an immediate step down.
Window changes and reasons are recorded in client CSV events. These settings
are initial heuristics rather than a physical bandwidth estimate.

## Known limitations

- Frames arriving before an outage is detected enter the live queue and remain
  there after disconnection is detected; moving or scoring this backlog is unresolved
- A receipt timeout cannot distinguish network failure from slow transmission
  or slow server processing
- Physical available bandwidth is not measured; adaptive mode uses receipt feedback
- Stopping either application loses its in-memory records
- The repeating demo stops immediately on Ctrl+C and may leave queued frames
- The receiver accepts images but does not yet run a heavy model
- Jetson hardware encoding rebuilds its GStreamer pipeline on image resolution
  changes; mixed-resolution streams pay this startup cost repeatedly
- The orchestrator drops an image only for being stale or, with
  `min_interval`, too soon after the last one tagged; it does not test
  whether the picture changed. Consecutive drone frames always differ
  somewhere by more than a small target would (measured on VisDrone and
  SeaDronesSee), so a pixel-change test that is safe for small targets
  would drop nothing in flight
- The scheduler keeps the capture time and priority of every acknowledged
  frame for the bank order and reads the whole bank on each stored turn,
  which is fine for thousands of frames and unbounded beyond that
- The priority reference is calibrated on tiles, while frames take the
  maximum over many tiles, so target-free frames land somewhat above 0.5
- PatchCore treats anything absent from its bank as unusual: new terrain,
  lighting or camera altitude raises every score until the bank is refitted
- CLIP's novelty is neutral for a flight's first 200 tiles, until its scale
  has a sample, so those frames are ranked by the query alone
- A mission change reaches the scout through `run_pipeline`'s `--retarget` flag or
  through mission control's own query channel; the Gabriel receiver itself cannot send one. The priority scale and detection
  threshold are kept across a query change, which relies on the query term
  being rescaled against the bundle's calibration tiles and is untested
- Acknowledged frames give up their kept embeddings, so after a query
  change the bank order forgets what was already delivered and every
  encounter is owed a first frame again
- PatchCore bundles, and CLIP bundles built before the threshold was
  added, carry no detection threshold; with those the bank sends by
  priority alone
- The novelty window counts tagged frames, so what it spans depends on
  what a frame is. The default of 20 was chosen on the sparse streams, as
  10 s at two frames a second, and has not been checked on whole camera
  frames
- A frame count cannot see a pause: the first frames after a break in
  capture are compared with the last ones before it. Only `Tagger.reset`
  starts a new flight
- The demo stamps frames with replay times, not the dataset's, so a replay faster than one
  frame every few seconds puts all its detections in one encounter
- An empty frame above the detection threshold within 10 s of two
  encounters joins them into one, so a low threshold merges encounters; the
  sparse streams, with several crops per moment, do this more than a real
  1 fps stream would
- The send order was tested only on SeaDronesSee, whose targets are counted
  by the same 10 s rule that defines an encounter, and never on a mission
  long enough for a target to be seen again hours later
- The sparse streams are synthetic: crops are smaller than real frames, empty
  crops may hold unannotated targets, and they share scenes with the fit data
- Empty crops that clear every object sit away from where objects gather, off
  the streets in a city, so scenery alone partly separates them from target
  crops; per-class streams (`make_sparse.py --classes`) let empty crops keep
  other objects
- Mission control's link acts on the byte stream, not on packets: there is no
  loss or reordering, only stalls, and a rate cap is applied per relayed port
- The client notices a blackhole only when a receipt is 10 s late, so an outage
  shorter than that is a stall it never reports: on the random profile three of
  nine outages (3 to 6 s) left the scout CONNECTED throughout
- Mission frames are about 290 kB each on the wire with software H.264, so two
  frames a second need about 4.7 Mbps. Under a lower cap the scout stays
  CONNECTED and falls behind: nothing is banked, the live queue grows without
  limit (the bank's capacity does not apply to it), detections in it are sent
  first and the rest follow in capture order. At 1 Mbps it delivered 0.4
  frames a second
- Below about 500 kbps with the fixed window of 2, a frame takes over 10 s, its
  receipt times out and it is sent again from the start: at 300 kbps 7 of 12
  frames arrived in 140 s with 12 resends, where 500 kbps delivered all 12 in
  54 s. The low-bandwidth profile is therefore capped at 1 Mbps
- A frame's receipt deadline counts from the last receipt for a frame ahead of
  it on the connection, so a capped link that keeps returning receipts is not
  taken for a lost one whatever the window. A single frame must still cross in
  10 s, which needs about 340 kbps for a 417 kB hardware frame; below that
  every frame times out and is sent again
- A frame the video encoder cannot encode ends the run as failed with the
  encoder's message; there is no fallback to the other encoder mid-run
- The malicious profile reacts to a tagged detection within a quarter second,
  which is usually after that frame has already been sent
- A run's "cost of sending every frame" is an estimate from the frames that
  were sent, since unsent frames are never encoded
- Mission control has run on a laptop only, with both sides on one machine
- The Jetson's JetPack 6 has CUDA PyTorch only for Python 3.10, so the
  Jetson and the laptop run different torch releases. The Jetson AI Lab's
  Python 3.12 build needs glibc 2.38 (Ubuntu 22.04 has 2.35), and PyPI's
  aarch64 wheels need a newer CUDA driver and fall back to the CPU

## Deferred

- Real camera input as an orchestrator image source
- Adaptive codec or quality selection
- Embedding transmission
- Live learning on the cloudlet
- Bandwidth-aware scheduling and transmission
- A custom transport replacing Gabriel
- Multimodal input beyond images
- Native implementations for selected systems components
