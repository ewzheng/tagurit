/*
 * tagurit mission control: the data contract, and a mock server that speaks it.
 *
 * This file is the contract of record. The page (app.js) talks to the server only through
 * the endpoints and messages described here; with ?mock=1, or when no server answers, the
 * mock below answers instead and runs a simulated mission.
 *
 * Conventions
 *   - Times ending in _s are seconds from mission start (floats). The page shows them as m:ss.
 *   - Rates are kilobits per second. kbps: null means the link is not capped.
 *   - A frame id is the scout's frame number within one run. Images are addressed by run and
 *     frame, so the debrief of an earlier run can still show its frames.
 *   - "truth" fields come from the dataset's labels and "scout" fields from the scout's side
 *     of the link. A real operator has neither; the page marks them as instrumentation.
 *
 * REST
 *   GET  /api/options
 *        -> { missions:   [{ id, name, group, clip, duration_s, frames, fps,
 *                             classes: [label], targets, preview_url, poster_url }],
 *                            a mission is a whole flight or a clip cut from one.
 *                            group: the video's name, shared by a flight and its clips
 *                            clip: { start_s, end_s } in seconds of the video, or null for
 *                                  the whole flight; a clip's id is <video id>-<start>-<end>
 *                            preview_url: a small video for the setup screen, or null; it
 *                                  may end in a media fragment (#t=start,end) so that only
 *                                  the clip plays
 *                            poster_url: a still shown before it plays
 *                            listed in the order to show them: each video's clips, then
 *                            its whole flight
 *             profiles:   [{ id, name, description, manual }],
 *             encoders:   [{ id, name, available }],   "hardware" and "software" H.264;
 *                            one that is not available cannot be chosen
 *             presets:    [phrase],
 *             bank_caps:  [frames | null],   bank capacities on offer; null is no cap
 *             defaults:   { mission, profile, seed, query: [phrase], adaptive_window,
 *                           encoder, bank_cap } }
 *   POST /api/mission/start  { mission, profile, seed, query: [phrase], adaptive_window,
 *                              encoder, bank_cap }
 *                            the bank always sends by encounter; there is no order to choose
 *        -> { ok: true, run_id } | { ok: false, error }
 *   POST /api/mission/stop   {}  -> { ok }     ends the run now; the debrief is still built
 *   POST /api/mission/reset  {}  -> { ok }     back to idle, from any phase
 *   POST /api/query          { phrases: [phrase] } -> { ok }   queued at the cloudlet; see query
 *   POST /api/link           { mode: "up" | "down" | "rate", kbps } -> { ok }
 *                            manual profile only; mode "rate" sets the cap, kbps null removes it
 *   GET  /api/frame/{run_id}/{frame_id}.jpg     the frame as captured
 *   GET  /api/thumb/{run_id}/{frame_id}.jpg     about 320 px wide
 *   GET  /api/debrief                 -> Debrief of the current run, once phase is "ended"
 *   GET  /api/runs                    -> [RunSummary], newest first
 *   GET  /api/runs/{run_id}/debrief   -> Debrief
 *   GET  /api/runs/{run_id}/log.csv   the client event log (download)
 *
 * WebSocket /ws  (server to page only, JSON text messages)
 *   { type: "hello", run_id, points: [Point] }   once per connection: the chart so far
 *   { type: "point", ...Point }                  about once a second while a run is active
 *   { type: "state", ...State }                  about four times a second, always
 *
 * State
 *   { run_id,                        null when idle
 *     phase,                         "idle" | "running" | "ended"
 *                                    a run ends when the mission's last frame is captured;
 *                                    nothing is drained afterwards
 *     config: { mission, profile, seed, adaptive_window, encoder, encoder_name, bank_cap } | null,
 *                                    bank_cap: most frames the bank may hold, or null. A frame
 *                                    entering a full bank replaces the lowest priority held
 *                                    only when its own is higher; evicted frames are gone
 *                                    encoder: the id asked for; encoder_name: what the
 *                                    client reported it is using, e.g. "software H.264,
 *                                    CRF 32", or null before it has
 *     elapsed_s, duration_s,
 *     threshold,                     priority from which a frame is a detection
 *     error,                         why the run failed, or null
 *     link:  { up, kbps, since_s, manual },        truth: what the link really is
 *     scout: { state, since_s },                   scout: "STARTING" | "CONNECTED" |
 *                                                  "DISCONNECTED" | "REINTEGRATING"
 *     query: { active: [phrase],     what the scout is tagging with right now
 *              classes: [label],     dataset classes the active query maps to; [] when the
 *                                    query is free text with no ground truth
 *              pending: null | { id, phrases, requested_s, attempts },
 *              history: [{ id, phrases, requested_s, delivered_s, attempts }] },  oldest first
 *     frame: null | { id, t_s, priority, detection, tile: [x, y, w, h], truth: [label] },
 *                                    the latest tagged frame; tile is in fractions of the frame
 *     queues: { live, bank, inflight, window, bank_cap,
 *               bank_flagged },      banked frames at or above the threshold, sent first
 *     transmission: { status, attempt, unacknowledged, waiting_s, resending, resent },
 *                                    what the scout's sender is doing. status: "idle" |
 *                                    "connecting" | "sending" | "waiting" (a receipt is
 *                                    overdue, for waiting_s) | "lost" (the connection was
 *                                    given up) | "retrying" (connection attempt number
 *                                    `attempt` is under way) | "resending" (`resending`
 *                                    frames just went out again); resent totals the frames
 *                                    sent more than once
 *     live_head: [{ id, t_s, priority, detection, truth: [label],
 *                   in_flight, sending }],   frames the queue handed to the link come first:
 *                                    in_flight until their receipt arrives, and sending
 *                                    while the connection carrying them is up. Then its next
 *                                    frames to send: detections first, one per encounter as
 *                                    in the bank, then the rest in capture order, <= 6
 *     bank_head: [{ same }],          the bank's next frames in its send order, <= 6
 *     delivered: [{ id, t_s, delivered_s, priority, from, truth: [label] }],  newest first, <= 8
 *                                    from: "live" | "bank"
 *     traffic: { bytes, now_kbps, avg_kbps, frames_tagged, frames_delivered, frames_evicted },
 *     targets: { seen, found, delivered } }        truth: sightings of the queried classes
 *
 * Point
 *   { t_s, bank, live, inflight, window, link_up, kbps, scout, sent_kbps }
 *
 * RunSummary
 *   { id, started_at, mission, mission_name, profile, seed, adaptive_window,
 *     encoder, encoder_name,
 *     query: [phrase], duration_s, targets_present, targets_delivered,
 *     ended,                         "completed" | "stopped" | "failed"
 *     error }                        why it failed, or null
 *
 * Debrief
 *   { run: RunSummary,
 *     headline: { has_truth,          false when no query mapped to a labelled class
 *                 targets_present, targets_found, targets_delivered,
 *                 delay_median_s, delay_worst_s,     first sight to first delivered frame
 *                 delay_up_median_s, delay_up_worst_s,   the same without link downtime
 *                 frames_captured, frames_tagged, frames_delivered,
 *                 frames_stranded,            frames still on the scout when the run ended
 *                 frames_stranded_positive,   of those, the ones holding a queried class
 *                 targets_stranded,           queried sightings of which no frame was delivered
 *                 targets_stranded_found,     of those, the ones the tagger had flagged
 *                 frames_evicted,             frames the bank cap removed, never delivered
 *                 frames_evicted_positive,    of those, the ones holding a queried class
 *                 targets_evicted,            queried sightings whose frames were all evicted
 *                 targets_evicted_found,      of those, the ones the tagger had flagged
 *                 bytes_delivered,            wire bytes of the frames that arrived; the
 *                                    rest of bytes_sent went on frames cut off on the way
 *                 bank_peak,                  most frames the bank held at once
 *                 held_peak_bytes,            most image data the scout held undelivered at once
 *                 tag_ms_median, tag_ms_p95,  milliseconds the tagger took per frame
 *                 bytes_sent, avg_kbps, bytes_all_frames,   the last is an estimate (mean
 *                                    wire size of the frames sent, times frames tagged);
 *                                    the server also sends bytes_all_frames_estimated: true
 *                 outages, outage_s,
 *                 outage_noticed_s,           median seconds from link down to the scout
 *                                    believing itself disconnected; null when never measured
 *                 outage_resumed_s },         median seconds from link up to the next receipt
 *     baseline: { order: "capture",   the same run replayed first in, first out: every
 *                                    receipt of the run is a slot spent on the oldest frame
 *                                    held. Absent from debriefs saved before it existed
 *                 targets_delivered,          queried sightings it delivers
 *                 targets_missed,             of those the run delivered, the ones it never does
 *                 delay_median_s, delay_worst_s,   over the targets the run delivered; null
 *                                    when that one is never delivered
 *                 frames_delivered },
 *     outage_rows: [{ start_s, end_s, noticed_after_s, resumed_after_s }],
 *     scout: null | { samples, power_w_mean, power_w_peak, ram_mb_peak, ram_mb_total,
 *                     gpu_percent_mean },   the scout's power, memory and GPU load over the
 *                                    run, each null where not reported; null off a Jetson
 *     points: [Point],
 *     queries: [{ id, phrases, requested_s, delivered_s, attempts }],
 *     deliveries: [{ id, t_s, delivered_s, from, priority, bytes, truth: [label],
 *                    target }],       in send order; target is a queried-class sighting
 *     targets: [{ id, label, first_s, last_s, frames, relevant, found, found_s,
 *                 delivered, delivered_s, delay_s, delay_up_s,
 *                 baseline_delivered_s, baseline_delay_s, frame_id }],
 *                                    every labelled sighting; relevant when its class was queried;
 *                                    frame_id is the frame to show for it
 *     classes: [{ label, queried, sightings, sightings_delivered, frames, frames_sent }],
 *     tagging: null | {               null when no query mapped to a labelled class
 *       frame:  { tp, fp, fn, tn, precision, recall, f1, accuracy, accuracy_if_all_empty },
 *                                    a frame is a detection when its priority reached the
 *                                    threshold, and positive when it holds the class that
 *                                    was queried when it was tagged
 *       target: { sightings, found, encounters, real, precision, recall, f1 } },
 *                                    recall = found / sightings; precision = real /
 *                                    encounters, an encounter being detections at most 10 s
 *                                    apart and real when one of its frames is positive.
 *                                    A ratio with a zero denominator is null
 *     labels_note,                    how the ground truth was made
 *     downloads: { log, debrief } }   URLs
 */
(function () {
  "use strict";

  const THRESHOLD = 0.8;
  const CAPTURE_INTERVAL = 0.5;
  const ENCOUNTER_GAP = 10;

  function sightings(rows) {
    return rows.map((row, i) => ({ id: i + 1, label: row[0], first: row[1], last: row[2] }));
  }

  // Sightings follow the two real videos' labels files, in mission seconds.
  const MISSIONS = {
    intermittent1: {
      id: "intermittent1",
      name: "Intermittent 1",
      duration_s: 489,
      fps: 2,
      frames: 979,
      first_frame: 540, // the mission starts 0:18 into the video
      poster_frame: 4575,
      classes: ["person", "car", "bicycle", "bottle", "duffel bag", "plastic scrap"],
      sightings: sightings([
        ["bottle", 23.0, 42.1],
        ["person", 128.6, 135.7],
        ["bicycle", 141.6, 144.7],
        ["person", 204.6, 208.2],
        ["person", 225.2, 228.3],
        ["duffel bag", 238.2, 240.3],
        ["duffel bag", 260.7, 261.8],
        ["plastic scrap", 276.7, 277.8],
        ["person", 452.9, 483.5],
        ["car", 463.9, 469.5],
      ]),
    },
    search_trial_924: {
      id: "search_trial_924",
      name: "Search trial 924",
      duration_s: 878,
      fps: 2,
      frames: 1756,
      first_frame: 0,
      poster_frame: 7380,
      classes: ["person", "bird", "concrete barrier", "plastic scrap"],
      sightings: sightings([
        ["plastic scrap", 126.6, 128.7],
        ["person", 245.7, 247.3],
        ["person", 460.4, 462.0],
        ["bird", 673.6, 674.7],
        ["person", 691.7, 693.2],
        ["concrete barrier", 843.3, 848.4],
      ]),
    },
  };

  // Two-minute clips of each video, as name, start and end in seconds of the video.
  const CLIPS = {
    intermittent1: [
      ["People in the grass", 130, 250],
      ["Walker and car", 385, 505],
    ],
    search_trial_924: [
      ["First person", 185, 305],
      ["Second person", 400, 520],
      ["Third person", 635, 760],
    ],
  };
  const VIDEO_FPS = 29.97;
  const ORDER = []; // mission ids as the setup screen lists them

  function nearestFrame(seconds) {
    return Math.round((seconds * VIDEO_FPS) / 15) * 15;
  }

  for (const flight of Object.values(MISSIONS)) {
    const offset = flight.first_frame / VIDEO_FPS; // where the flight starts in its video
    flight.video = flight.id;
    flight.group = flight.name;
    flight.clip = null;
    flight.fragment = offset > 1 ? `#t=${Math.round(offset)}` : "";
    for (const [name, start, end] of CLIPS[flight.id]) {
      const inside = flight.sightings
        .map((s) => ({ label: s.label, first: s.first + offset, last: s.last + offset }))
        .filter((s) => s.last >= start && s.first <= end)
        .map((s) => [s.label, Math.max(0, s.first - start), Math.min(end, s.last) - start]);
      const shown = inside.find((s) => s[0] === "person") || inside[0];
      const id = `${flight.id}-${start}-${end}`;
      MISSIONS[id] = {
        id,
        name,
        video: flight.id,
        group: flight.name,
        clip: { start_s: start, end_s: end },
        fragment: `#t=${start},${end}`,
        duration_s: end - start,
        fps: flight.fps,
        frames: (end - start) * flight.fps,
        first_frame: nearestFrame(start),
        poster_frame: nearestFrame(start + (shown ? (shown[1] + shown[2]) / 2 : (end - start) / 2)),
        classes: [...new Set(inside.map((s) => s[0]))],
        sightings: sightings(inside),
      };
      ORDER.push(id);
    }
    ORDER.push(flight.id);
  }

  /*
   * The real frames, when the page is served from the repository root: one JPEG for every
   * 15th frame of the video under data/missions/<video id>/, and a small preview.mp4.
   * footage is { root, missions: Set of video ids whose frames answered }; without it the
   * mock draws stand-ins.
   */
  let footage = null;
  const realBoxes = {}; // video id -> frame file -> [left, top, width, height]

  function frameFile(mission, frameId) {
    const number = mission.first_frame + (Number(frameId) - 1) * 15;
    return `frame_${String(number).padStart(6, "0")}.jpg`;
  }

  function hasFootage(mission) {
    return !!footage && footage.missions.has(mission.video);
  }

  function folder(mission) {
    return `${footage.root}data/missions/${mission.video}/`;
  }

  const OPTIONS = {
    get missions() {
      return ORDER.map((id) => MISSIONS[id]).map((m) => ({
        id: m.id,
        name: m.name,
        group: m.group,
        clip: m.clip,
        duration_s: m.duration_s,
        frames: m.frames,
        fps: m.fps,
        classes: m.classes,
        targets: m.sightings.length,
        preview_url: hasFootage(m) ? `${folder(m)}preview.mp4${m.fragment}` : null,
        poster_url: hasFootage(m)
          ? `${folder(m)}frame_${String(m.poster_frame).padStart(6, "0")}.jpg`
          : null,
      }));
    },
    profiles: [
      { id: "steady", name: "Steady", description: "", manual: false },
      {
        id: "random",
        name: "Random",
        description: "exponential outages",
        manual: false,
      },
      {
        id: "weibull",
        name: "Weibull",
        description: "heavy-tailed outages",
        manual: false,
      },
      {
        id: "malicious",
        name: "Malicious",
        description: "cuts on detection",
        manual: false,
      },
      {
        id: "low",
        name: "Low bandwidth",
        description: "1 Mbps cap",
        manual: false,
      },
      { id: "manual", name: "Manual", description: "", manual: true },
    ],
    encoders: [
      { id: "hardware", name: "Hardware", available: true },
      { id: "software", name: "Software", available: true },
    ],
    presets: ["a person", "a car", "a bicycle", "a bottle", "a duffel bag"],
    bank_caps: [null, 50, 25, 10],
    defaults: {
      mission: "intermittent1-130-250",
      profile: "random",
      seed: 7,
      query: ["a person"],
      adaptive_window: true,
      encoder: "hardware",
      bank_cap: null,
    },
  };

  const ENCODER_NAMES = { hardware: "hardware H.264, QP 29", software: "software H.264, CRF 32" };

  // What the real tagger scored on the two videos with the query "a person", from a bundle
  // calibrated on the other video. Used for a whole flight under that one query.
  const REAL_TAGGING = {
    intermittent1: {
      frame: { tp: 42, fp: 8, fn: 49, tn: 880 },
      target: { sightings: 4, found: 4, encounters: 7, real: 4 },
    },
    search_trial_924: {
      frame: { tp: 8, fp: 5, fn: 4, tn: 1739 },
      target: { sightings: 3, found: 3, encounters: 7, real: 3 },
    },
  };

  function ratio(part, whole) {
    return whole ? part / whole : null;
  }

  function f1(precision, recall) {
    return precision && recall ? (2 * precision * recall) / (precision + recall) : null;
  }

  function taggingFrom(frame, target) {
    const total = frame.tp + frame.fp + frame.fn + frame.tn;
    const precision = ratio(frame.tp, frame.tp + frame.fp);
    const recall = ratio(frame.tp, frame.tp + frame.fn);
    const targetPrecision = ratio(target.real, target.encounters);
    const targetRecall = ratio(target.found, target.sightings);
    return {
      frame: {
        ...frame,
        precision,
        recall,
        f1: f1(precision, recall),
        accuracy: ratio(frame.tp + frame.tn, total),
        accuracy_if_all_empty: ratio(frame.fp + frame.tn, total),
      },
      target: {
        ...target,
        precision: targetPrecision,
        recall: targetRecall,
        f1: f1(targetPrecision, targetRecall),
      },
    };
  }

  const SYNONYMS = {
    person: ["person", "people", "human", "man", "woman", "survivor", "someone", "body"],
    car: ["car", "vehicle", "suv", "truck"],
    bicycle: ["bicycle", "bike"],
    bottle: ["bottle"],
    "duffel bag": ["bag", "duffel"],
    "plastic scrap": ["plastic", "litter", "scrap", "debris"],
    bird: ["bird"],
    "concrete barrier": ["barrier", "concrete"],
  };

  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function hash(text) {
    let h = 2166136261;
    for (let i = 0; i < text.length; i++) {
      h ^= text.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  function classesFor(phrases, mission) {
    const found = [];
    for (const label of mission.classes) {
      const words = SYNONYMS[label] || [label];
      if (phrases.some((p) => words.some((w) => p.toLowerCase().includes(w)))) found.push(label);
    }
    return found;
  }

  function schedule(profile, r, horizon) {
    if (profile === "steady") return [{ from: 0, to: Infinity, up: true, kbps: null }];
    if (profile === "low") return [{ from: 0, to: Infinity, up: true, kbps: 1000 }];
    if (profile !== "random" && profile !== "weibull") return null; // decided as the run goes
    const expo = (mean) => -mean * Math.log(1 - r());
    const weibull = (k, scale) => scale * Math.pow(-Math.log(1 - r()), 1 / k);
    const rate = () => {
      const u = r();
      return u < 0.5 ? null : u < 0.8 ? 4000 : 1500;
    };
    const segments = [];
    let t = 0;
    let up = true;
    while (t < horizon) {
      let length;
      if (profile === "random") length = up ? expo(45) : expo(20);
      else length = up ? weibull(0.7, 40) : weibull(0.7, 18);
      length = Math.max(up ? (t === 0 ? 15 : 6) : 4, length);
      segments.push({ from: t, to: t + length, up, kbps: up ? rate() : null });
      t += length;
      up = !up;
    }
    return segments;
  }

  // ---- one simulated run -------------------------------------------------------------

  function Sim(config, id) {
    this.id = id;
    this.config = config;
    this.mission = MISSIONS[config.mission];
    this.r = rng(hash(config.mission + config.profile) ^ Math.imul(config.seed + 1, 2654435761));
    this.started_at = new Date().toISOString();
    this.t = 0;
    this.phase = "running";
    this.ended = null;
    this.frames = new Map();
    this.nextFrame = 1;
    this.nextCapture = 0;
    this.live = [];
    this.bank = [];
    this.evicted = 0; // frames the bank cap removed
    this.inflight = [];
    this.delivered = [];
    this.gone = []; // frames sent or in flight, for the encounter order
    this.window = config.adaptive_window ? 4 : 2;
    this.turn = 0;
    this.segments = schedule(config.profile, this.r, this.mission.duration_s + 90);
    this.link = { up: true, kbps: null, since_s: 0 };
    this.belief = { state: "STARTING", since_s: 0 };
    this.detectAt = null;
    this.reconnectAt = 1;
    this.lastMigrate = 0;
    this.cutUntil = 0; // malicious
    this.cutAllowedFrom = 12;
    this.latest = null;
    this.points = [];
    this.outbox = [];
    this.nextPoint = 0;
    this.bytes = 0;
    this.bytesAll = 0;
    this.recentBytes = [];
    this.delays = [];
    this.nextAdapt = 10;
    this.outages = 0;
    this.outage_s = 0;
    this.sightings = this.mission.sightings.map((s) => ({
      ...s,
      x: 0.15 + 0.7 * this.r(),
      hue: Math.floor(this.r() * 3),
      seen: false,
      frames: 0,
      found_s: null,
      delivered_s: null,
      frame_id: null,
    }));
    this.query = {
      active: config.query.slice(),
      pending: null,
      history: [
        { id: 0, phrases: config.query.slice(), requested_s: 0, delivered_s: 0, attempts: 1 },
      ],
    };
    this.queried = new Set(classesFor(config.query, this.mission));
    this.nextQueryId = 1;
  }

  Sim.prototype.classes = function () {
    return classesFor(this.query.active, this.mission);
  };

  Sim.prototype.score = function (frame) {
    const classes = this.classes();
    let p = 0.55 + frame.u1 * 0.16;
    if (frame.u3 < 0.008) p = 0.8 + frame.u2 * 0.05; // a false alarm
    for (const label of frame.truth) {
      if (classes.includes(label)) p = Math.max(p, 0.74 + frame.u2 * 0.16);
      else p = Math.max(p, 0.6 + frame.u2 * 0.12);
    }
    frame.priority = Math.round(p * 1000) / 1000;
    frame.detection = frame.priority >= THRESHOLD;
    if (frame.detection) {
      for (const s of this.sightings) {
        if (frame.targets.includes(s.id) && classes.includes(s.label) && s.found_s === null) {
          s.found_s = this.t;
        }
      }
    }
  };

  Sim.prototype.updateLink = function (t) {
    const before = this.link.up;
    const profile = this.config.profile;
    let up = this.link.up;
    let kbps = this.link.kbps;
    if (this.segments) {
      const segment = this.segments.find((s) => t >= s.from && t < s.to);
      up = segment.up;
      kbps = segment.up ? segment.kbps : null;
    } else if (profile === "malicious") {
      if (!this.link.up && t >= this.cutUntil) {
        up = true;
        this.cutAllowedFrom = t + 6 + this.r() * 6;
      } else if (this.link.up && this.maliciousTrigger && t >= this.cutAllowedFrom) {
        up = false;
        this.cutUntil = t + 20 + this.r() * 15;
      }
      this.maliciousTrigger = false;
      kbps = null;
    }
    if (profile !== "manual" && this.cap && up && (kbps === null || this.cap < kbps)) kbps = this.cap;
    if (up !== this.link.up || kbps !== this.link.kbps) {
      this.link = { up, kbps, since_s: t };
    }
    if (before && !this.link.up) {
      this.outages += 1;
      this.detectAt = t + 3 + this.r() * 7; // a blackhole is noticed by a receipt timeout
      this.reconnectAt = null;
    }
    if (!before && this.link.up) {
      this.reconnectAt = t + 0.5 + this.r() * 2.5;
      this.detectAt = null;
    }
  };

  Sim.prototype.setLink = function (mode, kbps) {
    if (this.phase === "ended") return false;
    if (this.config.profile !== "manual") {
      // Other profiles drive the link themselves and take only a cap set by hand.
      if (mode !== "rate") return false;
      this.cap = kbps || null;
      return true;
    }
    const before = this.link.up;
    if (mode === "down") this.link = { up: false, kbps: null, since_s: this.t };
    else if (mode === "up") this.link = { up: true, kbps: this.link.kbps, since_s: this.t };
    else this.link = { up: this.link.up, kbps: kbps || null, since_s: this.t };
    if (before && !this.link.up) {
      this.outages += 1;
      this.detectAt = this.t + 3 + this.r() * 7;
      this.reconnectAt = null;
    }
    if (!before && this.link.up) {
      this.reconnectAt = this.t + 0.5 + this.r() * 2.5;
      this.detectAt = null;
    }
    return true;
  };

  Sim.prototype.updateBelief = function (t) {
    const set = (state) => {
      if (this.belief.state !== state) this.belief = { state, since_s: t };
    };
    const state = this.belief.state;
    if (state !== "DISCONNECTED" && !this.link.up && this.detectAt !== null && t >= this.detectAt) {
      set("DISCONNECTED");
      this.lastMigrate = t;
      if (this.config.adaptive_window) this.window = Math.max(1, this.window >> 1);
    } else if (
      (state === "DISCONNECTED" || state === "STARTING") &&
      this.link.up &&
      this.reconnectAt !== null &&
      t >= this.reconnectAt
    ) {
      for (const entry of this.inflight) entry.remaining = entry.frame.bytes; // sent again
      const stored = this.bank.length > 0 || this.inflight.some((e) => e.from === "bank");
      set(stored ? "REINTEGRATING" : "CONNECTED");
    } else if (
      state === "REINTEGRATING" &&
      this.bank.length === 0 &&
      !this.inflight.some((e) => e.from === "bank")
    ) {
      set("CONNECTED");
    }
  };

  Sim.prototype.capture = function (t) {
    while (this.phase === "running" && t >= this.nextCapture) {
      const at = this.nextCapture;
      this.nextCapture = +(this.nextCapture + CAPTURE_INTERVAL).toFixed(3);
      if (at >= this.mission.duration_s) {
        this.finish("completed"); // no draining: what is still on the scout stays there
        break;
      }
      const inView = this.sightings.filter((s) => at >= s.first - 0.01 && at <= s.last + 0.01);
      const frame = {
        id: this.nextFrame++,
        t_s: at,
        truth: [...new Set(inView.map((s) => s.label))],
        targets: inView.map((s) => s.id),
        u1: this.r(),
        u2: this.r(),
        u3: this.r(),
        bytes: Math.round(60000 + this.r() * 50000),
        tile: [Math.floor(this.r() * 8) / 8.57, Math.floor(this.r() * 4) / 4.82, 0.1167, 0.2074],
      };
      for (const s of inView) {
        if (!s.seen) frame.u2 = 0.55 + 0.45 * frame.u2; // a first look is usually a clear one
        s.seen = true;
        s.frames += 1;
        if (s.frame_id === null) s.frame_id = frame.id;
        const along = (at - s.first) / (s.last - s.first + 0.5);
        frame.tile = [
          Math.min(0.883, Math.max(0, s.x - 0.058)),
          Math.min(0.79, Math.max(0, 0.1 + along * 0.8 - 0.1)),
          0.1167,
          0.2074,
        ];
      }
      const boxes = realBoxes[this.mission.video];
      const box = boxes && boxes[frameFile(this.mission, frame.id)];
      if (box && box[2] < 1900) {
        frame.tile = [
          Math.min(0.883, Math.max(0, (box[0] + box[2] / 2) / 1920 - 0.058)),
          Math.min(0.79, Math.max(0, (box[1] + box[3] / 2) / 1080 - 0.104)),
          0.1167,
          0.2074,
        ];
      }
      this.frames.set(frame.id, frame);
      this.score(frame);
      // What the tagging metrics count: the call made on arrival, under the query of the time.
      frame.flagged = frame.detection;
      frame.positive = frame.truth.some((label) => this.classes().includes(label));
      this.bytesAll += frame.bytes;
      this.latest = frame;
      if (frame.detection) this.maliciousTrigger = true;
      if (this.belief.state === "DISCONNECTED") this.intoBank(frame);
      else this.live.push(frame);
    }
  };

  // A frame entering a full bank replaces the lowest priority held only when its own is
  // higher; otherwise it is the one not kept.
  Sim.prototype.intoBank = function (frame) {
    const cap = this.config.bank_cap;
    if (cap && this.bank.length >= cap) {
      let lowest = 0;
      for (let i = 1; i < this.bank.length; i++) {
        if (this.bank[i].priority < this.bank[lowest].priority) lowest = i;
      }
      this.evicted += 1;
      if (this.bank[lowest].priority >= frame.priority) return;
      this.bank.splice(lowest, 1);
    }
    this.bank.push(frame);
  };

  Sim.prototype.migrate = function (t) {
    if (this.belief.state === "DISCONNECTED" && this.live.length && t - this.lastMigrate >= 1) {
      this.intoBank(this.live.shift());
      this.lastMigrate = t;
    }
  };

  Sim.prototype.queryStep = function (t) {
    const pending = this.query.pending;
    if (!pending || t < pending.nextAttempt) return;
    pending.attempts += 1;
    if (!this.link.up) {
      pending.nextAttempt = t + 2; // the cloudlet sends it again until the scout answers
      return;
    }
    this.query.active = pending.phrases.slice();
    this.query.history.push({
      id: pending.id,
      phrases: pending.phrases.slice(),
      requested_s: pending.requested_s,
      delivered_s: t,
      attempts: pending.attempts,
    });
    this.query.pending = null;
    for (const label of this.classes()) this.queried.add(label);
    for (const frame of this.live) this.score(frame);
    for (const frame of this.bank) this.score(frame);
  };

  Sim.prototype.requestQuery = function (phrases) {
    if (this.phase === "ended" || !phrases.length) return false;
    this.query.pending = {
      id: this.nextQueryId++,
      phrases: phrases.slice(),
      requested_s: this.t,
      attempts: 0,
      nextAttempt: this.t + 0.3,
    };
    return true;
  };

  // The bank's send order: detections first, one frame per encounter per pass, the newest
  // encounter first; then everything else by priority.
  function pickBanked(bank, gone) {
    if (!bank.length) return -1;
    let best = 0;
    const byScore = () => {
      for (let i = 1; i < bank.length; i++) {
        const a = bank[i];
        const b = bank[best];
        if (a.priority > b.priority || (a.priority === b.priority && a.t_s < b.t_s)) best = i;
      }
      return best;
    };
    const detections = [];
    bank.forEach((f, i) => f.detection && detections.push({ t: f.t_s, p: f.priority, i }));
    if (!detections.length) return byScore();
    for (const g of gone) if (g.priority >= THRESHOLD) detections.push({ t: g.t_s, i: -1 });
    detections.sort((a, b) => a.t - b.t);
    const encounters = [];
    let last = -Infinity;
    for (const d of detections) {
      if (d.t - last > ENCOUNTER_GAP) encounters.push({ sent: 0, waiting: [] });
      last = d.t;
      const e = encounters[encounters.length - 1];
      if (d.i < 0) e.sent += 1;
      else e.waiting.push(d);
    }
    let chosen = null;
    encounters.forEach((e, n) => {
      if (!e.waiting.length) return;
      if (!chosen || e.sent < chosen.e.sent || (e.sent === chosen.e.sent && n > chosen.n)) {
        chosen = { e, n };
      }
    });
    return chosen.e.waiting.reduce((a, b) => (b.p > a.p ? b : a)).i;
  }

  // A queue's strip: the frames it handed to the link, then those waiting.
  Sim.prototype.head = function (queue, waiting) {
    const sending = this.belief.state !== "DISCONNECTED";
    const picked = this.inflight
      .filter((entry) => entry.from === queue)
      .map((entry) => ({ ...lean(entry.frame), in_flight: true, sending }));
    const rest = waiting.map((frame) => ({ ...lean(frame), in_flight: false, sending: false }));
    return [...picked, ...rest].slice(0, 6);
  };

  Sim.prototype.bankHead = function (count) {
    const bank = this.bank.slice();
    const gone = this.gone.slice();
    const head = [];
    while (head.length < count && bank.length) {
      const i = pickBanked(bank, gone);
      const frame = bank.splice(i, 1)[0];
      gone.push(frame);
      head.push(frame);
    }
    return head;
  };

  // The live queue's send order: detections first, picked one per encounter as the bank
  // picks them, then the rest in capture order.
  Sim.prototype.liveOrder = function (count) {
    const waiting = this.live.filter((f) => f.detection);
    const gone = this.gone.slice();
    const order = [];
    while (waiting.length && order.length < count) {
      const frame = waiting.splice(pickBanked(waiting, gone), 1)[0];
      gone.push(frame);
      order.push(frame);
    }
    for (const frame of this.live) {
      if (order.length >= count) break;
      if (!frame.detection) order.push(frame);
    }
    return order;
  };

  Sim.prototype.takeLive = function () {
    const next = this.liveOrder(1)[0] || null;
    if (next) this.live.splice(this.live.indexOf(next), 1);
    return next;
  };

  Sim.prototype.submit = function (t) {
    const state = this.belief.state;
    if (state !== "CONNECTED" && state !== "REINTEGRATING") return;
    if (this.inflight.length >= this.window) return;
    let frame = null;
    let from = "live";
    if (state === "CONNECTED") {
      frame = this.takeLive();
    } else {
      const liveTurn = this.turn % 3 !== 2;
      this.turn += 1;
      if (this.live.length && (liveTurn || !this.bank.length)) {
        frame = this.takeLive();
      } else if (this.bank.length) {
        const i = pickBanked(this.bank, this.gone);
        frame = this.bank.splice(i, 1)[0];
        from = "bank";
      }
    }
    if (!frame) return;
    this.gone.push(frame);
    this.inflight.push({ frame, from, remaining: frame.bytes, submitted: t });
  };

  Sim.prototype.transmit = function (t, dt) {
    if (!this.link.up) {
      this.outage_s += dt;
      return;
    }
    let budget = this.link.kbps === null ? Infinity : this.link.kbps * 125 * dt;
    let moved = 0;
    for (const entry of this.inflight.slice()) {
      const take = Math.min(entry.remaining, budget);
      entry.remaining -= take;
      budget -= take;
      moved += take;
      if (entry.remaining <= 0 && t - entry.submitted >= 0.2) {
        this.inflight.splice(this.inflight.indexOf(entry), 1);
        const frame = entry.frame;
        this.delays.push(t - entry.submitted);
        const classes = this.queried;
        let target = false;
        for (const s of this.sightings) {
          if (!frame.targets.includes(s.id)) continue;
          if (s.delivered_s === null) {
            s.delivered_s = t;
            s.frame_id = frame.id;
          }
          if (classes.has(s.label)) target = true;
        }
        this.delivered.push({
          id: frame.id,
          t_s: frame.t_s,
          delivered_s: t,
          from: entry.from,
          priority: frame.priority,
          bytes: frame.bytes,
          truth: frame.truth,
          target,
        });
      }
      if (budget <= 0) break;
    }
    this.bytes += moved;
    this.recentBytes.push([t, moved]);
    while (this.recentBytes.length && this.recentBytes[0][0] < t - 3) this.recentBytes.shift();
  };

  Sim.prototype.adapt = function (t) {
    if (!this.config.adaptive_window || t < this.nextAdapt) return;
    this.nextAdapt = t + 10;
    const recent = this.delays.splice(0);
    if (!recent.length) return;
    const mean = recent.reduce((a, b) => a + b, 0) / recent.length;
    if (mean > 1) this.window = Math.max(1, this.window >> 1);
    else if (this.live.length + this.bank.length > 0) this.window = Math.min(8, this.window * 2);
  };

  Sim.prototype.nowKbps = function () {
    while (this.recentBytes.length && this.recentBytes[0][0] < this.t - 3) this.recentBytes.shift();
    const total = this.recentBytes.reduce((a, b) => a + b[1], 0);
    return Math.round((total * 8) / 1000 / 3);
  };

  Sim.prototype.point = function () {
    return {
      t_s: Math.round(this.t),
      bank: this.bank.length,
      live: this.live.length,
      inflight: this.inflight.length,
      window: this.window,
      link_up: this.link.up,
      kbps: this.link.kbps,
      scout: this.belief.state,
      sent_kbps: this.nowKbps(),
    };
  };

  Sim.prototype.step = function (dt) {
    if (this.phase === "ended") return;
    const t = (this.t = +(this.t + dt).toFixed(3));
    this.updateLink(t);
    this.updateBelief(t);
    this.capture(t);
    this.migrate(t);
    this.queryStep(t);
    this.submit(t);
    this.transmit(t, dt);
    this.adapt(t);
    if (t >= this.nextPoint) {
      const point = this.point();
      // A waiting frame keeps its source image, here taken as five times its wire size.
      const waiting = [...this.live, ...this.bank, ...this.inflight.map((entry) => entry.frame)];
      const held = 5 * waiting.reduce((sum, frame) => sum + frame.bytes, 0);
      this.heldPeak = Math.max(this.heldPeak || 0, held);
      this.points.push(point);
      this.outbox.push(point);
      this.nextPoint += 1;
    }
  };

  Sim.prototype.finish = function (how) {
    if (this.phase === "ended") return;
    this.phase = "ended";
    this.ended = how;
    this.points.push(this.point());
  };

  function lean(frame) {
    return {
      id: frame.id,
      t_s: frame.t_s,
      priority: frame.priority,
      detection: frame.detection,
      truth: frame.truth,
    };
  }

  Sim.prototype.relevant = function () {
    return this.sightings.filter((s) => this.queried.has(s.label));
  };

  // A plausible sender status from the simulated link and belief; the real one follows
  // the client's own events.
  Sim.prototype.transmission = function () {
    const status = { attempt: 1, unacknowledged: this.inflight.length, waiting_s: 0, resending: 0, resent: 0 };
    if (this.phase === "ended") return { ...status, status: "idle", unacknowledged: 0 };
    if (this.belief.state === "DISCONNECTED") {
      const attempt = 2 + Math.floor((this.t - this.belief.since_s) / 12);
      return { ...status, status: "retrying", attempt, unacknowledged: 0 };
    }
    if (!this.link.up) {
      return { ...status, status: "waiting", waiting_s: Math.min(10, this.t - this.link.since_s) };
    }
    return { ...status, status: this.inflight.length ? "sending" : "idle" };
  };

  Sim.prototype.state = function () {
    const relevant = this.relevant();
    const pending = this.query.pending;
    return {
      type: "state",
      run_id: this.id,
      phase: this.phase,
      config: {
        mission: this.config.mission,
        profile: this.config.profile,
        seed: this.config.seed,
        adaptive_window: this.config.adaptive_window,
        encoder: this.config.encoder,
        encoder_name: ENCODER_NAMES[this.config.encoder] || null,
        bank_cap: this.config.bank_cap || null,
      },
      elapsed_s: this.t,
      duration_s: this.mission.duration_s,
      threshold: THRESHOLD,
      error: null,
      link: {
        ...this.link,
        manual: this.config.profile === "manual",
        cap_kbps: this.config.profile === "manual" ? this.link.kbps : this.cap || null,
      },
      scout: { ...this.belief },
      query: {
        active: this.query.active,
        classes: this.classes(),
        pending: pending && {
          id: pending.id,
          phrases: pending.phrases,
          requested_s: pending.requested_s,
          attempts: pending.attempts,
        },
        history: this.query.history,
      },
      frame: this.latest && { ...lean(this.latest), tile: this.latest.tile },
      queues: {
        live: this.live.length,
        bank: this.bank.length,
        inflight: this.inflight.length,
        window: this.window,
        bank_cap: this.config.bank_cap || null,
        bank_flagged: this.bank.filter((f) => f.detection).length,
      },
      transmission: this.transmission(),
      live_head: this.head("live", this.liveOrder(6)),
      bank_head: this.head("bank", this.bankHead(6)),
      delivered: this.delivered
        .slice(-8)
        .reverse()
        .map((d) => ({
          id: d.id,
          t_s: d.t_s,
          delivered_s: d.delivered_s,
          priority: d.priority,
          from: d.from,
          truth: d.truth,
        })),
      traffic: {
        bytes: Math.round(this.bytes),
        now_kbps: this.nowKbps(),
        avg_kbps: this.t > 0 ? Math.round((this.bytes * 8) / 1000 / this.t) : 0,
        frames_tagged: this.frames.size,
        frames_delivered: this.delivered.length,
        frames_evicted: this.evicted,
      },
      targets: {
        seen: relevant.filter((s) => s.seen).length,
        found: relevant.filter((s) => s.found_s !== null).length,
        delivered: relevant.filter((s) => s.delivered_s !== null).length,
      },
    };
  };

  Sim.prototype.summary = function () {
    const relevant = this.relevant();
    return {
      id: this.id,
      started_at: this.started_at,
      mission: this.mission.id,
      mission_name: this.mission.name,
      profile: this.config.profile,
      seed: this.config.seed,
      adaptive_window: this.config.adaptive_window,
      encoder: this.config.encoder,
      encoder_name: ENCODER_NAMES[this.config.encoder] || null,
      bank_cap: this.config.bank_cap || null,
      query: this.config.query,
      duration_s: Math.round(this.t),
      ended: this.ended,
      error: null,
      targets_present: relevant.filter((s) => s.seen).length,
      targets_delivered: relevant.filter((s) => s.delivered_s !== null).length,
    };
  };

  Sim.prototype.tagging = function () {
    if (!this.queried.size) return null;
    const real = REAL_TAGGING[this.mission.id];
    const onlyPerson = this.queried.size === 1 && this.queried.has("person");
    if (real && onlyPerson && this.ended === "completed" && this.query.history.length === 1) {
      return taggingFrom(real.frame, real.target);
    }
    const frame = { tp: 0, fp: 0, fn: 0, tn: 0 };
    let encounters = 0;
    let genuine = 0;
    let last = -Infinity;
    let holds = false;
    for (const f of this.frames.values()) {
      if (f.flagged) frame[f.positive ? "tp" : "fp"] += 1;
      else frame[f.positive ? "fn" : "tn"] += 1;
      if (!f.flagged) continue;
      if (f.t_s - last > ENCOUNTER_GAP) {
        if (holds) genuine += 1;
        encounters += 1;
        holds = false;
      }
      holds = holds || f.positive;
      last = f.t_s;
    }
    if (holds) genuine += 1;
    const seen = this.relevant().filter((s) => s.seen);
    return taggingFrom(frame, {
      sightings: seen.length,
      found: seen.filter((s) => s.found_s !== null).length,
      encounters,
      real: genuine,
    });
  };

  // The run replayed first in, first out: each receipt is a slot for the oldest frame held.
  Sim.prototype.captureOrder = function () {
    const frames = [...this.frames.values()].sort((a, b) => a.t_s - b.t_s);
    const slots = this.delivered.map((d) => d.delivered_s).sort((a, b) => a - b);
    const cap = this.config.bank_cap || Infinity;
    const arrivals = new Map();
    const waiting = [];
    let taken = 0;
    for (const slot of slots) {
      while (taken < frames.length && frames[taken].t_s <= slot) {
        if (waiting.length < cap) waiting.push(frames[taken]);
        taken += 1;
      }
      if (waiting.length) arrivals.set(waiting.shift().id, slot);
    }
    return arrivals;
  };

  // Outages as the chart points show them, a second apart.
  Sim.prototype.outageRows = function () {
    const rows = [];
    let open = null;
    let knew = false;
    let before = null;
    for (const point of this.points) {
      if (!point.link_up && !open) {
        open = { start_s: point.t_s, end_s: this.t, noticed_after_s: null, resumed_after_s: null };
        knew = before !== null && before.scout === "DISCONNECTED";
        rows.push(open);
      }
      if (open && !point.link_up && !knew && open.noticed_after_s === null) {
        if (point.scout === "DISCONNECTED") open.noticed_after_s = point.t_s - open.start_s;
      }
      if (open && point.link_up) {
        open.end_s = point.t_s;
        open = null;
      }
      before = point;
    }
    rows.forEach((row, index) => {
      const limit = index + 1 < rows.length ? rows[index + 1].start_s : this.t;
      const next = this.delivered.find((d) => d.delivered_s >= row.end_s);
      if (row.end_s < this.t && next && next.delivered_s <= limit) {
        row.resumed_after_s = next.delivered_s - row.end_s;
      }
    });
    return rows;
  };

  function middle(values) {
    const sorted = values.slice().sort((a, b) => a - b);
    return sorted.length ? sorted[Math.floor((sorted.length - 1) / 2)] : null;
  }

  Sim.prototype.debrief = function () {
    const relevant = this.relevant().filter((s) => s.seen);
    const delays = relevant
      .filter((s) => s.delivered_s !== null)
      .map((s) => s.delivered_s - s.first)
      .sort((a, b) => a - b);
    const arrivals = this.captureOrder();
    const lags = this.outageRows();
    const down = (from, to) =>
      lags.reduce((sum, row) => sum + Math.max(0, Math.min(row.end_s, to) - Math.max(row.start_s, from)), 0);
    const naive = new Map();
    for (const frame of this.frames.values()) {
      if (!arrivals.has(frame.id)) continue;
      for (const id of frame.targets) {
        naive.set(id, Math.min(arrivals.get(frame.id), naive.has(id) ? naive.get(id) : Infinity));
      }
    }
    const upDelays = relevant
      .filter((s) => s.delivered_s !== null)
      .map((s) => s.delivered_s - s.first - down(s.first, s.delivered_s))
      .sort((a, b) => a - b);
    const paired = relevant
      .filter((s) => s.delivered_s !== null)
      .map((s) => (naive.has(s.id) ? naive.get(s.id) - s.first : Infinity))
      .sort((a, b) => a - b);
    const finite = (value) => (value === null || value === Infinity ? null : value);
    const sentIds = new Set(this.delivered.map((d) => d.id));
    const classes = this.mission.classes.map((label) => {
      const mine = this.sightings.filter((s) => s.label === label && s.seen);
      let frames = 0;
      let sent = 0;
      for (const frame of this.frames.values()) {
        if (!frame.truth.includes(label)) continue;
        frames += 1;
        if (sentIds.has(frame.id)) sent += 1;
      }
      return {
        label,
        queried: this.queried.has(label),
        sightings: mine.length,
        sightings_delivered: mine.filter((s) => s.delivered_s !== null).length,
        frames,
        frames_sent: sent,
      };
    });
    return {
      run: this.summary(),
      headline: {
        has_truth: this.queried.size > 0,
        targets_present: relevant.length,
        targets_found: relevant.filter((s) => s.found_s !== null).length,
        targets_delivered: delays.length,
        delay_median_s: delays.length ? delays[Math.floor((delays.length - 1) / 2)] : null,
        delay_worst_s: delays.length ? delays[delays.length - 1] : null,
        delay_up_median_s: middle(upDelays),
        delay_up_worst_s: upDelays.length ? upDelays[upDelays.length - 1] : null,
        frames_captured: this.frames.size,
        frames_tagged: this.frames.size,
        frames_delivered: this.delivered.length,
        frames_stranded: this.live.length + this.bank.length + this.inflight.length,
        frames_stranded_positive: 0,
        frames_evicted: this.evicted,
        frames_evicted_positive: 0,
        targets_evicted: 0,
        targets_evicted_found: 0,
        targets_stranded: relevant.length - delays.length,
        targets_stranded_found: relevant.filter((s) => s.found_s !== null && s.delivered_s === null)
          .length,
        bytes_sent: Math.round(this.bytes),
        bytes_delivered: this.delivered.reduce((sum, d) => sum + d.bytes, 0),
        bank_peak: this.points.reduce((most, point) => Math.max(most, point.bank), 0),
        held_peak_bytes: this.heldPeak,
        tag_ms_median: 366,
        tag_ms_p95: 392,
        avg_kbps: this.t > 0 ? Math.round((this.bytes * 8) / 1000 / this.t) : 0,
        bytes_all_frames: this.bytesAll,
        outages: this.outages,
        outage_s: Math.round(this.outage_s),
        outage_noticed_s: middle(lags.map((row) => row.noticed_after_s).filter((v) => v !== null)),
        outage_resumed_s: middle(lags.map((row) => row.resumed_after_s).filter((v) => v !== null)),
      },
      baseline: {
        order: "capture",
        targets_delivered: relevant.filter((s) => naive.has(s.id)).length,
        targets_missed: paired.filter((delay) => delay === Infinity).length,
        delay_median_s: finite(middle(paired)),
        delay_worst_s: finite(paired.length ? paired[paired.length - 1] : null),
        frames_delivered: arrivals.size,
      },
      outage_rows: lags,
      // The simulator plays a Jetson when the hardware encoder is chosen; these are made up.
      scout:
        this.config.encoder === "hardware"
          ? {
              samples: Math.round(this.t),
              power_w_mean: 14.2,
              power_w_peak: 17.6,
              ram_mb_peak: 5340,
              ram_mb_total: 7620,
              gpu_percent_mean: 61,
            }
          : null,
      points: this.points,
      queries: this.query.history,
      deliveries: this.delivered,
      targets: this.sightings
        .filter((s) => s.seen)
        .map((s) => ({
          id: s.id,
          label: s.label,
          first_s: s.first,
          last_s: s.last,
          frames: s.frames,
          relevant: this.queried.has(s.label),
          found: s.found_s !== null,
          found_s: s.found_s,
          delivered: s.delivered_s !== null,
          evicted: false,
          delivered_s: s.delivered_s,
          delay_s: s.delivered_s === null ? null : s.delivered_s - s.first,
          delay_up_s:
            s.delivered_s === null ? null : s.delivered_s - s.first - down(s.first, s.delivered_s),
          baseline_delivered_s: naive.has(s.id) ? naive.get(s.id) : null,
          baseline_delay_s: naive.has(s.id) ? naive.get(s.id) - s.first : null,
          frame_id: s.frame_id,
        })),
      classes,
      tagging: this.tagging(),
      labels_note: "Ground truth: detector labels (YOLO11x), human-checked.",
      downloads: {
        log: `/api/runs/${this.id}/log.csv`,
        debrief: `/api/runs/${this.id}/debrief`,
      },
    };
  };

  // ---- pictures: a drawn stand-in for the camera --------------------------------------

  const pictures = new Map();
  const blots = {};

  function terrain(mission) {
    if (blots[mission.id]) return blots[mission.id];
    const r = rng(hash(mission.id));
    const list = [];
    for (let i = 0; i < 520; i++) {
      list.push({
        x: r(),
        y: r() * 6,
        w: 0.03 + r() * 0.12,
        h: 0.03 + r() * 0.1,
        kind: r(),
        shade: r(),
      });
    }
    return (blots[mission.id] = list);
  }

  const BODY = ["#c0392b", "#27445f", "#6b7a55"];

  function drawTarget(g, label, x, y, hue) {
    g.save();
    g.translate(x, y);
    if (label === "person") {
      g.rotate(0.5 + hue);
      g.fillStyle = "#1d2733";
      g.fillRect(-20, -5, 22, 10);
      g.fillStyle = BODY[hue % 3];
      g.fillRect(0, -6, 16, 12);
      g.fillStyle = "#e7c9a9";
      g.beginPath();
      g.arc(21, 0, 5, 0, 7);
      g.fill();
    } else if (label === "car") {
      g.rotate(-0.4);
      g.fillStyle = "#11151b";
      g.fillRect(-26, -13, 52, 26);
      g.fillStyle = "#3a4a5c";
      g.fillRect(4, -10, 12, 20);
    } else if (label === "bicycle") {
      g.strokeStyle = "#101010";
      g.lineWidth = 2.5;
      g.beginPath();
      g.arc(-12, 0, 7, 0, 7);
      g.stroke();
      g.beginPath();
      g.arc(12, 0, 7, 0, 7);
      g.stroke();
      g.strokeStyle = "#2f9e63";
      g.beginPath();
      g.moveTo(-12, 0);
      g.lineTo(12, 0);
      g.stroke();
    } else if (label === "bottle") {
      g.rotate(1);
      g.fillStyle = "#e9f1f5";
      g.fillRect(-9, -3, 14, 6);
      g.fillStyle = "#3d8fd6";
      g.fillRect(5, -3, 5, 6);
    } else if (label === "duffel bag") {
      g.rotate(0.6);
      g.fillStyle = "#8fa3b8";
      g.fillRect(-22, -8, 36, 16);
      g.fillStyle = "#27344a";
      g.fillRect(14, -8, 9, 16);
    } else if (label === "concrete barrier") {
      g.rotate(-0.2);
      g.fillStyle = "#d5d6d2";
      g.fillRect(-34, -9, 68, 18);
    } else if (label === "bird") {
      g.strokeStyle = "#15171a";
      g.lineWidth = 3;
      g.beginPath();
      g.moveTo(-9, -4);
      g.lineTo(0, 2);
      g.lineTo(9, -4);
      g.stroke();
    } else {
      g.rotate(0.3);
      g.fillStyle = "#d9dde0";
      g.beginPath();
      g.moveTo(-8, -2);
      g.lineTo(6, -5);
      g.lineTo(9, 3);
      g.lineTo(-5, 4);
      g.fill();
    }
    g.restore();
  }

  function picture(sim, frameId, width) {
    const key = `${sim.id}/${frameId}/${width}`;
    if (pictures.has(key)) return pictures.get(key);
    const frame = sim.frames.get(Number(frameId));
    const canvas = document.createElement("canvas");
    const height = Math.round((width * 9) / 16);
    canvas.width = width;
    canvas.height = height;
    const g = canvas.getContext("2d");
    const t = frame ? frame.t_s : 0;
    const gravel = 0.5 + 0.5 * Math.sin(t / 41 + hash(sim.mission.id));
    g.fillStyle = gravel > 0.78 ? "#9aa19c" : "#557f33";
    g.fillRect(0, 0, width, height);
    const scroll = (t * 0.045) % 6;
    for (const b of terrain(sim.mission)) {
      let y = b.y - scroll;
      if (y < -0.3) y += 6;
      if (y > 1.3) continue;
      const stone = b.kind < (gravel > 0.78 ? 0.75 : 0.12);
      const light = 28 + b.shade * 22;
      g.fillStyle = stone
        ? `hsl(90 4% ${light + 30}%)`
        : `hsl(${92 + b.shade * 26} ${38 + b.shade * 20}% ${light}%)`;
      g.beginPath();
      g.ellipse(b.x * width, y * height, (b.w * width) / 2, (b.h * height) / 2, b.shade * 3, 0, 7);
      g.fill();
    }
    g.fillStyle = "rgba(10,16,10,0.55)"; // the drone's own shadow
    g.fillRect(width * 0.62 - 5, height * 0.6 - 1.5, 10, 3);
    g.fillRect(width * 0.62 - 1.5, height * 0.6 - 5, 3, 10);
    if (frame) {
      const scale = width / 480;
      for (const id of frame.targets) {
        const s = sim.sightings.find((x) => x.id === id);
        const along = (t - s.first) / (s.last - s.first + 0.5);
        g.save();
        g.scale(scale, scale);
        drawTarget(g, s.label, s.x * 480, (0.1 + along * 0.8) * 270, s.hue);
        g.restore();
      }
    }
    const url = canvas.toDataURL("image/jpeg", 0.8);
    pictures.set(key, url);
    if (pictures.size > 900) pictures.delete(pictures.keys().next().value);
    return url;
  }

  // ---- the mock server ----------------------------------------------------------------

  function create(options) {
    const speed = options.speed || 1;
    footage = options.footage || null;
    const loading = [];
    if (footage) {
      for (const id of footage.missions) {
        const boxesLoaded = fetch(`${folder(MISSIONS[id])}boxes.csv`)
          .then((response) => (response.ok ? response.text() : ""))
          .then((text) => {
            const boxes = {};
            for (const line of text.split("\n").slice(1)) {
              const cells = line.split(",");
              if (cells.length >= 7 && !boxes[cells[0]]) boxes[cells[0]] = cells.slice(3, 7).map(Number);
            }
            realBoxes[id] = boxes;
          })
          .catch(() => {});
        loading.push(boxesLoaded);
      }
    }
    const runs = new Map();
    let current = null;
    let listener = null;
    let nextRun = 1;
    let script = []; // test hook: operator actions to play at set times, see app.js

    function runId() {
      return `mock-${String(nextRun++).padStart(3, "0")}`;
    }

    function start(config, silent) {
      const sim = new Sim(config, runId());
      runs.set(sim.id, sim);
      if (!silent) {
        current = sim;
        if (listener) listener({ type: "hello", run_id: sim.id, points: [] });
      }
      return sim;
    }

    function idle() {
      return {
        type: "state",
        run_id: null,
        phase: "idle",
        config: null,
        elapsed_s: 0,
        duration_s: 0,
        threshold: THRESHOLD,
        error: null,
        link: { up: true, kbps: null, since_s: 0, manual: false },
        scout: { state: "STARTING", since_s: 0 },
        query: { active: [], classes: [], pending: null, history: [] },
        frame: null,
        queues: { live: 0, bank: 0, inflight: 0, window: 0 },
        transmission: {
          status: "idle",
          attempt: 0,
          unacknowledged: 0,
          waiting_s: 0,
          resending: 0,
          resent: 0,
        },
        live_head: [],
        bank_head: [],
        delivered: [],
        traffic: {
          bytes: 0,
          now_kbps: 0,
          avg_kbps: 0,
          frames_tagged: 0,
          frames_delivered: 0,
          frames_evicted: 0,
        },
        targets: { seen: 0, found: 0, delivered: 0 },
      };
    }

    if (options.nohardware) {
      OPTIONS.encoders[0].available = false; // test hook: a machine without the Jetson encoder
      OPTIONS.defaults.encoder = "software";
    }

    // An earlier run to compare against: the same mission and seed, with the other flow control.
    const earlier = start(
      { ...OPTIONS.defaults, adaptive_window: !OPTIONS.defaults.adaptive_window },
      true
    );
    while (earlier.phase !== "ended") earlier.step(0.1);

    function advance(seconds) {
      if (!current) return;
      for (let done = 0; done < seconds - 1e-9 && current.phase !== "ended"; done += 0.1) {
        while (script.length && current.t >= script[0].at) {
          const action = script.shift();
          if (action.kind === "down" || action.kind === "up") current.setLink(action.kind);
          else if (action.kind === "rate") current.setLink("rate", Number(action.value) || null);
          else if (action.kind === "query") current.requestQuery([action.value]);
          else if (action.kind === "stop") current.finish("stopped");
        }
        current.step(0.1);
      }
    }

    function emit() {
      if (!listener) return;
      if (current) {
        for (const point of current.outbox.splice(0)) listener({ type: "point", ...point });
        listener(current.state());
      } else {
        listener(idle());
      }
    }

    let ticks = 0;
    setInterval(() => {
      advance(0.1 * speed);
      if (++ticks % 3 === 0) emit();
    }, 100);

    function api(method, path, body) {
      const ok = (value) => Promise.resolve(value);
      if (path === "/api/options") return ok(OPTIONS);
      if (path === "/api/mission/start") {
        if (!MISSIONS[body.mission]) return ok({ ok: false, error: "unknown mission" });
        const encoder = OPTIONS.encoders.find((e) => e.id === body.encoder);
        if (!encoder || !encoder.available) return ok({ ok: false, error: "encoder unavailable" });
        if (current && current.phase !== "ended") current.finish("stopped");
        const sim = start({ ...body, query: body.query.slice() }, false);
        script = (options.script || []).slice();
        if (options.at) {
          advance(options.at);
          sim.outbox.length = 0;
          if (listener) listener({ type: "hello", run_id: sim.id, points: sim.points.slice() });
        }
        return ok({ ok: true, run_id: sim.id });
      }
      if (path === "/api/mission/stop") {
        if (current) current.finish("stopped");
        return ok({ ok: true });
      }
      if (path === "/api/mission/reset") {
        if (current && current.phase !== "ended") current.finish("stopped");
        current = null;
        return ok({ ok: true });
      }
      if (path === "/api/query") {
        return ok({ ok: !!current && current.requestQuery(body.phrases) });
      }
      if (path === "/api/link") {
        return ok({ ok: !!current && current.setLink(body.mode, body.kbps) });
      }
      if (path === "/api/debrief") {
        return current && current.phase === "ended"
          ? ok(current.debrief())
          : Promise.reject(new Error("no finished run"));
      }
      if (path === "/api/runs") {
        return ok(
          [...runs.values()]
            .filter((s) => s.phase === "ended")
            .map((s) => s.summary())
            .reverse()
        );
      }
      const match = path.match(/^\/api\/runs\/([^/]+)\/debrief$/);
      if (match && runs.has(match[1])) return ok(runs.get(match[1]).debrief());
      return Promise.reject(new Error(`mock has no ${method} ${path}`));
    }

    function image(run, frameId, width) {
      const sim = runs.get(run);
      if (!sim) return "";
      if (hasFootage(sim.mission)) return folder(sim.mission) + frameFile(sim.mission, frameId);
      return picture(sim, frameId, width);
    }

    return {
      mock: true,
      ready: Promise.all(loading),
      get: (path) => api("GET", path),
      post: (path, body) => api("POST", path, body || {}),
      connect(handler) {
        listener = handler;
        handler({
          type: "hello",
          run_id: current && current.id,
          points: current ? current.points.slice() : [],
        });
        emit();
      },
      frameUrl: (run, id) => image(run, id, 960),
      thumbUrl: (run, id) => image(run, id, 320),
      logUrl: () => "#",
    };
  }

  window.TaguritMock = { create };
})();
