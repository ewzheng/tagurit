/*
 * tagurit mission control: the page. It keeps no mission logic of its own: everything shown
 * comes from the server's state snapshots, chart points and debriefs, as mock.js describes.
 */
(function () {
  "use strict";

  const { timeline, clock, rate } = window.TaguritCharts;
  const $ = (id) => document.getElementById(id);
  const params = new URLSearchParams(location.search);

  let T = null; // transport: get, post, connect, frameUrl, thumbUrl
  let options = null;
  let state = null;
  let points = [];
  let setup = null; // what the setup screen has selected
  let debrief = null; // the debrief on screen
  let compare = null; // a second debrief laid over it
  let opened = null; // run id of an earlier run the user reopened
  let loadingDebrief = null;
  let sheetShown = 0;
  // The cloudlet's newest frame of each kind. The state lists only the last few arrivals,
  // so the last live or banked one is remembered after it has scrolled out of that list.
  let cloudLast = { run: null, live: null, bank: null };

  // A script error must be seen on the day, not found in a console nobody has open.
  window.addEventListener("error", (event) => toast(`Page error: ${event.message}`));
  window.addEventListener("unhandledrejection", (event) => toast(`Page error: ${event.reason}`));

  // ---- transport ----------------------------------------------------------------------

  function realTransport() {
    const json = (response) => {
      if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
      return response.json();
    };
    return {
      mock: false,
      get: (path) => fetch(path).then(json),
      post: (path, body) =>
        fetch(path, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body || {}),
        }).then(json),
      connect(handler) {
        const open = () => {
          const scheme = location.protocol === "https:" ? "wss" : "ws";
          const socket = new WebSocket(`${scheme}://${location.host}/ws`);
          socket.onmessage = (event) => handler(JSON.parse(event.data));
          socket.onopen = () => toast(null);
          socket.onclose = () => {
            toast("connection lost, retrying");
            setTimeout(open, 1500);
          };
        };
        open();
      },
      frameUrl: (run, id) => `/api/frame/${run}/${id}.jpg`,
      thumbUrl: (run, id) => `/api/thumb/${run}/${id}.jpg`,
    };
  }

  function reachable(url) {
    return new Promise((resolve) => {
      const image = new Image();
      const timer = setTimeout(() => resolve(false), 2500);
      image.onload = () => {
        clearTimeout(timer);
        resolve(true);
      };
      image.onerror = () => {
        clearTimeout(timer);
        resolve(false);
      };
      image.src = url;
    });
  }

  async function mockTransport() {
    $("mock-badge").hidden = false;
    // Test hooks, mock only: ?speed=4 runs time faster, ?at=95 starts 95 s into the mission,
    // ?script=down@30,up@70,rate:1500@80,query:a car@40 plays operator actions at those times.
    const script = (params.get("script") || "")
      .split(",")
      .filter(Boolean)
      .map((item) => {
        const [what, at] = item.split("@");
        const [kind, value] = what.split(":");
        return { at: Number(at), kind, value };
      })
      .sort((a, b) => a.at - b.at);
    // Served from the repository root, the mock shows the real mission frames.
    const root = new URL("../../../../", location.href).href;
    const first = { intermittent1: "frame_000540.jpg", search_trial_924: "frame_000000.jpg" };
    const found = new Set();
    if (!params.has("drawn")) {
      await Promise.all(
        Object.keys(first).map(async (id) => {
          if (await reachable(`${root}data/missions/${id}/${first[id]}`)) found.add(id);
        })
      );
    }
    const mock = window.TaguritMock.create({
      speed: Number(params.get("speed")) || 1,
      at: Number(params.get("at")) || 0,
      script,
      footage: found.size ? { root, missions: found } : null,
      nohardware: params.has("nohardware"), // shows the hardware encoder as unavailable
    });
    await mock.ready;
    return mock;
  }

  async function chooseTransport() {
    if (params.has("mock")) return mockTransport();
    // A server that is slow to answer is still the server: only one that is not there at all
    // (the page opened from a plain file server) falls back to the simulator.
    for (;;) {
      const control = new AbortController();
      const timer = setTimeout(() => control.abort(), 3000);
      try {
        const response = await fetch("/api/options", { signal: control.signal });
        if (!response.ok) throw new Error("no server");
        await response.json();
        return realTransport();
      } catch (error) {
        if (error.name !== "AbortError") return mockTransport();
      } finally {
        clearTimeout(timer);
      }
    }
  }

  // ---- small helpers --------------------------------------------------------------------

  function text(element, value) {
    const string = String(value);
    if (element.textContent !== string) element.textContent = string;
  }

  function bytes(count) {
    if (count >= 1e9) return `${(count / 1e9).toFixed(2)} GB`;
    if (count >= 1e6) return `${(count / 1e6).toFixed(1)} MB`;
    return `${Math.round(count / 1e3)} kB`;
  }

  function speed(kbps) {
    return kbps >= 1000 ? `${(kbps / 1000).toFixed(1)} Mbps` : `${Math.round(kbps)} kbps`;
  }

  function toast(message) {
    const box = $("toast");
    box.hidden = !message;
    if (message) box.textContent = message;
  }

  function fail(error) {
    toast(String(error.message || error));
    setTimeout(() => toast(null), 4000);
  }

  function post(path, body) {
    return T.post(path, body)
      .then((answer) => {
        if (answer && answer.ok === false) throw new Error(answer.error || `${path} was refused`);
        return answer;
      })
      .catch(fail);
  }

  function phrases(input) {
    return input.value
      .split(",")
      .map((p) => p.trim())
      .filter(Boolean);
  }

  function element(tag, className, content) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (content !== undefined) node.textContent = content;
    return node;
  }

  function name(list, id) {
    const found = (list || []).find((item) => item.id === id);
    return found ? found.name : id;
  }

  // ---- setup -----------------------------------------------------------------------------

  function choices(container, items, selected, onPick, describe) {
    container.textContent = "";
    for (const item of items) {
      const button = element("button", "choice");
      button.type = "button";
      button.setAttribute("aria-pressed", String(item.id === selected));
      button.append(element("b", null, item.name));
      const words = describe(item);
      if (words) button.append(element("span", null, words));
      button.disabled = item.available === false;
      button.onclick = () => onPick(item.id);
      container.append(button);
    }
  }

  function describeRun(run) {
    return (
      `${name(options.profiles, run.profile)} link, seed ${run.seed} · ` +
      `${run.adaptive_window ? "adaptive tokens" : "fixed window"}` +
      (run.bank_cap ? ` · bank cap ${run.bank_cap}` : "") +
      (run.encoder ? ` · ${encoderWords(run)}` : "")
    );
  }

  // An earlier run, named by what sets it apart from the run it is compared with.
  // The encoder as the client reported it, or failing that the one asked for.
  function encoderWords(run) {
    if (run.encoder_name) return run.encoder_name;
    // A run saved before the encoder was recorded names none.
    return run.encoder ? `${String(name(options.encoders, run.encoder)).toLowerCase()} encoder` : "";
  }

  function differs(other, base) {
    const parts = [];
    if (other.profile !== base.profile) parts.push(`${name(options.profiles, other.profile)} link`);
    if (other.adaptive_window !== base.adaptive_window) {
      parts.push(other.adaptive_window ? "adaptive tokens" : "fixed window");
    }
    if ((other.bank_cap || null) !== (base.bank_cap || null)) {
      parts.push(other.bank_cap ? `bank cap ${other.bank_cap}` : "no bank cap");
    }
    if (other.encoder !== base.encoder && encoderWords(other)) parts.push(encoderWords(other));
    if (other.query.join() !== base.query.join()) parts.push(`"${other.query.join(", ")}"`);
    return `${parts.join(", ") || "same settings"} (${other.id})`;
  }

  // The start and end a preview address limits playback to (#t=start,end), or null.
  function previewSpan(url) {
    const fragment = /#t=([\d.]+),([\d.]+)/.exec(url || "");
    return fragment ? [Number(fragment[1]), Number(fragment[2])] : null;
  }

  function renderPreview() {
    const mission = options.missions.find((m) => m.id === setup.mission);
    const video = $("preview-video");
    const poster = $("preview-poster");
    if (video.dataset.mission !== mission.id) {
      video.dataset.mission = mission.id;
      video.pause();
      video.hidden = !mission.preview_url;
      poster.hidden = !!mission.preview_url || !mission.poster_url;
      if (mission.preview_url) {
        // Loaded afresh each time: two clips of one video differ only in the fragment,
        // which a player applies when it loads.
        video.poster = mission.poster_url || "";
        video.src = mission.preview_url;
        video.load();
        // Hold the player to the clip even where the fragment is not honoured. The
        // fragment is in the preview file's own time, which need not be the video's.
        const clip = previewSpan(mission.preview_url);
        video.onloadedmetadata = () => {
          if (clip && video.currentTime < clip[0]) video.currentTime = clip[0];
        };
        video.ontimeupdate = () => {
          if (clip && video.currentTime >= clip[1]) {
            video.pause();
            video.currentTime = clip[0];
          }
        };
      } else {
        video.removeAttribute("src");
        if (mission.poster_url) poster.src = mission.poster_url;
        else poster.removeAttribute("src");
      }
    }
    text($("preview-name"), mission.name);
    const facts = $("preview-facts");
    facts.textContent = "";
    const fact = (term, value, words) => {
      const pair = element("div");
      pair.append(element("dt", null, term), element("dd", words ? "words" : null, value));
      facts.append(pair);
    };
    fact("length", clock(mission.duration_s));
    fact("frames", String(mission.frames));
    fact("sightings", String(mission.targets));
    fact("classes", mission.classes.join(", "), true);
  }

  function renderSetup() {
    const list = $("pick-mission");
    list.textContent = "";
    let group = null;
    for (const mission of options.missions) {
      if (mission.group !== group) {
        group = mission.group;
        list.append(element("div", "group", group));
      }
      const button = element("button", mission.clip ? null : "full");
      button.type = "button";
      button.setAttribute("aria-pressed", String(mission.id === setup.mission));
      const length = clock(mission.duration_s);
      button.append(
        element("b", null, mission.clip ? mission.name : "full flight"),
        element(
          "span",
          null,
          mission.clip
            ? `${clock(mission.clip.start_s)}–${clock(mission.clip.end_s)} · ${length}`
            : length
        )
      );
      button.onclick = () => {
        setup.mission = mission.id;
        renderSetup();
      };
      list.append(button);
    }
    renderPreview();
    choices(
      $("pick-profile"),
      options.profiles,
      setup.profile,
      (id) => {
        setup.profile = id;
        renderSetup();
      },
      (p) => p.description
    );
    choices(
      $("pick-window"),
      [
        { id: "fixed", name: "Fixed window", description: "" },
        {
          id: "adaptive",
          name: "Adaptive tokens",
          description: "",
        },
      ],
      setup.adaptive_window ? "adaptive" : "fixed",
      (id) => {
        setup.adaptive_window = id === "adaptive";
        renderSetup();
      },
      (w) => w.description
    );
    choices(
      $("pick-encoder"),
      options.encoders || [],
      setup.encoder,
      (id) => {
        setup.encoder = id;
        renderSetup();
      },
      (e) => (e.available === false ? "unavailable" : "")
    );
    choices(
      $("pick-cap"),
      (options.bank_caps || [null]).map((cap) => ({
        id: cap,
        name: cap === null ? "No cap" : String(cap),
      })),
      setup.bank_cap === undefined ? null : setup.bank_cap,
      (cap) => {
        setup.bank_cap = cap;
        renderSetup();
      },
      () => ""
    );
    const profile = options.profiles.find((p) => p.id === setup.profile);
    $("in-seed").disabled = ["steady", "low", "manual"].includes(profile.id);
  }

  function presets(container, input, onPick) {
    container.textContent = "";
    for (const phrase of options.presets) {
      const button = element("button", null, phrase);
      button.type = "button";
      // A preset joins the query or leaves it, so several can be asked for at once.
      button.onclick = () => {
        const asked = phrases(input);
        const at = asked.indexOf(phrase);
        if (at >= 0) asked.splice(at, 1);
        else asked.push(phrase);
        input.value = asked.join(", ");
        mark();
        if (onPick) onPick();
      };
      container.append(button);
    }
    const mark = () => {
      const asked = phrases(input);
      for (const button of container.children) {
        button.setAttribute("aria-pressed", String(asked.includes(button.textContent)));
      }
    };
    input.addEventListener("input", mark);
    mark();
  }

  function runRows(container, runs, emptyText) {
    container.textContent = "";
    if (!runs.length) {
      container.append(element("div", "empty", emptyText));
      return;
    }
    for (const run of runs) {
      const row = element("button", "runrow");
      row.type = "button";
      row.append(
        element("b", null, run.mission_name),
        element("em", null, `${run.targets_delivered}/${run.targets_present}`),
        element(
          "span",
          null,
          `${describeRun(run)} · ${run.query.join(", ")} · ${clock(run.duration_s)} · ${run.id}`
        )
      );
      row.onclick = () => openRun(run.id);
      container.append(row);
    }
  }

  function loadRuns() {
    return T.get("/api/runs")
      .then((runs) => {
        runRows($("runs-list"), runs, "none");
        return runs;
      })
      .catch(() => []);
  }

  function startMission(config) {
    opened = null;
    debrief = null;
    compare = null;
    points = [];
    return post("/api/mission/start", config);
  }

  // ---- live ------------------------------------------------------------------------------

  /*
   * A strip keeps its six slots and changes them in place, so a thumbnail that is still
   * loading never blanks the row.
   */
  // A frame on its way over the link. The tag goes when its connection is lost.
  const sendingTag = (frame) => (frame.sending ? "sending" : "");

  function strip(container, run, frames, marked, caption, tag) {
    if (container.children.length !== 6) {
      container.textContent = "";
      for (let i = 0; i < 6; i++) {
        const figure = element("figure", "thumb empty");
        const image = element("img");
        image.alt = "";
        const text = element("figcaption");
        text.append(element("span"), element("span"));
        figure.append(image, text);
        container.append(figure);
      }
    }
    for (let i = 0; i < 6; i++) {
      const figure = container.children[i];
      const frame = frames[i];
      const [image, text] = figure.children;
      figure.classList.toggle("empty", !frame);
      figure.classList.toggle("det", !!frame && marked(frame));
      figure.dataset.tag = (frame && tag && tag(frame)) || "";
      const id = frame ? `${run}/${frame.id}` : "";
      if (figure.dataset.id !== id) {
        figure.dataset.id = id;
        if (frame) image.src = T.thumbUrl(run, frame.id);
        else image.removeAttribute("src");
      }
      const [first, second, late] = frame ? caption(frame) : ["", "", false];
      if (text.children[0].textContent !== first) text.children[0].textContent = first;
      if (text.children[1].textContent !== second) text.children[1].textContent = second;
      text.children[1].className = late ? "late" : "";
    }
  }

  /*
   * The scout's screen plays the mission's footage on the mission clock, as the camera
   * sees it, whether or not the tagger keeps up. A mission without footage shows the
   * frame tagged last instead. Returns whether the video is in use.
   */
  function scoutFeed(s, mission) {
    const video = $("scout-video");
    const image = $("scout-img");
    const url = mission && mission.preview_url;
    video.hidden = !url;
    image.hidden = !!url;
    if (!url) {
      if (video.dataset.key) {
        video.dataset.key = "";
        video.removeAttribute("src");
        video.load();
      }
      return false;
    }
    const key = `${s.run_id}|${url}`;
    if (video.dataset.key !== key) {
      video.dataset.key = key;
      video.poster = mission.poster_url || "";
      video.src = url;
      video.load();
    }
    // The clip's place in the preview file is the start of its media fragment.
    const span = previewSpan(url);
    const target = (span ? span[0] : 0) + Math.min(s.elapsed_s, s.duration_s);
    if (video.readyState >= 1 && Math.abs(video.currentTime - target) > 0.75) {
      video.currentTime = target;
    }
    const flying = s.phase === "running" && s.elapsed_s < s.duration_s;
    if (flying && video.paused) video.play().catch(() => {});
    if (!flying && !video.paused) video.pause();
    return true;
  }

  function renderLive() {
    const s = state;
    const run = s.run_id;
    const mission = options.missions.find((m) => m.id === s.config.mission);

    // header: the mission, the clock, and the one number the demo is about
    $("top-run").innerHTML = "";
    $("top-run").append(
      element(
        "b",
        null,
        !mission ? s.config.mission : mission.clip ? `${mission.group} · ${mission.name}` : mission.name
      ),
      ` · ${describeRun(s.config)}`
    );
    text($("top-elapsed"), clock(s.elapsed_s));
    text($("top-duration"), `/ ${clock(s.duration_s)}`);
    $("top-progress").style.width = `${Math.min(100, (100 * s.elapsed_s) / s.duration_s)}%`;
    const targets = $("top-targets");
    const readout = s.query.classes.length
      ? `targets delivered <b>${s.targets.delivered}</b> of <b>${s.targets.seen}</b>` +
        `<small>found <b>${s.targets.found}</b></small>`
      : "no ground truth";
    if (targets.innerHTML !== readout) targets.innerHTML = readout;

    // ---- scout: what is on the drone
    const frame = s.frame;
    const scoutImage = $("scout-img");
    const tile = $("scout-tile");
    const filmed = scoutFeed(s, mission);
    if (frame) {
      if (scoutImage.dataset.id !== `${run}/${frame.id}`) {
        scoutImage.dataset.id = `${run}/${frame.id}`;
        if (filmed) scoutImage.removeAttribute("src");
        else scoutImage.src = T.frameUrl(run, frame.id);
        // Restart the square's entrance for each newly tagged frame.
        tile.classList.remove("fresh");
        void tile.offsetWidth;
        tile.classList.add("fresh");
      }
      tile.style.display = "block";
      tile.style.left = `${frame.tile[0] * 100}%`;
      tile.style.top = `${frame.tile[1] * 100}%`;
      tile.style.width = `${frame.tile[2] * 100}%`;
      tile.style.height = `${frame.tile[3] * 100}%`;
      tile.classList.toggle("det", frame.detection);
      $("scout-priority").innerHTML = `<small>priority</small>${frame.priority.toFixed(3)}`;
      $("scout-det").classList.toggle("on", frame.detection);
      text($("scout-clock"), clock(frame.t_s));
    } else {
      scoutImage.removeAttribute("src");
      scoutImage.dataset.id = "";
      tile.style.display = "none";
      $("scout-priority").textContent = "";
      $("scout-det").classList.remove("on");
      text($("scout-clock"), "");
    }
    text($("scout-query"), s.query.active.join(", ") || "nothing");
    $("scout-believes").dataset.state = s.scout.state;
    text($("scout-state"), s.scout.state);
    text($("scout-state-for"), `for ${clock(s.elapsed_s - s.scout.since_s)}`);
    const liveHead = s.live_head || [];
    // Outlined by the priority a frame has now, which is what the queues order by: after a
    // query change that differs from whether it was flagged when it was tagged.
    const flaggedNow = (f) => f.priority >= s.threshold;
    text($("q-live"), s.queues.live);
    // What each queue is for, since the bank holds every frame and not only flagged ones.
    text(
      $("q-live-hint"),
      s.scout.state !== "DISCONNECTED"
        ? "next to send · flagged first"
        : s.queues.live
          ? "tagged before the outage was noticed · moving to the bank"
          : liveHead.some((f) => f.in_flight)
            ? "on their way when the link dropped · sent again first"
            : "during an outage new frames go straight to the bank"
    );
    const flagged = s.queues.bank_flagged || 0;
    const keeps = s.queues.bank_cap ? `keeps the best ${s.queues.bank_cap}` : "keeps every frame";
    text(
      $("q-bank-hint"),
      !s.queues.bank
        ? `${keeps} during an outage`
        : flagged
          ? `${keeps} · ${flagged} flagged ${flagged === 1 ? "goes" : "go"} first`
          : `${keeps} · none flagged yet`
    );
    strip(
      $("live-strip"),
      run,
      liveHead,
      flaggedNow,
      (f) => [clock(f.t_s), f.priority.toFixed(2), false],
      sendingTag
    );
    // The counts are of frames waiting; a frame handed to the link heads its strip besides.
    const waitingShown = (head) => head.filter((f) => !f.in_flight).length;
    $("live-more").classList.toggle("on", s.queues.live > waitingShown(liveHead));
    $("bank-more").classList.toggle("on", s.queues.bank > waitingShown(s.bank_head));
    text($("q-bank"), s.queues.bank);
    text($("q-bank-label"), s.queues.bank_cap ? `bank of ${s.queues.bank_cap}` : "bank");
    const evicted = s.traffic.frames_evicted || 0;
    text($("q-evicted"), evicted ? `${evicted} evicted` : "");
    strip(
      $("bank-strip"),
      run,
      s.bank_head,
      flaggedNow,
      (f) => [clock(f.t_s), f.priority.toFixed(2), false],
      sendingTag
    );

    // ---- link: the radio, as it really is
    const column = $("link-col");
    column.dataset.state = !s.link.up ? "down" : s.link.kbps === null ? "up" : "capped";
    text($("link-word"), s.link.up ? "UP" : "DOWN");
    const since = `for ${clock(s.elapsed_s - s.link.since_s)}`;
    text($("link-cap"), s.link.up && s.link.kbps !== null ? `capped at ${rate(s.link.kbps)}` : "");
    text($("link-sub"), since);
    text($("link-rate"), speed(s.traffic.now_kbps));
    // the sender: whether frames are going out, a receipt is overdue, or it is trying again
    const tx = s.transmission;
    $("tx").hidden = !tx;
    if (tx) {
      const frames = (count) => `${count} ${count === 1 ? "frame" : "frames"}`;
      const [word, detail] = {
        idle: ["idle", ""],
        connecting: ["connecting", ""],
        sending: ["sending", `${tx.unacknowledged} in flight`],
        waiting: ["awaiting receipt", `${Math.round(tx.waiting_s)} s`],
        lost: ["connection lost", ""],
        retrying: ["reconnecting", `attempt ${tx.attempt}`],
        resending: ["resending", frames(tx.resending)],
      }[tx.status] || [tx.status, ""];
      $("tx").dataset.status = tx.status;
      text($("tx-word"), word);
      text($("tx-detail"), detail);
      const retries = Math.max(0, tx.attempt - 1);
      text(
        $("tx-count"),
        retries || tx.resent
          ? `${retries} ${retries === 1 ? "reconnect" : "reconnects"} · ${tx.resent} resent`
          : ""
      );
    }
    const believesUp = s.scout.state === "CONNECTED" || s.scout.state === "REINTEGRATING";
    let note = "";
    if (!s.link.up && believesUp) note = "scout has not noticed";
    text($("link-note"), note);
    const pending = s.query.pending;
    $("link-transit").classList.toggle("on", !!pending);
    if (pending) {
      text($("transit-phrases"), pending.phrases.join(", "));
      text($("transit-attempt"), `attempt ${Math.max(1, pending.attempts)}`);
    }
    $("link-window").classList.toggle("on", !!s.config.adaptive_window);
    text($("q-window"), s.queues.window);
    // Every profile can be capped by hand; only the manual one is cut and restored by hand.
    $("manual").classList.toggle("on", s.phase === "running");
    $("manual").classList.toggle("auto", !s.link.manual);
    $("btn-cut").disabled = !s.link.up;
    $("btn-restore").disabled = s.link.up;
    for (const button of $("rates").children) {
      const value = button.dataset.kbps === "" ? null : Number(button.dataset.kbps);
      const chosen = "cap_kbps" in s.link ? s.link.cap_kbps : s.link.kbps;
      button.setAttribute("aria-pressed", String(value === (chosen ?? null)));
    }

    // ---- cloudlet: what the operator has
    // The main screen follows the live stream. Frames sent from the bank arrive out of
    // capture order, so they play in the corner instead of cutting into it.
    const newest = s.delivered[0];
    if (cloudLast.run !== run) cloudLast = { run, live: null, bank: null };
    cloudLast.live = s.delivered.find((d) => d.from !== "bank") || cloudLast.live;
    cloudLast.bank = s.delivered.find((d) => d.from === "bank") || cloudLast.bank;
    const live = cloudLast.live;
    const banked = cloudLast.bank;
    const cloudImage = $("cloud-img");
    const show = (image, frame) => {
      const id = frame ? `${run}/${frame.id}` : "";
      if (image.dataset.id === id) return;
      image.dataset.id = id;
      if (frame) image.src = T.frameUrl(run, frame.id);
      else image.removeAttribute("src");
    };
    $("cloud-waiting").style.display = newest ? "none" : "flex";
    $("cloud-screen").classList.toggle("det", !!live && live.priority >= s.threshold);
    show(cloudImage, live);
    $("cloud-stamp").hidden = !live;
    if (live) text($("cloud-stamp"), `live · captured ${clock(live.t_s)}`);
    const inset = $("cloud-inset");
    const fresh = !!banked && (s.scout.state === "REINTEGRATING" || s.elapsed_s - banked.delivered_s < 10);
    inset.classList.toggle("on", fresh && s.phase !== "ended");
    inset.classList.toggle("det", !!banked && banked.priority >= s.threshold);
    show($("cloud-inset-img"), banked);
    if (banked) text($("cloud-inset-stamp"), `captured ${clock(banked.t_s)}`);
    if (newest) {
      const silence = s.elapsed_s - newest.delivered_s;
      $("cloud-stale").style.display = silence >= 4 && s.phase !== "ended" ? "flex" : "none";
      text($("cloud-stale-time"), clock(silence));
      $("cloud-arrived").innerHTML = "";
      $("cloud-arrived").append(
        newest.from === "bank" ? "from bank · captured " : "captured ",
        element("b", null, clock(newest.t_s)),
        " · ",
        element("b", null, `+${clock(newest.delivered_s - newest.t_s)}`)
      );
      const behind = frame ? Math.max(0, frame.t_s - Math.max(...s.delivered.map((d) => d.t_s))) : 0;
      text($("cloud-clock"), behind >= 2 ? `${clock(behind)} behind` : "");
    } else {
      $("cloud-stale").style.display = "none";
      $("cloud-arrived").textContent = "";
      text($("cloud-clock"), "");
    }
    strip(
      $("cloud-strip"),
      run,
      s.delivered.slice(0, 6),
      (d) => d.priority >= s.threshold,
      (d) => [clock(d.t_s), `+${clock(d.delivered_s - d.t_s)}`, d.delivered_s - d.t_s >= 5],
      (d) => (d.from === "bank" ? "bank" : "")
    );
    const status = $("query-status");
    const last = s.query.history[s.query.history.length - 1];
    status.classList.toggle("waiting-for", !!pending);
    if (pending) {
      text(status, `${pending.phrases.join(", ")} · asked ${clock(pending.requested_s)} · pending`);
    } else if (last && last.id !== 0) {
      text(
        status,
        `${last.phrases.join(", ")} · asked ${clock(last.requested_s)} · delivered ${clock(last.delivered_s)}`
      );
    } else {
      text(status, "");
    }

    timeline($("live-chart"), {
      points,
      tMax: Math.max(s.duration_s, s.elapsed_s),
      queries: s.query.history.concat(
        pending ? [{ id: pending.id, phrases: pending.phrases, requested_s: pending.requested_s }] : []
      ),
      now: s.elapsed_s,
      slim: true,
    });
  }

  // ---- debrief ---------------------------------------------------------------------------

  const FIFO_WORDS = "the same link, with frames sent in capture order";

  function tileBox(title, big, lines, hero) {
    const box = element("div", `tilebox${hero ? " hero" : ""}`);
    box.append(element("h4", null, title));
    const number = element("b");
    number.innerHTML = big;
    box.append(number);
    for (const line of lines) {
      const paragraph = element("p", line.versus ? "versus" : null);
      paragraph.innerHTML = line.html || line;
      box.append(paragraph);
    }
    return box;
  }

  function percent(part, whole) {
    return whole ? `${Math.round((100 * part) / whole)}%` : "–";
  }

  function renderDebrief() {
    const d = debrief;
    const h = d.headline;
    const run = d.run;
    const other = compare && compare.headline;
    const otherName = compare ? differs(compare.run, run) : "";

    $("top-run").innerHTML = "";
    $("top-run").append(element("b", null, run.mission_name), ` · run ${run.id}`);
    text($("db-title"), `Debrief · ${run.mission_name}`);
    text(
      $("db-sub"),
      `${describeRun(run)} · "${run.query.join(", ")}" · ${clock(run.duration_s)}` +
        (run.ended === "stopped" ? " · stopped" : "") +
        (run.ended === "failed" ? ` · failed: ${run.error || "unknown error"}` : "")
    );
    $("db-log").href = T.mock ? "#" : d.downloads.log;
    $("db-json").href = T.mock
      ? URL.createObjectURL(new Blob([JSON.stringify(d, null, 1)], { type: "application/json" }))
      : d.downloads.debrief;
    $("db-json").download = `${run.id}-debrief.json`;
    $("db-log").download = `${run.id}-log.csv`;

    const versus = (html) => (other ? [{ versus: true, html }] : []);
    const missing = (value) => value === null || value === undefined;
    const known = (value) => (missing(value) ? "–" : value); // runs saved before a field existed
    const time = (seconds) => (missing(seconds) ? "–" : clock(seconds));
    // The same run replayed in capture order. Debriefs saved before it was computed lack it.
    const base = d.baseline || null;
    const fifo = (html) => (base ? [`<abbr title="${FIFO_WORDS}">FIFO</abbr>: <b>${html}</b>`] : []);
    const fifoDelay = (seconds) =>
      fifo(missing(seconds) ? (base && base.targets_missed ? "never" : "–") : clock(seconds));
    // Shown only where the link's downtime changed the number.
    const linkUp = (seconds, whole) =>
      !missing(seconds) && clock(seconds) !== clock(whole)
        ? [`<b>${clock(seconds)}</b> with the link up`]
        : [];
    const overview = $("db-tiles-overview");
    overview.textContent = "";
    if (h.has_truth) {
      overview.append(
        tileBox(
          "Targets delivered",
          `${h.targets_delivered}<small> of ${h.targets_present}</small>`,
          [
            ...fifo(`${base && base.targets_delivered} of ${h.targets_present}`),
            ...versus(`${otherName}: <b>${other && other.targets_delivered} of ${other && other.targets_present}</b>`),
          ],
          true
        ),
        tileBox("Found by tagger", `${h.targets_found}<small> of ${h.targets_present}</small>`, [
          ...versus(`${otherName}: <b>${other && other.targets_found} of ${other && other.targets_present}</b>`),
        ]),
        tileBox("Sight to delivery, median", time(h.delay_median_s), [
          ...linkUp(h.delay_up_median_s, h.delay_median_s),
          ...fifoDelay(base && base.delay_median_s),
          ...versus(`${otherName}: <b>${other && time(other.delay_median_s)}</b>`),
        ]),
        tileBox("Sight to delivery, worst", time(h.delay_worst_s), [
          ...linkUp(h.delay_up_worst_s, h.delay_worst_s),
          ...fifoDelay(base && base.delay_worst_s),
          ...versus(`${otherName}: <b>${other && time(other.delay_worst_s)}</b>`),
        ]),
        tileBox(
          "Left on scout",
          `${known(h.targets_stranded)}<small> ${h.targets_stranded === 1 ? "target" : "targets"}</small>`,
          [
            `<b>${known(h.targets_stranded_found)}</b> found by tagger · <b>${known(h.frames_stranded)}</b> frames`,
            ...(run.bank_cap || h.frames_evicted
              ? [
                  `evicted: <b>${h.targets_evicted || 0}</b> ` +
                    `${h.targets_evicted === 1 ? "target" : "targets"} · <b>${h.frames_evicted || 0}</b> frames`,
                ]
              : []),
            ...versus(`${otherName}: <b>${other && known(other.targets_stranded)}</b> targets, <b>${other && known(other.frames_stranded)}</b> frames`),
          ]
        )
      );
    } else {
      overview.append(
        tileBox("Targets", "–", ["no ground truth"], true)
      );
    }
    const tiles = $("db-tiles-network");
    tiles.textContent = "";
    const lag = (seconds) => `<b>${seconds < 10 ? seconds.toFixed(1) : Math.round(seconds)}</b> s`;
    // Bytes that crossed the link without completing a frame; under 1% is only framing.
    const lost = missing(h.bytes_delivered) ? 0 : h.bytes_sent - h.bytes_delivered;
    const lags = [
      ...(missing(h.outage_noticed_s) ? [] : [`noticed in ${lag(h.outage_noticed_s)}`]),
      ...(missing(h.outage_resumed_s) ? [] : [`resumed in ${lag(h.outage_resumed_s)}`]),
    ];
    tiles.append(
      tileBox("Link down", clock(h.outage_s), [
        `<b>${h.outages}</b> outage${h.outages === 1 ? "" : "s"} · ${percent(h.outage_s, run.duration_s)}`,
        ...(lags.length ? [(h.outages > 1 ? "median: " : "") + lags.join(" · ")] : []),
      ])
    );
    tiles.append(
      tileBox("Frames delivered", `${h.frames_delivered}<small> of ${h.frames_tagged}</small>`, [
        `<b>${h.frames_stranded}</b> left on scout` +
          (h.frames_evicted ? ` · <b>${h.frames_evicted}</b> evicted` : "") +
          (h.frames_captured > h.frames_tagged
            ? ` · <b>${h.frames_captured - h.frames_tagged}</b> dropped`
            : ""),
        ...(h.bank_peak
          ? [
              `bank peaked at <b>${h.bank_peak}</b> frames` +
                (h.held_peak_bytes ? ` · scout held up to <b>${bytes(h.held_peak_bytes)}</b>` : ""),
            ]
          : []),
        ...versus(`${otherName}: <b>${other && other.frames_delivered}</b> delivered, <b>${other && other.frames_stranded}</b> left on scout`),
      ])
    );
    tiles.append(
      tileBox("Data sent", bytes(h.bytes_sent), [
        `<b>${speed(h.avg_kbps)}</b> average · <b>${percent(h.bytes_sent, h.bytes_all_frames)}</b> ` +
          `of all frames (${bytes(h.bytes_all_frames)} est.)`,
        ...(lost * 100 >= h.bytes_sent && lost > 0
          ? [`<b>${percent(lost, h.bytes_sent)}</b> spent on frames that never arrived`]
          : []),
        ...versus(`${otherName}: <b>${other && bytes(other.bytes_sent)}</b>`),
      ])
    );

    // What tagging cost the scout. Power, memory and GPU load exist only on a Jetson.
    const cost = $("db-tiles-tagging");
    const scout = d.scout || {};
    const gb = (megabytes) => (megabytes / 1024).toFixed(1);
    cost.textContent = "";
    if (!missing(h.tag_ms_median)) {
      cost.append(
        tileBox("Tagging time per frame", `${Math.round(h.tag_ms_median)}<small> ms</small>`, [
          `95% of frames under <b>${Math.round(h.tag_ms_p95)}</b> ms`,
        ])
      );
    }
    if (!missing(scout.power_w_mean)) {
      cost.append(
        tileBox("Scout power", `${scout.power_w_mean.toFixed(1)}<small> W</small>`, [
          `peak <b>${scout.power_w_peak.toFixed(1)}</b> W`,
        ])
      );
    }
    if (!missing(scout.ram_mb_peak)) {
      cost.append(
        tileBox("Scout memory", `${gb(scout.ram_mb_peak)}<small> GB</small>`, [
          (missing(scout.ram_mb_total) ? "peak" : `peak, of <b>${gb(scout.ram_mb_total)}</b> GB`) +
            (missing(scout.gpu_percent_mean)
              ? ""
              : ` · GPU <b>${Math.round(scout.gpu_percent_mean)}%</b> average`),
        ])
      );
    }
    cost.hidden = !cost.children.length;

    // tables
    const targets = $("db-targets");
    const others = $("db-others");
    const queried = d.targets.filter((t) => t.relevant);
    targets.innerHTML = queried.length
      ? "<tr><th></th><th>Target</th><th>In view</th><th>Found by tagger</th>" +
        "<th>Delivered</th>" +
        (base ? `<th><abbr title="${FIFO_WORDS}">FIFO</abbr></th>` : "") +
        "<th class='num'>Sight to delivery</th></tr>"
      : "";
    $("db-fifo-tag").hidden = !base || !queried.length;
    $("db-targets-none").hidden = queried.length > 0;
    text($("db-targets-none"), "none");
    others.innerHTML = "<tr><th>Object</th><th>In view</th><th class='num'>Delivered</th></tr>";
    for (const t of d.targets) {
      if (!t.relevant) {
        const row = element("tr");
        row.append(
          element("td", null, t.label),
          element("td", null, `${clock(t.first_s)} – ${clock(t.last_s)}`),
          element("td", "num", t.delivered ? clock(t.delivered_s) : "no")
        );
        others.append(row);
        continue;
      }
      const row = element("tr");
      const picture = element("td");
      if (t.frame_id !== null) {
        const image = element("img");
        image.loading = "lazy";
        image.src = T.thumbUrl(run.id, t.frame_id);
        picture.append(image);
      }
      const label = element("td", null, t.label);
      const found = element("td", t.found ? "yes" : "no");
      found.textContent = t.found ? `yes · ${clock(t.found_s)}` : "missed";
      const delivered = element("td", t.delivered ? "yes" : "no");
      delivered.textContent = t.delivered
        ? `yes · ${clock(t.delivered_s)}`
        : t.evicted
          ? "evicted"
          : "left on scout";
      row.append(
        picture,
        label,
        element("td", null, `${clock(t.first_s)} – ${clock(t.last_s)}`),
        found,
        delivered
      );
      if (base) {
        const naive = !missing(t.baseline_delivered_s);
        row.append(element("td", naive ? null : "no", naive ? clock(t.baseline_delivered_s) : "never"));
      }
      row.append(element("td", "num", t.delay_s === null ? "–" : clock(t.delay_s)));
      targets.append(row);
    }

    const classes = $("db-classes");
    classes.innerHTML =
      "<tr><th>Class</th><th class='num'>Sightings delivered</th><th class='num'>Frames holding it</th>" +
      "<th class='num'>Frames sent</th></tr>";
    for (const c of d.classes) {
      const row = element("tr", c.queried ? null : "other");
      const label = element("td", null, c.label);
      if (c.queried) label.append(element("span", "chip", "queried"));
      row.append(
        label,
        element("td", "num", `${c.sightings_delivered} of ${c.sightings}`),
        element("td", "num", String(c.frames)),
        element("td", "num", `${c.frames_sent} (${percent(c.frames_sent, c.frames)})`)
      );
      classes.append(row);
    }

    const queries = $("db-queries");
    queries.innerHTML =
      "<tr><th>Query</th><th class='num'>Asked</th><th class='num'>Reached scout</th>" +
      "<th class='num'>Took</th><th class='num'>Attempts</th></tr>";
    for (const q of d.queries) {
      const got = q.delivered_s !== null && q.delivered_s !== undefined;
      const row = element("tr");
      row.append(
        element("td", null, q.phrases.join(", ")),
        element("td", "num", q.id === 0 ? "at start" : clock(q.requested_s)),
        element("td", got ? "num" : "num no", got ? clock(q.delivered_s) : "never"),
        element("td", "num", got && q.id !== 0 ? clock(q.delivered_s - q.requested_s) : "–"),
        element("td", "num", String(q.attempts))
      );
      queries.append(row);
    }

    const key = $("db-compare-key");
    key.hidden = !compare;
    if (compare) key.lastElementChild.textContent = `bank, ${otherName}`;

    renderTagging(d.tagging);
    sheetShown = 0;
    $("db-sheet").textContent = "";
    moreSheet();
    drawDebriefChart();
  }

  function decimals(value, places) {
    return value === null || value === undefined ? "–" : value.toFixed(places);
  }

  function renderTagging(tagging) {
    const table = $("db-tagging");
    const note = $("db-tagging-note");
    table.textContent = "";
    if (!tagging) {
      note.textContent = "no ground truth";
      return;
    }
    const f = tagging.frame;
    const t = tagging.target;
    table.innerHTML =
      "<tr><th></th><th class='num'>True positives</th><th class='num'>False positives</th>" +
      "<th class='num'>False negatives</th><th class='num'>True negatives</th>" +
      "<th class='num'>Precision</th><th class='num'>Recall</th><th class='num'>F1</th>" +
      "<th class='num'>Accuracy</th></tr>";
    const row = (label, cells) => {
      const tr = element("tr");
      tr.append(element("td", null, label));
      for (const cell of cells) {
        const td = element("td", "num");
        td.innerHTML = cell;
        tr.append(td);
      }
      table.append(tr);
    };
    row("Per frame", [
      String(f.tp),
      String(f.fp),
      String(f.fn),
      String(f.tn),
      decimals(f.precision, 2),
      decimals(f.recall, 2),
      decimals(f.f1, 2),
      `${decimals(f.accuracy, 3)}<small>all empty ${decimals(f.accuracy_if_all_empty, 3)}</small>`,
    ]);
    row("Per target", [
      `${t.real}<small>of ${t.encounters} encounters</small>`,
      `${t.encounters - t.real}<small>encounters</small>`,
      `${t.sightings - t.found}<small>of ${t.sightings} sightings</small>`,
      "–",
      decimals(t.precision, 2),
      decimals(t.recall, 2),
      decimals(t.f1, 2),
      "–",
    ]);
    note.textContent = "";
  }

  function drawDebriefChart() {
    if (!debrief) return;
    timeline($("db-chart"), {
      points: debrief.points,
      tMax: debrief.run.duration_s,
      queries: debrief.queries,
      deliveries: debrief.deliveries,
      compare: compare ? compare.points : null,
    });
  }

  function moreSheet() {
    const only = $("db-only").checked;
    const list = debrief.deliveries
      .map((d, i) => ({ ...d, order: i + 1 }))
      .filter((d) => !only || d.target);
    const sheet = $("db-sheet");
    const upTo = Math.min(list.length, sheetShown + 48);
    for (let i = sheetShown; i < upTo; i++) {
      const d = list[i];
      const figure = element("figure", `thumb${d.target ? " det" : ""}`);
      const image = element("img");
      image.loading = "lazy";
      image.alt = "";
      image.src = T.thumbUrl(debrief.run.id, d.id);
      const caption = element("figcaption");
      caption.append(
        element("span", null, `#${d.order} · ${clock(d.t_s)}`),
        element("span", d.delivered_s - d.t_s >= 5 ? "late" : null, `+${clock(d.delivered_s - d.t_s)}`)
      );
      figure.append(image, caption);
      if (d.target) figure.append(element("span", "mark", d.truth.join(", ")));
      sheet.append(figure);
    }
    sheetShown = upTo;
    const button = $("db-more");
    button.hidden = sheetShown >= list.length;
    if (!list.length) sheet.append(element("div", "quiet", "none"));
  }

  const TABS = ["overview", "tagging", "network"];
  let firstTab = TABS.includes(location.hash.slice(1)) ? location.hash.slice(1) : null;

  // Show one tab of the debrief and put it in the address, so a tab can be linked.
  function setTab(name) {
    const tab = TABS.includes(name) ? name : "overview";
    for (const id of TABS) {
      const selected = id === tab;
      $(`tab-${id}`).hidden = !selected;
      $(`tabbtn-${id}`).setAttribute("aria-selected", String(selected));
      $(`tabbtn-${id}`).tabIndex = selected ? 0 : -1;
    }
    if (location.hash !== `#${tab}`) history.replaceState(null, "", `#${tab}`);
    if (tab === "network") requestAnimationFrame(drawDebriefChart);
  }

  function currentTab() {
    return TABS.find((id) => !$(`tab-${id}`).hidden) || "overview";
  }

  function fillCompare(runs) {
    const select = $("db-compare");
    const run = debrief.run;
    const alike = runs.filter(
      (r) => r.id !== run.id && r.mission === run.mission && r.seed === run.seed
    );
    select.textContent = "";
    select.append(new Option(alike.length ? "none" : "no other run", ""));
    for (const r of alike) {
      select.append(new Option(differs(r, run), r.id));
    }
    select.disabled = !alike.length;
    select.value = compare ? compare.run.id : "";
  }

  function showDebrief(data) {
    debrief = data;
    compare = null;
    renderDebrief();
    setTab(firstTab || "overview"); // a tab named in the address wins once, at page load
    firstTab = null;
    loadRuns().then((runs) => {
      fillCompare(runs);
      const wanted = params.get("compare");
      if (wanted && $("db-compare").querySelector(`option[value="${wanted}"]`)) {
        $("db-compare").value = wanted;
        $("db-compare").onchange();
      }
    });
  }

  function openRun(id) {
    T.get(`/api/runs/${id}/debrief`)
      .then((data) => {
        opened = id;
        showDebrief(data);
        render();
        window.scrollTo(0, 0);
      })
      .catch(fail);
  }

  // ---- which screen ----------------------------------------------------------------------

  function render() {
    if (!state || !options) return;
    let view = "setup";
    if (opened) view = "debrief";
    else if (state.phase === "running" || state.phase === "draining") view = "live";
    else if (state.phase === "ended") view = "debrief";

    if (view === "debrief" && !opened) {
      if (!debrief || debrief.run.id !== state.run_id) {
        view = "live";
        if (loadingDebrief !== state.run_id) {
          loadingDebrief = state.run_id;
          T.get("/api/debrief")
            .then((data) => {
              showDebrief(data);
              render();
              window.scrollTo(0, 0);
            })
            .catch(() => {
              loadingDebrief = null;
            });
        }
      }
    }

    const body = document.body;
    if (body.dataset.view !== view) {
      // A tab's name belongs in the address only while the debrief is on screen.
      if (body.dataset.view === "debrief" && location.hash) {
        history.replaceState(null, "", location.pathname + location.search);
      }
      body.dataset.view = view;
      if (view === "debrief" && debrief) setTab(currentTab());
      if (view === "setup") {
        $("top-run").textContent = "";
        loadRuns();
      }
      if (view === "debrief") requestAnimationFrame(drawDebriefChart);
    }
    const pill = $("top-phase");
    const phase = opened ? "ended" : state.phase;
    pill.dataset.phase = phase;
    text(
      pill,
      { idle: "ready", running: "in flight", draining: "draining", ended: "debrief" }[phase]
    );
    if (view === "live" && state.config) renderLive();
    else if (!$("scout-video").paused) $("scout-video").pause();
  }

  function onMessage(message) {
    if (message.type === "hello") {
      points = message.points.slice();
    } else if (message.type === "point") {
      points.push(message);
    } else if (message.type === "state") {
      state = message;
      render();
    }
  }

  // ---- wiring ----------------------------------------------------------------------------

  async function main() {
    T = await chooseTransport();
    options = await T.get("/api/options");
    setup = { ...options.defaults, query: options.defaults.query.slice() };
    for (const key of ["mission", "profile"]) {
      if (params.get(key)) setup[key] = params.get(key);
    }
    if (params.get("seed")) setup.seed = Number(params.get("seed"));
    if (params.get("adaptive")) setup.adaptive_window = true;
    if (params.has("fixed")) setup.adaptive_window = false;
    if (params.get("encoder")) setup.encoder = params.get("encoder");
    if (params.get("cap")) setup.bank_cap = Number(params.get("cap"));
    // Never start on an encoder this machine does not have.
    const usable = (options.encoders || []).filter((e) => e.available !== false);
    if (usable.length && !usable.some((e) => e.id === setup.encoder)) setup.encoder = usable[0].id;
    if (params.get("query")) setup.query = [params.get("query")];

    $("in-seed").value = setup.seed;
    $("in-seed").oninput = () => (setup.seed = Number($("in-seed").value) || 0);
    $("in-query").value = setup.query.join(", ");
    presets($("setup-presets"), $("in-query"));
    presets($("live-presets"), $("live-query"));
    renderSetup();

    $("btn-start").onclick = () => {
      const query = phrases($("in-query"));
      if (!query.length) return fail(new Error("query needed"));
      startMission({ ...setup, query });
    };
    $("btn-stop").onclick = () => post("/api/mission/stop");
    $("btn-reset").onclick = () => {
      opened = null;
      debrief = null;
      post("/api/mission/reset");
    };

    const sendQuery = () => {
      const query = phrases($("live-query"));
      if (!query.length) return;
      post("/api/query", { phrases: query });
      $("live-query").value = "";
      $("live-query").dispatchEvent(new Event("input"));
    };
    $("btn-query").onclick = sendQuery;
    $("live-query").onkeydown = (event) => event.key === "Enter" && sendQuery();
    $("in-query").onkeydown = (event) => event.key === "Enter" && $("btn-start").click();

    $("btn-cut").onclick = () => post("/api/link", { mode: "down" });
    $("btn-restore").onclick = () => post("/api/link", { mode: "up" });
    for (const kbps of [null, 5000, 2500, 1000, 500]) {
      const button = element("button", null, kbps === null ? "no cap" : rate(kbps));
      button.type = "button";
      button.dataset.kbps = kbps === null ? "" : String(kbps);
      button.onclick = () => post("/api/link", { mode: "rate", kbps });
      $("rates").append(button);
    }

    $("db-new").onclick = () => {
      // Leaving a reopened earlier run must not end a mission that is flying meanwhile.
      const flying = opened && state && state.phase === "running";
      opened = null;
      debrief = null;
      if (flying) render();
      else post("/api/mission/reset");
    };
    $("db-again").onclick = () => {
      const run = debrief.run;
      startMission({
        mission: run.mission,
        profile: run.profile,
        seed: run.seed,
        query: run.query,
        adaptive_window: run.adaptive_window,
        encoder: run.encoder,
        bank_cap: run.bank_cap || null,
      });
    };
    $("db-compare").onchange = () => {
      const id = $("db-compare").value;
      if (!id) {
        compare = null;
        renderDebrief();
        return;
      }
      T.get(`/api/runs/${id}/debrief`)
        .then((data) => {
          compare = data;
          renderDebrief();
        })
        .catch(fail);
    };
    $("db-only").onchange = () => {
      sheetShown = 0;
      $("db-sheet").textContent = "";
      moreSheet();
    };
    $("db-more").onclick = moreSheet;
    for (const id of TABS) {
      $(`tabbtn-${id}`).onclick = (event) => {
        event.preventDefault();
        setTab(id);
      };
    }
    $("db-tabs").onkeydown = (event) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (!step) return;
      const next = TABS[(TABS.indexOf(currentTab()) + step + TABS.length) % TABS.length];
      setTab(next);
      $(`tabbtn-${next}`).focus();
    };
    window.addEventListener("hashchange", () => {
      if (document.body.dataset.view === "debrief") setTab(location.hash.slice(1));
    });
    window.addEventListener("resize", () => {
      if (document.body.dataset.view === "debrief") drawDebriefChart();
      else if (state && state.config) render();
    });

    T.connect(onMessage);
    loadRuns();
    if (T.mock && params.has("autostart")) {
      startMission({ ...setup, query: phrases($("in-query")) });
    }
    if (T.mock && params.get("open")) openRun(params.get("open"));
  }

  main();
})();
