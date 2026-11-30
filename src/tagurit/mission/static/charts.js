/*
 * The outage and recovery timeline: bank size over time, with the link's outages and rate
 * caps shaded behind it, and two thin lanes on top that put the link as it really was next
 * to what the scout believed. Drawn on a canvas; no library.
 */
(function () {
  "use strict";

  function css(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function clock(seconds) {
    const s = Math.max(0, Math.round(seconds));
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  }

  function rate(kbps) {
    if (kbps === null || kbps === undefined) return "no cap";
    return kbps >= 1000 ? `${+(kbps / 1000).toFixed(1)} Mbps` : `${kbps} kbps`;
  }

  function niceCeiling(value) {
    const steps = [5, 10, 20, 40, 60, 100, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000];
    return steps.find((s) => s >= value) || Math.ceil(value / 1000) * 1000;
  }

  function tickStep(span) {
    return [10, 15, 30, 60, 120, 300, 600].find((s) => span / s <= 9) || 900;
  }

  /*
   * opts: { points: [Point], tMax, queries: [{phrases, requested_s, delivered_s}] | null,
   *         deliveries: [{delivered_s, target}] | null, compare: [Point] | null,
   *         now: seconds | null,
   *         slim: true draws the strip under the live view: no link and scout lanes, no
   *               live-queue line, two y ticks }
   */
  function timeline(canvas, opts) {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    const ratio = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    const g = canvas.getContext("2d");
    g.setTransform(ratio, 0, 0, ratio, 0, 0);
    g.clearRect(0, 0, width, height);

    const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
    const colour = {
      up: css("--ok"),
      down: css("--red"),
      warn: css("--warn"),
      ink: css("--ink"),
      muted: css("--muted"),
      faint: css("--faint"),
      line: css("--line"),
    };
    const font = (size, weight) =>
      `${weight || 500} ${size * rem}px ${css("--sans") || "system-ui, sans-serif"}`;

    const left = 4.6 * rem;
    const right = 0.9 * rem;
    const lane = 0.34 * rem;
    const laneGap = 0.42 * rem;
    const slim = !!opts.slim;
    const lanesTop = 0.4 * rem; // room for the lane labels' ascenders
    const top = slim ? 0.5 * rem : lanesTop + 2 * lane + 2 * laneGap + 0.5 * rem;
    const bottom = height - 1.5 * rem;
    const plotW = width - left - right;
    const plotH = bottom - top;

    const points = opts.points || [];
    const tMax = Math.max(opts.tMax || 0, points.length ? points[points.length - 1].t_s : 0, 30);
    const x = (t) => left + (Math.min(t, tMax) / tMax) * plotW;
    const peak = Math.max(
      5,
      ...points.map((p) => (opts.slim ? p.bank : Math.max(p.bank, p.live))),
      ...(opts.compare || []).map((p) => p.bank)
    );
    const yMax = niceCeiling(peak * 1.08);
    const y = (v) => bottom - (v / yMax) * plotH;

    // spans of constant link and belief
    const spans = points.map((p, i) => ({
      from: p.t_s,
      to: i + 1 < points.length ? points[i + 1].t_s : p.t_s + 1,
      point: p,
    }));
    function runs(key) {
      const out = [];
      for (const s of spans) {
        const value = key(s.point);
        const last = out[out.length - 1];
        if (last && last.value === value) last.to = s.to;
        else out.push({ from: s.from, to: s.to, value });
      }
      return out;
    }
    const linkRuns = runs((p) => (p.link_up ? (p.kbps === null ? "up" : `cap:${p.kbps}`) : "down"));
    const scoutRuns = runs((p) => p.scout);

    // shading behind the plot: a light red wash while the link is down, a grey hatch
    // while its rate is capped
    function hatch(x0, x1) {
      g.save();
      g.beginPath();
      g.rect(x0, top, x1 - x0, plotH);
      g.clip();
      g.strokeStyle = colour.faint;
      g.globalAlpha = 0.55;
      g.lineWidth = 1;
      g.beginPath();
      const stride = 0.55 * rem;
      for (let at = x0 - plotH; at < x1; at += stride) {
        g.moveTo(at, bottom);
        g.lineTo(at + plotH, top);
      }
      g.stroke();
      g.restore();
    }
    g.font = font(0.72, 600);
    g.textBaseline = "top";
    g.textAlign = "left"; // the context keeps its state between redraws
    for (const run of linkRuns) {
      if (run.value === "up") continue;
      const x0 = x(run.from);
      const x1 = x(run.to);
      const down = run.value === "down";
      if (down) {
        g.fillStyle = colour.down;
        g.globalAlpha = 0.13;
        g.fillRect(x0, top, x1 - x0, plotH);
        g.globalAlpha = 1;
      } else {
        hatch(x0, x1);
      }
      g.fillStyle = down ? colour.down : colour.muted;
      const text = down ? "link down" : rate(Number(run.value.slice(4)));
      if (x1 - x0 > g.measureText(text).width + 0.8 * rem) {
        g.fillText(text, x0 + 0.35 * rem, top + 0.3 * rem);
      }
    }

    // grid and y axis
    g.strokeStyle = colour.line;
    g.fillStyle = colour.muted;
    g.lineWidth = 1;
    g.font = font(0.72);
    g.textAlign = "right";
    g.textBaseline = "middle";
    const rules = slim ? 1 : 2;
    for (let i = 0; i <= rules; i++) {
      const value = (yMax * i) / rules;
      g.beginPath();
      g.moveTo(left, y(value));
      g.lineTo(left + plotW, y(value));
      g.stroke();
      g.fillText(String(value), left - 0.5 * rem, y(value));
    }
    if (!slim) {
      g.save();
      g.translate(0.9 * rem, top + plotH / 2);
      g.rotate(-Math.PI / 2);
      g.textAlign = "center";
      g.fillText("frames waiting", 0, 0);
      g.restore();
    }

    // x axis
    g.textAlign = "center";
    g.textBaseline = "top";
    const step = tickStep(tMax);
    for (let t = 0; t <= tMax + 0.001; t += step) {
      g.fillText(clock(t), x(t), bottom + 0.35 * rem);
    }

    function stepLine(series, key) {
      g.beginPath();
      series.forEach((p, i) => {
        const px = x(p.t_s);
        const py = y(key(p));
        if (i === 0) g.moveTo(px, py);
        else {
          g.lineTo(px, y(key(series[i - 1])));
          g.lineTo(px, py);
        }
      });
    }

    if (opts.compare && opts.compare.length) {
      g.setLineDash([0.4 * rem, 0.3 * rem]);
      g.strokeStyle = colour.muted;
      g.lineWidth = 1.5;
      stepLine(opts.compare, (p) => p.bank);
      g.stroke();
      g.setLineDash([]);
      g.globalAlpha = 1;
    }

    if (points.length) {
      stepLine(points, (p) => p.bank);
      g.lineTo(x(points[points.length - 1].t_s), bottom);
      g.lineTo(x(points[0].t_s), bottom);
      g.closePath();
      g.fillStyle = colour.ink;
      g.globalAlpha = 0.1;
      g.fill();
      g.globalAlpha = 1;
      stepLine(points, (p) => p.bank);
      g.strokeStyle = colour.ink;
      g.lineWidth = 2;
      g.stroke();

      if (!slim) {
        stepLine(points, (p) => p.live);
        g.strokeStyle = colour.muted;
        g.lineWidth = 1;
        g.stroke();
      }
    }

    // deliveries along the floor of the plot
    if (opts.deliveries) {
      for (const d of opts.deliveries) {
        const px = x(d.delivered_s);
        g.strokeStyle = d.target ? colour.ink : colour.faint;
        g.globalAlpha = d.target ? 1 : 0.5;
        g.lineWidth = d.target ? 2 : 1;
        g.beginPath();
        g.moveTo(px, bottom);
        g.lineTo(px, bottom - (d.target ? 1.1 : 0.45) * rem);
        g.stroke();
      }
      g.globalAlpha = 1;
    }

    // query changes: asked for, and when the scout got it
    if (opts.queries) {
      g.font = font(0.72, 600);
      g.textBaseline = "top";
      opts.queries.forEach((q) => {
        if (q.id === 0) return;
        const asked = x(q.requested_s);
        g.strokeStyle = colour.ink;
        g.lineWidth = 1;
        g.setLineDash([0.25 * rem, 0.25 * rem]);
        g.beginPath();
        g.moveTo(asked, top);
        g.lineTo(asked, bottom);
        g.stroke();
        g.setLineDash([]);
        if (q.delivered_s !== null && q.delivered_s !== undefined) {
          const got = x(q.delivered_s);
          g.beginPath();
          g.moveTo(got, top);
          g.lineTo(got, bottom);
          g.stroke();
          g.beginPath(); // a rule across the top: how long the change was in transit
          g.lineWidth = 2;
          g.strokeStyle = colour.warn;
          g.moveTo(asked, top + 1);
          g.lineTo(got, top + 1);
          g.stroke();
        }
        g.fillStyle = colour.ink;
        const text = `query: ${q.phrases.join(", ")}`;
        const wide = g.measureText(text).width;
        g.textAlign = asked + wide + rem > left + plotW ? "right" : "left";
        g.fillText(text, asked + (g.textAlign === "left" ? 0.3 : -0.3) * rem, top + 1.5 * rem);
      });
    }

    // lanes: the link as it was, and what the scout believed
    const laneColour = {
      up: colour.up,
      down: colour.down,
      CONNECTED: colour.up,
      DISCONNECTED: colour.down,
      REINTEGRATING: colour.warn,
      STARTING: colour.line,
    };
    function drawLane(index, list, label) {
      const yTop = lanesTop + index * (lane + laneGap);
      for (const run of list) {
        g.fillStyle = laneColour[run.value] || colour.warn;
        g.fillRect(x(run.from), yTop, Math.max(1, x(run.to) - x(run.from)), lane);
      }
      g.fillStyle = colour.muted;
      g.font = font(0.7);
      g.textAlign = "right";
      g.textBaseline = "middle";
      g.fillText(label, left - 0.5 * rem, yTop + lane / 2 + 0.5);
    }
    if (!slim) {
      drawLane(0, linkRuns, "link");
      drawLane(1, scoutRuns, "scout");
    }

    if (opts.now !== null && opts.now !== undefined && points.length) {
      g.strokeStyle = colour.ink;
      g.lineWidth = 1;
      g.beginPath();
      g.moveTo(x(opts.now), 0);
      g.lineTo(x(opts.now), bottom);
      g.stroke();
      g.globalAlpha = 1;
    }
  }

  window.TaguritCharts = { timeline, clock, rate };
})();
