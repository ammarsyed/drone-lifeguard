// Live demo. Asks web/server.py to run the real simulator (sim/) for all four methods with the
// same seed, then plays the recorded missions side by side. Drone, footprint, swimmers, belief and
// detections come from the recording; the glare patch is recomputed here with physics.js from the
// drone's (interpolated) position so it moves smoothly.
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);

  const ORDER = ["planner", "planner_noglare", "lawnmower", "hover"];
  const COLOR = { planner: "#257de0", planner_noglare: "#f47230", lawnmower: "#00b894", hover: "#f2a600" };
  const NAMES = { planner: "Planner (ours)", planner_noglare: "Planner, no glare model", lawnmower: "Lawnmower", hover: "Fixed hover" };
  const PRESETS = {
    baseline: { seed: 1004, el: 35, az: 90, wind: 6, hs: 0.8 },
    highsun: { seed: 1004, el: 75, az: 90, wind: 6, hs: 0.8 },
    behind: { seed: 1004, el: 35, az: 270, wind: 6, hs: 0.8 },
    rough: { seed: 1004, el: 35, az: 90, wind: 6, hs: 1.5 },
    wind: { seed: 1004, el: 35, az: 90, wind: 10, hs: 0.8 },
  };
  const VIEW = { x0: -4, x1: 244, y0: -22, y1: 164 };   // world box drawn in each panel (m)
  const GSTEP = 4, GNX = 61, GNY = 42;                    // glare grid: x = 0..240, y = 0..164 every 4 m

  const S = { data: null, t: 0, t1: 1, playing: false, speed: 4, big: -1, last: 0, dirty: true, sun: null, busy: false };
  const panels = [];
  const cards = [];

  // belief colormap: quantized log10 p (1..255) -> light to dark purple, 0 = transparent
  const LUT = (() => {
    const st = [[242, 240, 247], [203, 201, 226], [158, 154, 200], [117, 107, 177], [84, 39, 143]];
    const out = new Uint8ClampedArray(256 * 4);
    for (let v = 1; v < 256; v++) {
      const t = (v - 1) / 254, f = t * (st.length - 1), i = Math.min(Math.floor(f), st.length - 2), u = f - i;
      for (let c = 0; c < 3; c++) out[v * 4 + c] = st[i][c] + (st[i + 1][c] - st[i][c]) * u;
      out[v * 4 + 3] = 255 * (0.18 + 0.72 * t);
    }
    return out;
  })();

  const rgba = (hex, a) => {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
  };
  const lerpAngle = (a, b, u) => a + ((((b - a) % 360) + 540) % 360 - 180) * u;

  function beliefBytes(fr) {
    if (!fr._b) {
      const s = atob(fr.b);
      const a = new Uint8Array(s.length);
      for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i);
      fr._b = a;
    }
    return fr._b;
  }

  // index of the last frame at or before t, plus the fraction toward the next one
  function frameAt(run, t) {
    const F = run.frames, n = F.length;
    if (t <= F[0].t) return { i: 0, j: 0, a: 0 };
    if (t >= F[n - 1].t) return { i: n - 1, j: n - 1, a: 0 };
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (F[m].t <= t) lo = m; else hi = m;
    }
    return { i: lo, j: hi, a: (t - F[lo].t) / (F[hi].t - F[lo].t) };
  }

  // ------------------------------------------------------------------ panels
  function makePanel(method, idx) {
    const el = document.createElement("div");
    el.className = "panel";
    el.innerHTML =
      `<div class="panel-head"><span class="dot" style="background:${COLOR[method]}"></span>` +
      `<span class="nm">${NAMES[method]}</span><span class="fa"></span><span class="hud"></span><span class="status"></span></div>` +
      `<div class="cv"><canvas></canvas><div class="overlay">Loading…</div></div>`;
    const p = {
      method, el, run: null, w: 0, h: 0, dpr: 1, bIdx: -1, bRun: null,
      fa: el.querySelector(".fa"), hud: el.querySelector(".hud"), status: el.querySelector(".status"),
      cv: el.querySelector(".cv"), canvas: el.querySelector("canvas"), overlay: el.querySelector(".overlay"),
      bCanvas: document.createElement("canvas"), gCanvas: document.createElement("canvas"),
      gvals: new Float32Array(GNX * GNY), cache: {},
    };
    p.ctx = p.canvas.getContext("2d");
    p.gCanvas.width = GNX; p.gCanvas.height = GNY;
    p.gctx = p.gCanvas.getContext("2d");
    p.gimg = p.gctx.createImageData(GNX, GNY);
    el.addEventListener("click", () => setBig(S.big === idx ? -1 : idx));
    new ResizeObserver(() => resize(p)).observe(p.cv);
    return p;
  }

  function setBig(i) {
    S.big = i;
    $("panels").classList.toggle("single", i >= 0);
    panels.forEach((p, k) => p.el.classList.toggle("big", k === i));
    S.dirty = true;
  }

  function resize(p) {
    const r = p.cv.getBoundingClientRect();
    p.dpr = window.devicePixelRatio || 1;
    p.w = r.width; p.h = r.height;
    p.canvas.width = Math.max(1, Math.round(r.width * p.dpr));
    p.canvas.height = Math.max(1, Math.round(r.height * p.dpr));
    draw(p);
  }

  function fit(p) {
    const vw = VIEW.x1 - VIEW.x0, vh = VIEW.y1 - VIEW.y0;
    const k = Math.min(p.w / vw, p.h / vh);
    const ox = (p.w - k * vw) / 2, oy = (p.h - k * vh) / 2;
    p.k = k;
    p.sx = (x) => ox + k * (x - VIEW.x0);
    p.sy = (y) => oy + k * (VIEW.y1 - y);
    p.box = [ox, oy, k * vw, k * vh];
  }

  // ------------------------------------------------------------------ drawing
  function draw(p) {
    if (!p.w || !p.h) return;
    const ctx = p.ctx;
    ctx.setTransform(p.dpr, 0, 0, p.dpr, 0, 0);
    ctx.clearRect(0, 0, p.w, p.h);
    fit(p);
    drawGround(p);
    const run = p.run;
    if (!run || !run.frames.length || !S.data) { drawLabels(p); return; }

    const t = Math.min(S.t, run.t_end);              // freeze on the last frame once the run is over
    const fi = frameAt(run, t);
    const A = run.frames[fi.i], B = run.frames[fi.j], a = fi.a;
    const L = (u, v) => u + (v - u) * a;
    const dx = L(A.d[0], B.d[0]), dy = L(A.d[1], B.d[1]), dz = L(A.d[2], B.d[2]);

    ctx.save();
    ctx.beginPath();
    ctx.rect(...p.box);
    ctx.clip();
    drawBelief(p, run, fi.i);
    drawGlare(p, dx, dy, dz);
    drawLabels(p);
    drawFootprint(p, A.fp, B.fp, a, COLOR[run.method]);
    drawTrail(p, run, fi.i, dx, dy);
    drawSwimmers(p, A, B, a);
    drawDetections(p, run, fi.i, t);
    drawEvents(p, run, t);
    drawDrone(p, dx, dy, lerpAngle(A.pan, B.pan, a));
    ctx.restore();
    drawHud(p, A, B, a);
    drawColorbar(p);
    drawSun(p);
  }

  function drawGround(p) {
    const ctx = p.ctx, { sx, sy } = p;
    const [bx, by, bw, bh] = p.box;
    ctx.fillStyle = "#e3eef8";
    ctx.fillRect(bx, by, bw, bh);
    ctx.fillStyle = "#efe4c6";
    ctx.fillRect(bx, sy(0), bw, by + bh - sy(0));
    ctx.strokeStyle = "#cdbb8c";
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(bx, sy(0)); ctx.lineTo(bx + bw, sy(0)); ctx.stroke();
  }

  function drawLabels(p) {
    const ctx = p.ctx, { sx, sy, k } = p;
    // rip current arrows (same current() as sim/models.py)
    ctx.strokeStyle = "rgba(11,37,69,0.30)";
    ctx.fillStyle = "rgba(11,37,69,0.30)";
    ctx.lineWidth = 1.3;
    for (let y = 6; y <= 150; y += 14) {
      const [ux, uy] = Phys.current(150, y);
      const len = Math.hypot(ux, uy) * 24;
      if (len < 3) continue;
      const ang = Math.atan2(uy, ux);
      const x0 = sx(150), y0 = sy(y), x1 = sx(150 + Math.cos(ang) * len), y1 = sy(y + Math.sin(ang) * len);
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      const sa = Math.atan2(y1 - y0, x1 - x0);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - 5 * Math.cos(sa - 0.45), y1 - 5 * Math.sin(sa - 0.45));
      ctx.lineTo(x1 - 5 * Math.cos(sa + 0.45), y1 - 5 * Math.sin(sa + 0.45));
      ctx.fill();
    }
    // swim zone
    const [x0, x1, y0, y1] = Phys.P.SWIM_ZONE;
    ctx.setLineDash([6, 5]);
    ctx.strokeStyle = "rgba(11,37,69,0.45)";
    ctx.lineWidth = 1.2;
    ctx.strokeRect(sx(x0), sy(y1), k * (x1 - x0), k * (y1 - y0));
    ctx.setLineDash([]);
    ctx.font = "11px -apple-system, Segoe UI, sans-serif";
    ctx.fillStyle = "rgba(11,37,69,0.65)";
    ctx.textBaseline = "bottom";
    ctx.fillText("swim zone", sx(x0) + 3, sy(y1) - 2);
    ctx.fillText("rip current", sx(150) + 8, sy(118));
    // tower + scale bar on the sand
    const [tx, ty] = Phys.P.TOWER;
    ctx.fillStyle = "#0b2545";
    ctx.fillRect(sx(tx) - 4, sy(ty) - 4, 8, 8);
    ctx.textBaseline = "middle";
    ctx.fillText("tower", sx(tx) + 8, sy(ty));
    ctx.strokeStyle = "#0b2545";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(sx(6), sy(-14)); ctx.lineTo(sx(56), sy(-14)); ctx.stroke();
    ctx.fillText("50 m", sx(60), sy(-14));
  }

  function drawBelief(p, run, i) {
    const g = S.data.scene.grid, ctx = p.ctx;
    if (p.bIdx !== i || p.bRun !== run) {
      if (p.bCanvas.width !== g.nx || p.bCanvas.height !== g.ny) {
        p.bCanvas.width = g.nx; p.bCanvas.height = g.ny;
        p.bctx = p.bCanvas.getContext("2d");
        p.bimg = p.bctx.createImageData(g.nx, g.ny);
      }
      const bytes = beliefBytes(run.frames[i]), d = p.bimg.data;
      for (let r = 0; r < g.ny; r++) {
        const src = (g.ny - 1 - r) * g.nx;          // row 0 of the belief is y = 0..6 m, draw it at the bottom
        for (let c = 0; c < g.nx; c++) {
          const v = bytes[src + c] * 4, o = (r * g.nx + c) * 4;
          d[o] = LUT[v]; d[o + 1] = LUT[v + 1]; d[o + 2] = LUT[v + 2]; d[o + 3] = LUT[v + 3];
        }
      }
      p.bctx.putImageData(p.bimg, 0, 0);
      p.bIdx = i; p.bRun = run;
    }
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(p.bCanvas, p.sx(0), p.sy(g.ny * g.cell), p.k * g.nx * g.cell, p.k * g.ny * g.cell);
    ctx.imageSmoothingEnabled = true;
  }

  function drawGlare(p, cx, cy, cz) {
    const ctx = p.ctx, G = p.gvals, d = p.gimg.data, wind = S.data.scene.params.wind;
    for (let j = 0; j < GNY; j++) {
      const y = j * GSTEP, r = GNY - 1 - j;
      for (let i = 0; i < GNX; i++) {
        const v = Phys.glare(i * GSTEP, y, cx, cy, cz, S.sun, wind);
        G[j * GNX + i] = v;
        const o = (r * GNX + i) * 4;
        d[o] = 255; d[o + 1] = 255; d[o + 2] = 255; d[o + 3] = 230 * v;
      }
    }
    p.gctx.putImageData(p.gimg, 0, 0);
    ctx.save();
    ctx.beginPath();
    ctx.rect(p.sx(0), p.sy(VIEW.y1), p.k * 240, p.sy(0) - p.sy(VIEW.y1));   // water only
    ctx.clip();
    ctx.drawImage(p.gCanvas, p.sx(-GSTEP / 2), p.sy((GNY - 1) * GSTEP + GSTEP / 2), p.k * GNX * GSTEP, p.k * GNY * GSTEP);
    // G = 0.5 contour (marching squares)
    ctx.beginPath();
    const X = (i) => p.sx(i * GSTEP), Y = (j) => p.sy(j * GSTEP);
    for (let j = 0; j < GNY - 1; j++) {
      for (let i = 0; i < GNX - 1; i++) {
        const v00 = G[j * GNX + i], v10 = G[j * GNX + i + 1], v11 = G[(j + 1) * GNX + i + 1], v01 = G[(j + 1) * GNX + i];
        const pts = [];
        const edge = (xa, ya, va, xb, yb, vb) => {
          if ((va >= 0.5) !== (vb >= 0.5)) {
            const u = (0.5 - va) / (vb - va);
            pts.push([xa + (xb - xa) * u, ya + (yb - ya) * u]);
          }
        };
        edge(i, j, v00, i + 1, j, v10);
        edge(i + 1, j, v10, i + 1, j + 1, v11);
        edge(i + 1, j + 1, v11, i, j + 1, v01);
        edge(i, j + 1, v01, i, j, v00);
        for (let q = 0; q + 1 < pts.length; q += 2) {
          ctx.moveTo(X(pts[q][0]), Y(pts[q][1]));
          ctx.lineTo(X(pts[q + 1][0]), Y(pts[q + 1][1]));
        }
      }
    }
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = "#c98a00";
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();
  }

  function drawFootprint(p, fa, fb, a, color) {
    const ctx = p.ctx;
    ctx.beginPath();
    for (let n = 0; n < fa.length; n += 2) {
      const x = fa[n] + (fb[n] - fa[n]) * a, y = fa[n + 1] + (fb[n + 1] - fa[n + 1]) * a;
      if (n === 0) ctx.moveTo(p.sx(x), p.sy(y)); else ctx.lineTo(p.sx(x), p.sy(y));
    }
    ctx.closePath();
    ctx.fillStyle = rgba(color, 0.16);
    ctx.fill();
    ctx.strokeStyle = rgba(color, 0.9);
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  function drawTrail(p, run, i, dx, dy) {
    const ctx = p.ctx, F = run.frames, n0 = Math.max(0, i - 40);
    ctx.lineWidth = 2;
    ctx.lineCap = "round";
    for (let m = n0; m <= i; m++) {
      const x0 = F[m].d[0], y0 = F[m].d[1];
      const x1 = m < i ? F[m + 1].d[0] : dx, y1 = m < i ? F[m + 1].d[1] : dy;
      ctx.strokeStyle = rgba(COLOR[run.method], 0.15 + 0.75 * (m - n0 + 1) / (i - n0 + 1));
      ctx.beginPath(); ctx.moveTo(p.sx(x0), p.sy(y0)); ctx.lineTo(p.sx(x1), p.sy(y1)); ctx.stroke();
    }
    ctx.lineCap = "butt";
  }

  function drawSwimmers(p, A, B, a) {
    const ctx = p.ctx;
    for (let n = 0; n < A.s.length; n += 2) {
      const x = p.sx(A.s[n] + (B.s[n] - A.s[n]) * a), y = p.sy(A.s[n + 1] + (B.s[n + 1] - A.s[n + 1]) * a);
      const distress = A.k >= 0 && n / 2 === A.k;
      if (distress) {
        const pulse = (performance.now() / 900) % 1;
        ctx.strokeStyle = `rgba(214,69,69,${0.6 * (1 - pulse)})`;
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(x, y, 5 + 9 * pulse, 0, 2 * Math.PI); ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(x, y, distress ? 5 : 3.4, 0, 2 * Math.PI);
      ctx.fillStyle = distress ? "#d64545" : "#7d848c";
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }
  }

  function drawDetections(p, run, i, t) {
    const ctx = p.ctx, g = S.data.scene.grid, F = run.frames;
    for (let m = i; m >= 0 && t - F[m].t < 2; m--) {
      const age = Math.max(0, t - F[m].t);
      ctx.strokeStyle = `rgba(224,168,0,${1 - age / 2})`;
      ctx.lineWidth = 2;
      for (const c of F[m].z) {
        const x = ((c % g.nx) + 0.5) * g.cell, y = (Math.floor(c / g.nx) + 0.5) * g.cell;
        ctx.beginPath(); ctx.arc(p.sx(x), p.sy(y), Math.max(6, p.k * 5) + 6 * age, 0, 2 * Math.PI); ctx.stroke();
      }
    }
  }

  function drawEvents(p, run, t) {
    const ctx = p.ctx;
    ctx.font = "bold 12px -apple-system, Segoe UI, sans-serif";
    ctx.textBaseline = "middle";
    for (const e of run.events) {
      if (e.t > t + 1e-6) continue;
      const x = p.sx(e.x), y = p.sy(e.y), fresh = t - e.t < 6;
      if (e.ok) {
        ctx.strokeStyle = "#1f9d55";
        ctx.lineWidth = 3;
        ctx.beginPath(); ctx.arc(x, y, p.k * S.data.scene.hit_tol, 0, 2 * Math.PI); ctx.stroke();
        label(ctx, "found", x + p.k * S.data.scene.hit_tol + 4, y, "#1f9d55");
      } else {
        const s = 6;
        ctx.strokeStyle = fresh ? "#d64545" : "rgba(214,69,69,0.45)";
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(x - s, y - s); ctx.lineTo(x + s, y + s);
        ctx.moveTo(x + s, y - s); ctx.lineTo(x - s, y + s);
        ctx.stroke();
        // label goes on the left so it can't sit under a "found" label if the spot is confirmed later
        const r = p.k * S.data.scene.hit_tol + 4;
        if (fresh) label(ctx, "false alarm", x - r - ctx.measureText("false alarm").width, y, "#d64545");
      }
    }
  }

  function label(ctx, text, x, y, color) {
    const w = ctx.measureText(text).width;
    ctx.fillStyle = "rgba(255,255,255,0.85)";
    ctx.fillRect(x - 3, y - 9, w + 6, 18);
    ctx.fillStyle = color;
    ctx.fillText(text, x, y);
  }

  function drawDrone(p, dx, dy, pan) {
    const ctx = p.ctx, x = p.sx(dx), y = p.sy(dy), a = (-pan * Math.PI) / 180, s = 9;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(a);
    ctx.beginPath();
    ctx.moveTo(s * 1.25, 0); ctx.lineTo(-s * 0.8, s * 0.75); ctx.lineTo(-s * 0.4, 0); ctx.lineTo(-s * 0.8, -s * 0.75);
    ctx.closePath();
    ctx.fillStyle = "#0b2545";
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.restore();
  }

  // camera angle, lean and P(nobody in trouble yet) go in the panel header
  function drawHud(p, A, B, a) {
    const dep = A.dep + (B.dep - A.dep) * a;
    const lean = Math.hypot(A.att[0], A.att[1]);
    const txt = `· ${dep > 89 ? "camera straight down" : `camera ${dep.toFixed(0)}° down`} · lean ${lean.toFixed(0)}° · ` +
      `P(nobody in trouble yet) ${A.p0.toFixed(2)}`;
    setText(p.hud, txt, txt);
  }

  // belief color scale in the left margin (only when there's room)
  function drawColorbar(p) {
    const ctx = p.ctx, [bx, by] = p.box;
    if (bx < 90) return;
    const x = bx / 2 - 6, y0 = by + 34, hgt = Math.min(140, p.box[3] * 0.45);
    for (let n = 0; n < hgt; n++) {
      const v = Math.round(255 - (254 * n) / hgt) * 4;
      ctx.fillStyle = `rgba(${LUT[v]},${LUT[v + 1]},${LUT[v + 2]},${LUT[v + 3] / 255})`;
      ctx.fillRect(x, y0 + n, 12, 1.5);
    }
    ctx.strokeStyle = "#dce3ea";
    ctx.strokeRect(x, y0, 12, hgt);
    ctx.font = "11px -apple-system, Segoe UI, sans-serif";
    ctx.fillStyle = "#5c6b7a";
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText("belief", x + 6, y0 - 14);
    ctx.fillText("likely", x + 6, y0 - 2);
    ctx.textBaseline = "top";
    ctx.fillText("unlikely", x + 6, y0 + hgt + 3);
    ctx.textAlign = "left";
  }

  function drawSun(p) {
    if (!S.data) return;
    const ctx = p.ctx, [bx, by, bw] = p.box, prm = S.data.scene.params;
    const az = (prm.sun_az * Math.PI) / 180;
    const margin = p.w - (bx + bw), inMargin = margin >= 100;
    const ux = Math.cos(az), uy = -Math.sin(az);     // screen y points down
    const cx = inMargin ? bx + bw + margin / 2 : bx + bw - 62, cy = by + (uy > 0.3 ? 64 : 44);
    if (!inMargin) {
      ctx.fillStyle = "rgba(255,255,255,0.82)";
      ctx.fillRect(cx - 56, cy - 38, 112, 82);
    }
    ctx.strokeStyle = "#c98a00";
    ctx.fillStyle = "#c98a00";
    ctx.lineWidth = 2;
    const tipx = cx + ux * 20, tipy = cy + uy * 20;
    ctx.beginPath(); ctx.moveTo(cx - ux * 14, cy - uy * 14); ctx.lineTo(tipx, tipy); ctx.stroke();
    ctx.beginPath(); ctx.arc(tipx + ux * 6, tipy + uy * 6, 6, 0, 2 * Math.PI); ctx.fill();
    ctx.font = "11px -apple-system, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillStyle = "#1b2430";
    const ly = uy > 0.3 ? cy - 58 : cy + 28;           // keep the label off the sun when it points down
    ctx.fillText("to the sun", cx, ly);
    ctx.fillText(`${prm.sun_el}° up`, cx, ly + 14);
    ctx.textAlign = "left";
  }

  // ------------------------------------------------------------------ UI text
  function setText(el, key, html) {
    if (el._k !== key) { el.innerHTML = html; el._k = key; }
  }
  const fmt = (x) => (Math.round(x * 10) / 10).toFixed(1);

  function updateUI() {
    const d = S.data;
    const t = S.t;
    $("scrub").value = t;
    setText($("tlabel"), Math.floor(t) + "/" + S.t1, `${Math.floor(t)} / ${Math.round(S.t1)} s`);
    $("play-btn").textContent = S.playing ? "Pause" : "Play";
    if (!d) return;
    const onset = d.runs[0].onset;
    const sub = t < onset
      ? `<span class="sub">· nobody in trouble yet</span>`
      : `<span class="alert">· swimmer in distress for ${Math.floor(t - onset)} s</span>`;
    setText($("clock"), Math.floor(t) + (t < onset ? "a" : "b"), `t = ${Math.floor(t)} s ${sub}`);

    let done = 0;
    panels.forEach((p, n) => {
      const r = p.run;
      if (!r) return;
      const fa = r.events.filter((e) => !e.ok && e.t <= t + 1e-6).length;
      setText(p.fa, "fa" + fa, fa ? `· ${fa} false alarm${fa > 1 ? "s" : ""}` : "");
      let cls = "", txt;
      if (t >= r.t_end - 1e-6) {
        done++;
        if (r.success) { cls = "found"; txt = `found ${fmt(r.ttd)} s after onset`; }
        else { cls = "miss"; txt = `not found in ${d.scene.t_limit} s`; }
      } else {
        txt = t < onset ? "patrolling" : "searching…";
      }
      if (p.status._k !== txt) { p.status.textContent = txt; p.status.className = "status " + cls; p.status._k = txt; }
      const c = cards[n];
      const vcls = t >= r.t_end - 1e-6 ? (r.success ? "found" : "miss") : "";
      const v = t >= r.t_end - 1e-6 ? (r.success ? `${fmt(r.ttd)} s` : "not found") : "…";
      setText(c, v + fa, `<b>${NAMES[r.method]}</b><span class="v ${vcls}">${v}</span> <small>${fa} false alarm${fa === 1 ? "" : "s"}</small>`);
    });

    const st = d.scene.study;
    let html;
    if (done < panels.length) {
      html = "Same swimmers, wind and onset time for all four drones. Time to detect counts from the onset of distress.";
    } else if (st) {
      const m = st.mean;
      html = `One mission is luck. Mean over 100 missions in these conditions: <b>planner ${fmt(m.planner)} s</b>, ` +
        `no glare model ${fmt(m.planner_noglare)} s, lawnmower ${fmt(m.lawnmower)} s, hover ${fmt(m.hover)} s (misses = 240 s).`;
    } else {
      html = "One mission is luck. These exact conditions weren't in the 100-mission study; see the Results tab for the ones that were.";
    }
    setText($("summary"), html, `<span>${html}</span>`);
  }

  // ------------------------------------------------------------------ controls
  function readControls() {
    return {
      seed: Math.max(0, Math.min(999999, parseInt($("in-seed").value, 10) || 0)),
      el: +$("in-el").value, az: +$("in-az").value, wind: +$("in-wind").value, hs: +(+$("in-hs").value).toFixed(1),
    };
  }

  function setControls(q) {
    $("in-seed").value = q.seed; $("in-el").value = q.el; $("in-az").value = q.az;
    $("in-wind").value = q.wind; $("in-hs").value = q.hs;
    syncOutputs();
  }

  function syncOutputs() {
    const q = readControls();
    $("out-el").textContent = q.el + "°";
    $("out-wind").textContent = q.wind + " m/s";
    $("out-hs").textContent = q.hs.toFixed(1) + " m";
    document.querySelectorAll("[data-preset]").forEach((b) => {
      const pr = PRESETS[b.dataset.preset];
      b.classList.toggle("on", Object.keys(pr).every((k) => Math.abs(pr[k] - q[k]) < 1e-6));
    });
  }

  function setBusy(on, msg) {
    S.busy = on;
    $("run-btn").disabled = on;
    $("run-btn").textContent = on ? "Running the simulator…" : "Run mission";
    panels.forEach((p) => {
      p.overlay.style.display = on || msg ? "flex" : "none";
      p.overlay.textContent = msg || "Running the Python simulator…";
    });
  }

  async function runMission(autoplay) {
    if (S.busy) return;
    const q = readControls();
    S.playing = false;
    setBusy(true);
    try {
      const url = `/api/run?seed=${q.seed}&sun_el=${q.el}&sun_az=${q.az}&wind=${q.wind}&hs=${q.hs}`;
      const res = await fetch(url);
      const js = await res.json();
      if (!res.ok || js.error) throw new Error(js.error || res.statusText);
      load(js);
      setBusy(false);
      $("run-note").textContent =
        `Simulated all four missions in ${js.seconds.toFixed(1)} s with the Python code in sim/ (seed ${q.seed}). ` +
        `Same swimmers, wind and onset for every drone.`;
      S.playing = !!autoplay;
    } catch (e) {
      setBusy(false, `Could not run the simulator (${e.message}). Is web/server.py running?`);
    }
  }

  function load(js) {
    const byMethod = {};
    js.runs.forEach((r) => (byMethod[r.method] = r));
    js.runs.sort((a, b) => ORDER.indexOf(a.method) - ORDER.indexOf(b.method));
    S.data = js;
    S.sun = Phys.sunVec(js.scene.params.sun_el, js.scene.params.sun_az);
    S.t1 = Math.ceil(Math.max(...js.runs.map((r) => r.t_end)) + 2);
    S.t = 0;
    $("scrub").max = S.t1;
    panels.forEach((p) => { p.run = byMethod[p.method]; p.bIdx = -1; });
    cards.forEach((c) => (c._k = null));
    S.dirty = true;
  }

  function seek(t) {
    S.t = Math.max(0, Math.min(S.t1, t));
    S.dirty = true;
  }

  function tick(ts) {
    const dt = S.last ? Math.min(0.1, (ts - S.last) / 1000) : 0;
    S.last = ts;
    if (S.playing && S.data) {
      S.t += dt * S.speed;
      if (S.t >= S.t1) { S.t = S.t1; S.playing = false; }
    }
    // keep redrawing while playing (and for the pulse on the swimmer in distress)
    if (S.dirty || S.playing || (S.data && S.t >= S.data.runs[0].onset)) {
      panels.forEach(draw);
      updateUI();
      S.dirty = false;
    }
    requestAnimationFrame(tick);
  }

  function init() {
    const box = $("panels"), strip = $("results-strip");
    ORDER.forEach((m, i) => {
      const p = makePanel(m, i);
      panels.push(p);
      box.appendChild(p.el);
      const c = document.createElement("div");
      c.className = "rcard";
      c.style.borderLeftColor = COLOR[m];
      c.innerHTML = `<b>${NAMES[m]}</b><span class="v">…</span>`;
      cards.push(c);
      strip.appendChild(c);
    });
    const sum = document.createElement("div");
    sum.id = "summary";
    strip.appendChild(sum);

    document.querySelectorAll("[data-preset]").forEach((b) =>
      b.addEventListener("click", () => { setControls(PRESETS[b.dataset.preset]); runMission(true); }));
    ["in-el", "in-az", "in-wind", "in-hs", "in-seed"].forEach((id) => $(id).addEventListener("input", syncOutputs));
    $("seed-rand").addEventListener("click", () => { $("in-seed").value = Math.floor(Math.random() * 100000); syncOutputs(); });
    $("run-btn").addEventListener("click", () => runMission(true));
    $("play-btn").addEventListener("click", () => {
      if (!S.data) return;
      if (!S.playing && S.t >= S.t1) S.t = 0;
      S.playing = !S.playing;
      S.dirty = true;
    });
    $("restart-btn").addEventListener("click", () => seek(0));
    document.querySelectorAll("[data-speed]").forEach((b) =>
      b.addEventListener("click", () => {
        S.speed = +b.dataset.speed;
        document.querySelectorAll("[data-speed]").forEach((x) => x.classList.toggle("on", x === b));
      }));
    $("scrub").addEventListener("input", (e) => seek(+e.target.value));
    // buttons give focus back to the page so the space bar doesn't click them again
    document.querySelectorAll("#page-demo button").forEach((b) => b.addEventListener("click", () => b.blur()));

    document.addEventListener("keydown", (e) => {
      if (!$("page-demo").classList.contains("on") || e.metaKey || e.ctrlKey || e.altKey) return;
      const tg = e.target;
      if (tg.tagName === "SELECT" || tg.tagName === "TEXTAREA") return;
      if (tg.tagName === "INPUT" && !(tg.type === "range" && tg.id === "scrub")) return;
      if (e.key === " ") {
        e.preventDefault();
        $("play-btn").click();
      } else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        seek(S.t + (e.key === "ArrowRight" ? 5 : -5));
      } else if (e.key === "Escape") {
        setBig(-1);
      }
    });

    syncOutputs();
    runMission(false);                 // the report's showcase mission, ready to play
    requestAnimationFrame(tick);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
