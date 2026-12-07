// Same constants and formulas as sim/params.py and sim/models.py, so the browser can draw the
// glare patch and the currents without asking the server.
// If you change a number in sim/params.py, change it here too.
(function (root) {
  const P = {
    X_MAX: 240, Y_MAX: 160, CELL: 6, ALT: 30,
    SWIM_ZONE: [40, 200, 10, 80], TOWER: [120, -10],
    IMG_W: 1920, IMG_H: 1080, HFOV: (60 * Math.PI) / 180,
    R_MAX: 130, T_EXP: 1 / 200, BLUR_PX0: 2.5, N50: 6, N_SLOPE: 1.5, P_MAX: 0.95,
    GLARE_L0: 1.0, WAVE_C: 0.09, PFA_BASE: 2e-4, PFA_WHITECAP: 0.05, PFA_GLARE: 0.004,
    SIZE_NORMAL: 0.45, FREEBOARD_NORMAL: 0.3, SIZE_DISTRESS: 0.3, FREEBOARD_DISTRESS: 0.15,
    LONGSHORE: 0.1, RIP_X: 150, RIP_W: 12, RIP_V: 0.5, RIP_END: 100, RIP_DECAY: 20,
  };
  P.F_PX = P.IMG_W / 2 / Math.tan(P.HFOV / 2);              // ~1663 px
  P.VFOV = 2 * Math.atan(P.IMG_H / 2 / P.F_PX);             // ~36 deg

  const rad = (d) => (d * Math.PI) / 180;

  function sunVec(elDeg, azDeg) {
    const e = rad(elDeg), a = rad(azDeg);
    return [Math.cos(e) * Math.cos(a), Math.cos(e) * Math.sin(a), Math.sin(e)];
  }

  // Cox & Munk mean square slope
  const slopeVar = (wind) => 0.003 + 0.00512 * wind;

  // glint level G in [0,1] at water point (x, y) seen from camera (cx, cy, cz); s = sunVec(...)
  function glare(x, y, cx, cy, cz, s, wind) {
    let vx = cx - x, vy = cy - y, vz = cz;
    const n = Math.sqrt(vx * vx + vy * vy + vz * vz);
    let hx = vx / n + s[0], hy = vy / n + s[1], hz = vz / n + s[2];
    const hn = Math.sqrt(hx * hx + hy * hy + hz * hz);
    hx /= hn; hy /= hn; hz /= hn;
    const tan2 = (hx * hx + hy * hy) / Math.max(hz * hz, 1e-9);
    const s2 = slopeVar(wind);
    const L = Math.exp(-tan2 / s2) / (s2 * Math.pow(Math.max(hz, 1e-3), 4));
    return 1 - Math.exp(-L / P.GLARE_L0);
  }

  // surface current (m/s): longshore drift plus the rip at RIP_X
  function current(x, y) {
    if (y < 0) return [0, 0];
    const prof = Math.exp(-((x - P.RIP_X) ** 2) / (2 * P.RIP_W ** 2));
    const fade = y < P.RIP_END ? 1 : Math.exp(-(y - P.RIP_END) / P.RIP_DECAY);
    return [P.LONGSHORE, P.RIP_V * prof * fade];
  }

  const pixelsOnTarget = (r, size) => (P.F_PX * size) / Math.max(r, 1e-3);
  const rangeFactor = (r, size) => 1 / (1 + Math.exp(-(pixelsOnTarget(r, size) - P.N50) / P.N_SLOPE));
  const blurPx = (speed, r) => (P.T_EXP * P.F_PX * speed) / Math.max(r, 1e-3);
  const blurFactor = (speed, r) => Math.exp(-((blurPx(speed, r) / P.BLUR_PX0) ** 2));
  const waveVisibility = (dh, alt, hs, freeboard) => Math.exp((-P.WAVE_C * hs * dh) / (freeboard * alt));
  const whitecapFraction = (wind) => 3.84e-6 * Math.pow(wind, 3.41);
  const falseAlarmProb = (G, wind) => P.PFA_BASE + P.PFA_WHITECAP * whitecapFraction(wind) + P.PFA_GLARE * G;
  const specularDistance = (alt, elDeg) => alt / Math.tan(rad(elDeg));

  const api = { P, rad, sunVec, slopeVar, glare, current, pixelsOnTarget, rangeFactor, blurPx, blurFactor,
    waveVisibility, whitecapFraction, falseAlarmProb, specularDistance };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Phys = api;
})(this);
