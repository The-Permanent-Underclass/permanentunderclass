// All moving artwork: Tor v3 inference ring, Adapter-DiLoCo training islands, and striped lettering.
(() => {
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v)), lerp = (a, b, t) => a + (b - a) * t, smooth = t => (t = clamp(t)) * t * (3 - 2 * t);
  const rnd = n => { const v = Math.sin(n * 91.345 + 7.1) * 43758.5453; return v - Math.floor(v); };
  const NAMES = ["bg", "ink", "main", "second", "you", "warn", "scr", "on-main", "on-second", "case", "case2", "glow", "desk", "rule", "trim"];
  const views = [];
  function view(host, make) {
    const canvas = document.createElement("canvas"), x = canvas.getContext("2d"), v = { host, x, w: 0, h: 0, seen: false, dirty: true, c: {} }; host.append(canvas);
    const colors = () => { const s = getComputedStyle(host); for (const n of NAMES) v.c[n] = s.getPropertyValue("--" + n).trim(); v.dirty = true; };
    const fit = () => { v.w = host.clientWidth; v.h = host.clientHeight; if (!v.w || !v.h) return; const d = Math.min(devicePixelRatio || 1, 2); canvas.width = Math.round(v.w * d); canvas.height = Math.round(v.h * d); x.setTransform(d, 0, 0, d, 0, 0); v.layout?.(); v.dirty = true; };
    colors(); make(v); new ResizeObserver(fit).observe(host); fit();
    new IntersectionObserver(e => { v.seen = e[e.length - 1].isIntersecting; v.dirty = true; }).observe(host);
    addEventListener("palette", colors); views.push(v); return v;
  }
  let last = 0;
  const loop = t => { const dt = clamp((t - last) / 1000, 0, .05); last = t; for (const v of views) if (v.seen && v.w && v.h && (v.moving?.() || v.dirty)) { v.dirty = false; v.x.clearRect(0, 0, v.w, v.h); v.draw(t / 1000, dt); } requestAnimationFrame(loop); };

  /** n rows inside a box. f(px, py) from 0 to 1 sets the thickness at each point. */
  function rows(x, X, Y, W, H, n, f, step = 4, k = null) {
    const p = H / n, m = Math.max(1, Math.ceil(W / step)), d = W / m, half = new Float32Array(m + 1); x.beginPath();
    for (let r = 0; r < n; r++) {
      const cy = Y + (r + .5) * p, g = k ? k(r) : 1; if (g <= .01) continue;
      for (let i = 0; i <= m; i++) half[i] = clamp(f(X + i * d, cy)) * p * .5 * g;
      x.moveTo(X, cy - half[0]); for (let i = 1; i <= m; i++) x.lineTo(X + i * d, cy - half[i]); for (let i = m; i >= 0; i--) x.lineTo(X + i * d, cy + half[i]); x.closePath();
    }
    x.fill();
  }
  const rr = (x, X, Y, W, H, r) => { x.beginPath(); x.roundRect(X, Y, W, H, Math.max(0, Math.min(r, W / 2, H / 2))); x.fill(); };
  /** Lettering as a soft brightness map, so the rows swell into it. */
  function letters(str, W, H, size, weight = 600, spacing = 0) {
    const c = document.createElement("canvas"); c.width = W; c.height = H; const x = c.getContext("2d", { willReadFrequently: true });
    x.fillStyle = "#fff"; x.textBaseline = "alphabetic"; x.textAlign = "center"; x.font = `${weight} ${size}px "IBM Plex Sans",Arial`; if (spacing && "letterSpacing" in x) x.letterSpacing = spacing + "px";
    const L = [].concat(str); L.forEach((s, i) => { const m = x.measureText(L.length > 1 ? "Ad" : s); x.fillText(s, W / 2 + spacing / 2, H * (i + .5) / L.length + (m.actualBoundingBoxAscent - (L.length > 1 ? 0 : m.actualBoundingBoxDescent)) / 2); });
    const src = x.getImageData(0, 0, W, H).data, a = new Float32Array(W * H), b = 2;
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { let s = 0; for (let q = -b; q <= b; q++) s += src[(j * W + clamp(i + q, 0, W - 1)) * 4 + 3]; a[j * W + i] = s / (255 * (2 * b + 1)); }
    return (u, v) => u < 0 || v < 0 || u >= 1 || v >= 1 ? 0 : a[Math.floor(v * H) * W + Math.floor(u * W)];
  }
  const fonts = Promise.all([document.fonts.load('600 40px "IBM Plex Sans"', "AI"), document.fonts.load('300 40px "IBM Plex Sans"', "AI")]).catch(() => {});

  // ---------- Screens: 5x7 dot font.
  const DOTS = { "?": "0201510906", ".": "0060600000", "-": "0808080808", "=": "1414141414", A: "7E1111117E", B: "7F49494936", C: "3E41414122", D: "7F4141221C", E: "7F49494941", F: "7F09090901", G: "3E4149497A", H: "7F0808087F", I: "00417F4100", K: "7F08142241", L: "7F40404040", M: "7F020C027F", N: "7F0408107F", O: "3E4141413E", P: "7F09090906", R: "7F09192946", S: "4649494931", T: "01017F0101", U: "3F4040403F", V: "1F2040201F", W: "3F4038403F", X: "6314081463", Y: "0708700807", 0: "3E5149453E", 1: "00427F4000", 2: "4261514946", 3: "2141454B31", 4: "1814127F10", 5: "2745454539", 6: "3C4A494930", 7: "0171090503", 8: "3649494936", 9: "064949291E", "%": "2313086462", "/": "2010080402" };
  const COLS = Object.fromEntries(Object.entries(DOTS).map(([k, v]) => [k, v.match(/../g).map(h => parseInt(h, 16))]));
  function dots(x, str, X, Y, d) { x.beginPath(); for (let i = 0; i < str.length; i++) { const g = COLS[str[i]]; if (g) for (let a = 0; a < 5; a++) for (let b = 0; b < 7; b++) if (g[a] >> b & 1) x.rect(X + (i * 6 + a) * d, Y + b * d, d * 1.04, d * .84); } x.fill(); }
  const span = (t, a, b) => smooth((t - a) / (b - a));
  const beat = (hz, i = 0) => calm || (performance.now() / 1000 * hz + i * .37) % 1 < .55;

  // ---------- Retro early-eighties hardware shapes. 0: desktop, 1: suitcase portable, 2: terminal.
  const LIFT = [.36, .23, .27];
  function seat(kind, mx, y, nw, mode) { const sw = kind === 1 ? nw * .74 : nw, sh = sw * .66; return [kind === 1 ? mx - sw * .71 : mx - sw / 2, mode === "foot" ? y - sw * LIFT[kind] - sh : mode === "top" ? y + sw * .085 : y - nw * .33 + (nw - sw) * .33, sw]; }
  function keys(x, X, Y, W, H, col, n) { x.fillStyle = col; const d = W / n; for (let r = 0; r < 2; r++) for (let i = 0; i < n; i++) x.fillRect(X + (i + .16) * d, Y + H * (.16 + r * .4), d * .68, H * .28); }
  function machine(x, c, sx, sy, sw, o) {
    const sh = sw * .66, mid = sx + sw / 2, fine = sw > 44, trim = o.body === c.case ? c.case2 : c.trim; x.globalAlpha = o.al; let y = sy + sh;
    if (o.kind === 1) {
      x.fillStyle = o.body; rr(x, sx - sw * .1, sy - sw * .085, sw * 1.62, sh + sw * .205, sw * .05); y += sw * .125; x.fillStyle = trim; rr(x, sx - sw * .06, y, sw * 1.54, sw * .105, sw * .02); if (fine) keys(x, sx, y, sw * 1.42, sw * .1, c.scr, 14);
      for (let i = 0; i < 2; i++) { const Y = sy + sh * (.02 + i * .5); x.fillStyle = c.scr; x.fillRect(sx + sw * 1.1, Y, sw * .33, sh * .4); if (fine) { x.fillStyle = trim; x.fillRect(sx + sw * 1.13, Y + sh * .18, sw * .27, sh * .035); x.fillRect(sx + sw * 1.23, Y + sh * .12, sw * .07, sh * .16); if (o.busy && beat(5, i)) { x.fillStyle = c.warn; x.fillRect(sx + sw * 1.13, Y + sh * .31, sw * .045, sh * .045); } } }
    } else {
      const a = sw * (o.kind === 2 ? .085 : .1), chin = sw * (o.kind === 2 ? .095 : .125);
      if (o.stand) {
        y += chin; x.fillStyle = trim;
        if (o.kind === 2) { x.fillRect(mid - sw * .2, y - 1, sw * .4, sw * .05 + 1); y += sw * .045; x.fillStyle = o.body; x.beginPath(); x.moveTo(mid - sw * .5, y); x.lineTo(mid + sw * .5, y); x.lineTo(mid + sw * .62, y + sw * .13); x.lineTo(mid - sw * .62, y + sw * .13); x.fill(); if (fine) keys(x, mid - sw * .48, y + sw * .01, sw * .96, sw * .11, c.scr, 12); }
        else {
          x.fillRect(mid - sw * .4, y - 1, sw * .8, sw * .035 + 1); y += sw * .035; x.fillStyle = o.body; rr(x, mid - sw * .66, y, sw * 1.32, sw * .2, sw * .02);
          for (let i = 0; i < 2; i++) { const X = mid + sw * (.0 + i * .32); x.fillStyle = c.scr; x.fillRect(X, y + sw * .035, sw * .29, sw * .13); if (fine) { x.fillStyle = trim; x.fillRect(X + sw * .025, y + sw * .092, sw * .24, sw * .016); x.fillRect(X + sw * .115, y + sw * .07, sw * .06, sw * .06); if (o.busy && beat(5, i)) { x.fillStyle = c.warn; x.fillRect(X + sw * .025, y + sw * .125, sw * .035, sw * .022); } } }
          if (fine) { x.fillStyle = trim; for (let i = 0; i < 5; i++) x.fillRect(mid - sw * .6, y + sw * (.04 + i * .027), sw * .42, sw * .011); }
          if (o.mine) { y += sw * .225; x.fillStyle = o.body; rr(x, mid - sw * .56, y, sw * 1.12, sw * .1, sw * .015); if (fine) { keys(x, mid - sw * .53, y + sw * .004, sw * 1.06, sw * .092, c.scr, 18); if (o.tap >= 0) { const K = Math.floor(rnd(o.tap + 3) * 36), e = sw * 1.06 / 18; x.fillStyle = c.bg; x.fillRect(mid - sw * .53 + (K % 18) * e, y + sw * (.004 + .092 * (.1 + .4 * (K > 17))), e, sw * .092 * .4); } } }
        }
      }
      x.fillStyle = o.body; rr(x, sx - a, sy - sw * .085, sw + 2 * a, sh + sw * .085 + chin, sw * (o.kind === 2 ? .1 : .045));
      if (fine) { const Y = sy + sh + chin * .56; x.fillStyle = c.scr; for (let i = 0; i < 4; i++) x.fillRect(sx + sw * .02, Y - sw * .024 + i * sw * .015, sw * .1, sw * .008); x.beginPath(); x.arc(sx + sw * .86, Y, sw * .02, 0, 7); x.arc(sx + sw * .95, Y, sw * .02, 0, 7); x.fill(); }
    }
    x.fillStyle = trim; rr(x, sx - sw * .035, sy - sw * .035, sw * 1.07, sh + sw * .07, sw * .075); x.fillStyle = c.scr; rr(x, sx, sy, sw, sh, sw * .055);
  }
  function glass(x, c, sx, sy, sw, al, paint) {
    const sh = sw * .66; x.save(); x.beginPath(); x.roundRect(sx, sy, sw, sh, sw * .055); x.clip(); x.globalAlpha = al; paint(sh);
    if (sw > 56) { x.globalAlpha = al * .2; x.fillStyle = c.scr; const d = sw > 150 ? 4 : 3; for (let y = sy; y < sy + sh; y += d) x.fillRect(sx, y, sw, d * .4); } x.restore(); x.globalAlpha = 1;
  }
  function desk(x, c, mx, my, yw, o, paint) {
    const sx = mx - yw / 2, sy = my - yw * .33, typing = o.near && o.typed > 0 && o.typed < 1; machine(x, c, sx, sy, yw, { kind: 0, body: o.mine === false ? c.case2 : c.case, al: o.al, stand: o.stand, mine: true, busy: o.busy, tap: typing ? Math.floor(o.typed * o.title.length) : -1 });
    glass(x, c, sx, sy, yw, o.al, sh => {
      if (o.on < 1) { x.translate(0, sy + sh / 2); x.scale(1, Math.max(.012, o.on)); x.translate(0, -sy - sh / 2); x.fillStyle = c.case; x.globalAlpha = o.al * (1 - o.on) ** .5; x.fillRect(sx + yw * .04, sy, yw * .92, sh); x.globalAlpha = o.al * o.on; }
      const pad = yw * .06, W = yw - 2 * pad, d = W / 120, text = o.near && d >= .75, X = sx + pad, Y = sy + pad + (text ? d * 16 : sh * .16); x.fillStyle = c.case2;
      if (text) { const n = Math.round(o.title.length * o.typed); x.fillRect(sx, sy, yw, pad * 1.55 + d * 7); x.fillStyle = c.scr; dots(x, o.title.slice(0, n), X, sy + pad, d); if (o.typed < 1) x.fillRect(X + n * 6 * d, sy + pad, d * 5, d * 7); else if (o.note) dots(x, o.note, X + W - (o.note.length * 6 - 1) * d, sy + pad, d); }
      else x.fillRect(X, sy + pad, W * .6 * o.typed, sh * .08);
      if (o.typed >= 1) paint({ X, Y, W, H: sy + sh - pad - Y, d, text });
    });
  }
  const place = (tall, { X, Y, k, fu, fv = 1 }) => (a, b) => tall ? [X + fv * a * k, Y + fu * b * k] : [X + fu * a * k, Y + fv * b * k];
  const tick = (x, X, Y, d) => { for (const [a, b] of [[0, 3], [1, 4], [2, 5], [3, 4], [4, 3], [5, 2], [6, 1], [7, 0]]) x.fillRect(X + (a - 4) * d, Y + (b - 3.4) * d, d * 1.03, d * 1.9); };
  const cross = (x, c, X, Y, r) => { x.strokeStyle = c.warn; x.lineWidth = r * .42; x.beginPath(); x.moveTo(X - r, Y - r); x.lineTo(X + r, Y + r); x.moveTo(X + r, Y - r); x.lineTo(X - r, Y + r); x.stroke(); };
  const reach = pts => pts.slice(1).reduce((a, p, i) => a + Math.hypot(p[0] - pts[i][0], p[1] - pts[i][1]), 0);
  function along(pts, u) { let left = reach(pts) * clamp(u); for (let i = 1; i < pts.length; i++) { const a = pts[i - 1], b = pts[i], l = Math.hypot(b[0] - a[0], b[1] - a[1]); if (left <= l || i === pts.length - 1) { const q = l ? clamp(left / l) : 1; return [lerp(a[0], b[0], q), lerp(a[1], b[1], q)]; } left -= l; } }
  function poly(x, pts, r) {
    x.beginPath(); x.moveTo(...pts[0]);
    for (let i = 1; i < pts.length - 1; i++) x.arcTo(...pts[i], ...pts[i + 1], r);
    x.lineTo(...pts[pts.length - 1]); x.stroke();
  }

  // ---------- Scene 0: Tor v3 Contiguous Pipeline Ring + Client Speculative Draft + Async Session Shadow + Warm-NVMe Standby Failover.
  const ASK = "WHY IS THE SKY BLUE?", BURSTS = [["AIR", "SCATTERS"], ["BLUE", "LIGHT"], ["MORE", "THAN"], ["RED."]], ROUNDS_INF = BURSTS.length, DROP = 2;
  const GO = 2.6, RLEN = 3.2, LATE = 1.25, HOLD = 3.2;
  const infStarts = fail => BURSTS.reduce((a, _, n) => [...a, a[n] + (n === 0 ? 1.2 : 1) * (RLEN + (n === fail ? LATE : 0))], [GO]);
  const INF_LEN = infStarts(DROP)[ROUNDS_INF] + HOLD;

  function infMoment(t, fail = DROP) {
    const s = { on: span(t, .02, .3) * (1 - span(t, INF_LEN - .45, INF_LEN - .05)), typed: clamp((t - .3) / .75), draft: clamp((t - 1.05) / .45), gate: span(t, 1.5, 1.85), open: span(t, 2.25, 2.6), fade: 1 - span(t, INF_LEN - .65, INF_LEN - .1), words: 0, round: -1, hop: -1, p: 0, shadow: 0, shadowOk: 0, off: 0, swap: 0, kvRestore: 0 };
    if (t < GO) return s;
    const starts = infStarts(fail); let n = 0; while (n < ROUNDS_INF - 1 && t >= starts[n + 1]) n++;
    s.round = n; const scale = n === 0 ? 1.2 : 1, lt = (t - starts[n]) / scale, failing = n === fail, swapped = fail >= 0 && n > fail;
    let baseWords = 0; for (let i = 0; i < n; i++) baseWords += BURSTS[i].length;
    if (failing) {
      // Hops 0->1->2, then S2 drops at lt=1.45, warm-NVMe standby restores C=64 KV snapshot and resumes 2->3->client
      s.off = span(lt, 1.3, 1.55); s.kvRestore = span(lt, 1.55, 2.25); s.swap = lt > 1.8 ? 1 : 0;
      const u = lt < 1.35 ? lt / 1.35 * .5 : lt < 2.25 ? .5 : .5 + clamp((lt - 2.25) / 1.85) * .5;
      s.p = u; s.hop = Math.min(4, Math.floor(u * 5));
      s.shadow = span(lt, 2.55, 3.05); s.shadowOk = span(lt, 3.15, 3.6);
      s.words = baseWords + (lt > 4.0 ? BURSTS[n].length : 0);
    } else {
      if (swapped) { s.off = 1; s.swap = 1; }
      const u = clamp(lt / 2.65); s.p = u; s.hop = Math.min(4, Math.floor(u * 5));
      s.shadow = span(lt, 1.15, 1.75); s.shadowOk = span(lt, 1.85, 2.35);
      s.words = baseWords + (lt > 2.6 ? BURSTS[n].length : 0);
    }
    return s;
  }

  function planInf(W, H) {
    const tall = W / H < (W < 560 ? 1.5 : 1.25), g = { tall };
    if (tall) {
      const Yw = Math.min(W * .5, H * .32), pad = Math.max(12, H * .03);
      g.Yw = Yw; g.Yh = Yw * .66; g.uy = pad + Yw * .42; g.vy = 0;
      g.nw = Math.min(W * .165, H * .115); g.p = Math.max(4, g.nw * .12);
      const y1 = g.uy + g.Yh * .92, y2 = H - pad - g.nw * .82, rx = W * .27;
      g.stages = [[-rx, y1], [rx, y1], [rx, lerp(y1, y2, .56)], [-rx, lerp(y1, y2, .56)]];
      g.standby = [rx, y2]; g.shadow = [-rx, y2];
      g.clientOut = [0, g.uy + g.Yh * .54]; g.gateAt = [0, lerp(g.clientOut[1], y1, .52)];
      g.V = W; g.step = 2 * H; g.edge = 0;
    } else {
      const m = Math.max(22, (W - 1440) / 2), I = W - 2 * m;
      g.nw = Math.min(I * .09, H * .22); g.Yw = Math.min(I * .23, H * .72); g.Yh = g.Yw * .66;
      g.uy = m + g.Yw * .66; g.vy = -g.Yw * .16; g.p = Math.max(4.5, g.nw * .12);
      const xA = g.uy + g.Yw * .86, xB = W - m - g.nw * 2.15, topY = -H * .25, botY = H * .22;
      g.stages = [[lerp(xA, xB, .18), topY], [lerp(xA, xB, .82), topY], [lerp(xA, xB, .82), botY], [lerp(xA, xB, .18), botY]];
      g.standby = [W - m - g.nw * .68, botY]; g.shadow = [W - m - g.nw * .68, topY];
      g.clientOut = [g.uy + g.Yw * .58, g.vy]; g.gateAt = [lerp(g.clientOut[0], g.stages[0][0], .48), topY];
      g.V = H * 1.02; g.step = 2 * (W - m) + g.nw * .3; g.edge = m;
    }
    return g;
  }

  function drawInf(x, c, g, s, at, al, near) {
    const to = place(g.tall, at), { k } = at, nw = g.nw * k, on = al * s.fade, R = g.p * k * 1.8;
    const cPt = to(...g.clientOut), st = g.stages.map(p => to(...p)), sb = to(...g.standby), sh = to(...g.shadow);
    const active2 = s.swap ? sb : st[2];
    const ringPts = [cPt, st[0], st[1], active2, st[3], cPt];

    // Tor v3 ring tracks
    x.lineCap = "round"; x.lineJoin = "round"; x.lineWidth = g.p * k;
    x.strokeStyle = c.case2; x.globalAlpha = on * .35;
    poly(x, ringPts, R);

    // Standby KV mirror dashed link (C=64 snapshots)
    x.save(); x.setLineDash([g.p * k * .9, g.p * k * .9]); x.lineWidth = g.p * k * .55;
    x.strokeStyle = s.kvRestore > 0 && s.kvRestore < 1 ? c.case : c.you; x.globalAlpha = on * (s.kvRestore > 0 ? .95 : .45);
    x.beginPath(); x.moveTo(...st[2]); x.lineTo(...sb); x.stroke();
    // Async Session Shadow C2 tap on stage 1
    x.strokeStyle = s.shadow > 0 ? c.case : c.case2; x.globalAlpha = on * (s.shadow > 0 ? .95 : .4);
    x.beginPath(); x.moveTo(...st[1]); x.lineTo(...sh); x.stroke();
    x.restore();

    // Active INT8_B32 hidden-state burst traveling sequentially around the ring
    if (s.round >= 0 && s.p > 0 && s.p < 1) {
      const segs = [[cPt, st[0]], [st[0], st[1]], [st[1], active2], [active2, st[3]], [st[3], cPt]];
      const idx = Math.min(4, Math.floor(s.p * 5)), frac = (s.p * 5) - idx;
      const [A, B] = segs[idx], px = lerp(A[0], B[0], frac), py = lerp(A[1], B[1], frac);
      x.strokeStyle = c.case; x.lineWidth = g.p * k * 1.15; x.globalAlpha = on;
      x.beginPath(); x.moveTo(...A); x.lineTo(px, py); x.stroke();
      const bs = nw * .24; x.fillStyle = c.case; x.fillRect(px - bs / 2, py - bs / 2, bs, bs);
      x.fillStyle = c.you; x.fillRect(px - bs * .24, py - bs * .24, bs * .48, bs * .48);
    }

    // Onion-DHT / CalibTable gate at route start
    if (s.gate > 0 && s.open < 1) {
      const [gx, gy] = to(...g.gateAt), gh = nw * .52 * s.gate, gw = g.p * k * .95;
      x.globalAlpha = on * (1 - s.open); x.fillStyle = c.warn;
      x.fillRect(gx - gw / 2, gy - gh, gw, gh * 2);
    }

    // Stage nodes S0..S3
    const labels = ["S0", "S1", "S2", "S3"], kinds = [0, 1, 2, 0];
    st.forEach(([mx, my], i) => {
      const dead = i === 2 && s.off > .05, keep = al * (dead ? lerp(1, .35, s.off) : 1), busy = s.round >= 0 && s.hop === i + 1 && !dead;
      const [sx, sy, sw] = seat(kinds[i], mx, my, nw, "mid");
      machine(x, c, sx, sy, sw, { kind: kinds[i], body: i % 2 ? c.case2 : c.case, al: keep, stand: true, busy });
      glass(x, c, sx, sy, sw, keep, shh => {
        if (dead && s.off > .45) { x.globalAlpha = al; cross(x, c, sx + sw / 2, sy + shh / 2, sw * .14); return; }
        const d = sw * .065;
        x.fillStyle = busy ? c.case : c.case2;
        if (sw > 42) dots(x, labels[i], sx + sw * .14, sy + shh * .18, d);
        for (let r = 0; r < 3; r++) {
          const w = sw * .72 * (busy ? clamp(.35 + .65 * rnd(i * 7 + r + Math.floor(s.p * 12))) : .45);
          x.fillStyle = busy ? c.case : c.trim; x.fillRect(sx + sw * .14, sy + shh * (.46 + r * .15), w, shh * .09);
        }
      });
    });

    // Warm-NVMe Standby node
    {
      const [mx, my] = sb, [sx, sy, sw] = seat(1, mx, my, nw * .94, "mid"), active = s.swap > 0 || s.kvRestore > 0;
      machine(x, c, sx, sy, sw, { kind: 1, body: active ? c.case : c.case2, al, stand: true, busy: s.kvRestore > 0 && s.kvRestore < 1 });
      glass(x, c, sx, sy, sw, al, shh => {
        const d = sw * .06;
        if (s.kvRestore > 0 && s.kvRestore < 1) {
          x.fillStyle = c.case; if (sw > 42) dots(x, "KV", sx + sw * .14, sy + shh * .2, d);
          x.fillRect(sx + sw * .14, sy + shh * .55, sw * .72 * s.kvRestore, shh * .16);
        } else if (s.swap) {
          x.fillStyle = c.case; if (sw > 42) dots(x, "S2", sx + sw * .14, sy + shh * .18, d);
          x.fillStyle = c.case2; for (let r = 0; r < 3; r++) x.fillRect(sx + sw * .14, sy + shh * (.48 + r * .14), sw * .66, shh * .08);
        } else if (beat(1, 5)) {
          x.fillStyle = c.case2; if (sw > 42) dots(x, "SB", sx + sw * .14, sy + shh * .2, d);
        }
      });
    }

    // Async Session Shadow verifier (k=1)
    {
      const [mx, my] = sh, [sx, sy, sw] = seat(2, mx, my, nw * .9, "mid");
      machine(x, c, sx, sy, sw, { kind: 2, body: c.case2, al, stand: true, busy: s.shadow > 0 && s.shadowOk < 1 });
      glass(x, c, sx, sy, sw, al, shh => {
        if (s.shadowOk > .15) {
          x.globalAlpha = al * s.shadowOk; x.fillStyle = c.case; x.fillRect(sx, sy, sw, shh);
          x.fillStyle = c.scr; tick(x, sx + sw / 2, sy + shh / 2, sw * .065);
        } else if (sw > 42) {
          x.fillStyle = c.case2; dots(x, "JL", sx + sw * .18, sy + shh * .25, sw * .065);
          if (s.shadow > 0) { x.fillStyle = c.case; x.fillRect(sx + sw * .14, sy + shh * .62, sw * .72 * s.shadow, shh * .12); }
        }
      });
    }

    // Client machine (local tokenizer + embed + lm_head + speculative draft)
    const flat = BURSTS.flat();
    desk(x, c, ...to(g.uy, g.vy), g.Yw * k, { title: ASK, note: s.round >= 0 ? "K* DRAFT" : "", on: s.on, typed: s.typed, near, al, mine: at.mine, stand: !g.tall, busy: s.round >= 0 && s.p < .98 }, ({ X, Y, W, d, text }) => {
      const e = d * 1.25; let cx = X, cy = Y; x.fillStyle = c.case;
      flat.slice(0, s.words).forEach(w => { const n = w.length * 6 * e; if (cx > X && cx + n - e > X + W) { cx = X; cy += e * 11; } text ? dots(x, w, cx, cy, e) : x.fillRect(cx, cy, n - e * 2, e * 6); cx += n + 6 * e; });
      if (text && s.words < flat.length) {
        if (cx + 5 * e > X + W) { cx = X; cy += e * 11; }
        x.fillStyle = c.case2; x.fillRect(cx, cy, e * 5, e * 7);
      }
    });
  }

  // ---------- Scene 1: Adapter-DiLoCo (K=4 Islands + LoRA r=16 Ring All-Reduce + Byzantine Filter + BLAKE3 DAG).
  const T_ROUNDS = 5, T0 = 1.3, T_STEP = 3.8, BYZ_ROUND = 2;
  const tStarts = Array.from({ length: T_ROUNDS + 1 }, (_, n) => T0 + n * T_STEP);
  const TRN_LEN = tStarts[T_ROUNDS] + 3.0;
  const LOSS = [1.0, .78, .62, .47, .35, .26];

  function planTrn(W, H, g) {
    const { tall } = g, isl = [];
    let nw, yw, cx, cy;
    if (tall) {
      yw = Math.min(W * .58, H * .33); nw = Math.min(W * .18, H * .105); cx = 0; cy = H * .5;
      const dx = W * .29, dy = Math.max(yw * .62, H * .29);
      [[-dx, cy - dy], [dx, cy - dy], [dx, cy + dy], [-dx, cy + dy]].forEach((p, i) => isl.push({ kind: [0, 1, 2, 0][i], at: p }));
    } else {
      const m = Math.max(22, (W - 1440) / 2), I = W - 2 * m;
      nw = Math.min(I * .095, H * .22); yw = Math.min(I * .27, H * .6); cx = W / 2; cy = -yw * .12;
      const dx = Math.min(I * .37, yw * 1.45), dy = Math.min(H * .29, nw * 1.35);
      [[cx - dx, -dy], [cx + dx, -dy], [cx + dx, dy], [cx - dx, dy]].forEach((p, i) => isl.push({ kind: [0, 1, 2, 0][i], at: p }));
    }
    return { tall, nw, yw, cx, cy, isl, p: Math.max(4, nw * .12), deep: tall ? 0 : H * .95 };
  }

  function drawTrn(x, c, G, t, at, al, near) {
    const to = place(G.tall, at), { k } = at, nw = G.nw * k, fade = 1 - span(t, TRN_LEN - .65, TRN_LEN - .1), on = al * fade;
    let n = 0; while (n < T_ROUNDS - 1 && t >= tStarts[n + 1]) n++;
    const r = t < T0 ? -1 : (t - tStarts[n]) / T_STEP;
    const inner = clamp((r - .05) / .38), sync = span(r, .44, .68), filter = span(r, .68, .82), commit = span(r, .82, .96);
    const done = n + (commit >= .9 ? 1 : 0), byz = n === BYZ_ROUND;
    const pts = G.isl.map(q => to(...q.at)), center = to(G.cx, G.cy);

    // Ring all-reduce links between the 4 islands
    x.lineWidth = G.p * k; x.lineJoin = "round";
    for (let i = 0; i < 4; i++) {
      const A = pts[i], B = pts[(i + 1) % 4];
      x.strokeStyle = (byz && i === 2 && sync > 0) ? c.warn : c.case2;
      x.globalAlpha = on * (sync > 0 && commit < 1 ? .9 : .36);
      x.beginPath(); x.moveTo(...A); x.lineTo(...B); x.stroke();
    }
    // Spokes into central trimmed-mean / BLAKE3 checkpoint aggregator
    pts.forEach((P, i) => {
      const bad = byz && i === 2;
      x.strokeStyle = bad && filter > 0 ? c.warn : c.case;
      x.globalAlpha = on * (filter > 0 ? (bad ? .85 : .95) : .25);
      x.beginPath(); x.moveTo(...P); x.lineTo(...center); x.stroke();
    });

    // Traveling INT8 LoRA r=16 packets around the ring and into the Byzantine filter
    if (r >= 0 && fade > .5) {
      const bs = nw * .25;
      if (sync > 0 && sync < 1) {
        for (let i = 0; i < 4; i++) {
          const [px, py] = along([pts[i], pts[(i + 1) % 4]], sync);
          x.globalAlpha = on; x.fillStyle = (byz && i === 2) ? c.warn : c.case;
          x.fillRect(px - bs / 2, py - bs / 2, bs, bs);
        }
      }
      if (filter > 0 && commit < 1) {
        for (let i = 0; i < 4; i++) {
          const bad = byz && i === 2;
          const u = bad ? Math.min(.52, filter) : filter;
          const [px, py] = along([pts[i], center], u);
          x.globalAlpha = on; x.fillStyle = bad ? c.warn : c.case;
          x.fillRect(px - bs / 2, py - bs / 2, bs, bs);
          if (bad && filter > .5) cross(x, c, px, py, bs * .9);
        }
      }
    }

    // 4 Adapter-DiLoCo islands
    G.isl.forEach((q, i) => {
      const [mx, my] = pts[i], [sx, sy, sw] = seat(q.kind, mx, my, nw, "mid"), bad = byz && i === 2 && r > .35;
      machine(x, c, sx, sy, sw, { kind: q.kind, body: bad ? c.warn : (i % 2 ? c.case2 : c.case), al, stand: true, busy: inner > 0 && inner < 1 });
      glass(x, c, sx, sy, sw, al, shh => {
        const d = sw * .06;
        if (bad && filter > .4) { x.globalAlpha = al; cross(x, c, sx + sw / 2, sy + shh / 2, sw * .14); return; }
        x.fillStyle = bad ? c.warn : c.case2;
        if (sw > 42) dots(x, "I" + (i + 1), sx + sw * .14, sy + shh * .18, d);
        const bars = 4;
        for (let b = 0; b < bars; b++) {
          const frac = clamp(inner * bars - b);
          x.fillStyle = bad ? c.warn : c.case;
          x.fillRect(sx + sw * .14, sy + shh * (.42 + b * .12), sw * .72 * frac, shh * .08);
        }
      });
    });

    // Central checkpoint / LoRA adapter screen
    desk(x, c, ...center, G.yw * k, { title: "LORA R=16 DILOCO", note: "STEP " + done, on: span(t, .02, .3) * (1 - span(t, TRN_LEN - .45, TRN_LEN - .05)), typed: clamp((t - .3) / .75), near, al, mine: at.mine, stand: !G.tall, busy: filter > 0 && commit < 1 }, ({ X, Y, W, H, d, text }) => {
      // Left: 6x6 adapter block heatmap updating per outer step
      const q = Math.min(W * .44, H * .85), cell = q / 6;
      for (let gy = 0; gy < 6; gy++) for (let gx = 0; gx < 6; gx++) {
        const v = rnd(gx * 13 + gy * 7 + done * 31);
        x.fillStyle = v > .66 ? c.case : v > .33 ? c.case2 : c.you;
        x.fillRect(X + gx * cell, Y + gy * cell, cell - 1, cell - 1);
      }
      // Right: loss bars + BLAKE3 badge
      const A = X + W * .52, w = W * .48, step = w / LOSS.length, low = Y + H * .88, tallH = H * .56;
      LOSS.forEach((v, i) => {
        const live = i <= done, h = live ? Math.max(3, tallH * v) : Math.max(2, tallH * .06);
        x.fillStyle = live ? c.case : c.you; x.fillRect(A + i * step, low - h, step * .72, h);
      });
      if (text) {
        x.fillStyle = byz && filter > .4 && commit < .9 ? c.warn : c.case2;
        dots(x, byz && filter > .4 && commit < .9 ? "BYZ DROP" : "BLAKE3", A, Y + d * 2, d * .9);
      }
    });
  }

  // ---------- Two core workloads only (INV-1: Inference & Training).
  const SCENES = [
    { length: () => INF_LEN, still: () => infStarts(DROP)[2] + 2.8, from: GO + .8, plan: (W, H, g) => g, draw: (x, c, g, t, at, al, near, q) => drawInf(x, c, g, infMoment(t, q ? -1 : DROP), at, al, near) },
    { length: () => TRN_LEN, still: () => tStarts[2] + T_STEP * .76, from: T0 + .5, plan: planTrn, draw: drawTrn }
  ];

  /** Eight bars that thicken toward an edge: how eighties slides moved from one color to the next. */
  function blinds(x, w, y, H, n) { for (let i = 0; i < n; i++) { const d = H / n, h = d * (i + 1) / (n + 1); x.fillRect(0, y + (i + 1) * d - h, w, h); } }

  // ---------- Home: one workload up close. Scrolling pulls back to show a whole Tor v3 swarm.
  const stage = document.querySelector(".stage");
  if (stage) view(stage.querySelector(".scene"), v => {
    const bar = stage.querySelector(".now"), tabs = [...bar.querySelectorAll("button")]; let g, G, L = {}, prog = 0, t0 = null, job = 0, pick = null;
    tabs.forEach((b, i) => b.addEventListener("click", () => { pick = i; v.dirty = true; })); const want = () => { const b = stage.getBoundingClientRect(); return clamp((clamp(-b.top / (b.height - v.h)) - .2) / .8); }, far = () => want() > .3 ? 1 : 0;
    const press = () => tabs.forEach((b, i) => b.setAttribute("aria-pressed", i === job)); fonts.then(() => { v.layout(); v.dirty = true; }); v.moving = () => !calm || Math.abs(prog - far()) > .001;
    v.layout = () => {
      const { w, h } = v, narrow = w < 720, floor = h - bar.offsetHeight, gap = clamp(floor * .05, 14, 56), H = Math.max(200, floor - 2 * gap); g = planInf(w, H); G = SCENES.map(s => s.plan(w, H, g)); if (!g.tall) g.V = Math.max(g.V, G[1].deep) + g.nw * .35;
      const text = stage.querySelector(".share .duo > div").getBoundingClientRect(), from = narrow ? 0 : text.right + 48; L = { floor, X0: g.tall ? w / 2 : 0, Y0: g.tall ? gap : gap + H / 2 };
      if (g.tall) { L.k = Math.min(w / 3 / g.V, (h - text.height - 120) / g.step); L.X1 = w / 2; L.Y1 = 12; } else { L.k = (w - from - 12) / (g.step - 2 * g.edge); L.X1 = from - g.edge * L.k; L.Y1 = h / 2; }
    };
    v.draw = (t, dt) => {
      const { w, h, x, c } = v; if (pick !== null) { job = pick; t0 = t; pick = null; press(); } if (t0 === null && stage.getBoundingClientRect().top < h * .45) t0 = t; if (!calm && t0 !== null && t - t0 >= SCENES[job].length()) { t0 = t; job = (job + 1) % SCENES.length; press(); }
      prog = calm ? far() : lerp(prog, want(), 1 - Math.exp(-dt * 12)); x.fillStyle = c.bg; x.fillRect(0, 0, w, h);
      const e = smooth(prog / .7), k = Math.exp(Math.log(L.k) * e), m = (1 - k) / (1 - L.k), X = lerp(L.X0, L.X1, m), Y = lerp(L.Y0, L.Y1, m), low = 1 - smooth(prog / .25); if (low > .01) { x.globalAlpha = low; x.fillStyle = c.desk; const H = L.floor * .3; blinds(x, w, L.floor - H, H, 9); x.fillRect(0, L.floor, w, h); x.globalAlpha = 1; }
      const across = g.tall ? 2 : Math.ceil(h / 2 / (g.V * L.k)) + 1; if (e > .01) for (let q = -across; q <= across; q++) for (let p = 0; p < 2; p++) {
        if (!q && !p) continue; const show = smooth((e - .08 - (Math.abs(q) + p) * .05) / .3); if (show <= 0) continue; const U = p ? g.step * k : 0, a = g.tall ? { X: X + q * g.V * k, Y: Y + U } : { X: X + U, Y: Y + q * g.V * k }, half = g.V * k / 2; if (!g.tall && (a.Y + half < 0 || a.Y - half > h)) continue;
        const j = (((q * 2 + p + job) % SCENES.length) + SCENES.length) % SCENES.length, S = SCENES[j], len = S.length() - 1.4 - S.from; S.draw(x, c, G[j], S.from + ((calm ? 0 : t * .8) + rnd(q * 2 + p + 40) * len) % len, { ...a, mine: false, k, fu: p ? -1 : 1, fv: q & 1 ? -1 : 1 }, show, false, p || q % 3);
      }
      SCENES[job].draw(x, c, G[job], calm ? SCENES[job].still() : t0 === null ? 0 : t - t0, { X, Y, k, fu: 1, fv: 1 }, 1, k > .5, 0); x.globalAlpha = 1;
      const op = 1 - smooth(prog / .12); bar.style.opacity = op; bar.style.visibility = op < .02 ? "hidden" : "";
    };
  });

  // ---------- How it works: one Tor v3 inference ring held at each of the five architectural steps.
  const rig = document.querySelector(".rig");
  if (rig) view(rig, v => {
    const items = [...document.querySelectorAll(".steps li")], AT = [1.25, 2.0, GO + 1.15, GO + 2.55, infStarts(0)[0] + 2.9]; let q = 0, g, gap = 0;
    v.moving = () => true; v.layout = () => { gap = Math.min(v.h * .045, 44); g = planInf(v.w, v.h - 2 * gap); };
    v.draw = (t, dt) => {
      const { x, c, w, h } = v, wide = w < innerWidth * .8, mid = wide ? innerHeight / 2 : innerHeight * .74, cs = items.map(li => { const b = li.getBoundingClientRect(); return b.top + b.height / 2; });
      let to = 0; for (let i = 0; i < 4; i++) if (mid > cs[i]) to = i + clamp((mid - cs[i]) / Math.max(1, cs[i + 1] - cs[i])); q = calm ? Math.round(to) : lerp(q, to, 1 - Math.exp(-dt * 7));
      const i = clamp(Math.floor(q), 0, 3), s = infMoment(lerp(AT[i], AT[i + 1], clamp((q - i - .15) / .7)), 0);
      if (q > 3.2) s.words = Math.round(BURSTS.flat().length * clamp((q - 3.3) / .55));
      x.fillStyle = c.bg; x.fillRect(0, 0, w, h); x.fillStyle = c.desk; blinds(x, w, h * .7, h * .3, 9);
      drawInf(x, c, g, s, g.tall ? { X: w / 2, Y: gap, k: 1, fu: 1, fv: 1 } : { X: 0, Y: h / 2, k: 1, fu: 1, fv: 1 }, 1, true);
    };
  });

  // ---------- Lettering in rows: panels cut into pieces.
  fonts.then(() => document.querySelectorAll("[data-rows]").forEach(host => view(host, v => {
    const P = JSON.parse(host.dataset.rows), n = +host.dataset.n || 40, plain = host.hasAttribute("data-plain"); let t0 = null, px = -1e4, py = 0, hot = 0, parts = [];
    const m = document.createElement("canvas").getContext("2d"); m.font = '600 100px "IBM Plex Sans",Arial'; const wide = P.map(p => m.measureText(p.t).width + (plain ? 0 : 56));
    host.addEventListener("pointermove", e => { const b = host.getBoundingClientRect(); px = e.clientX - b.left; py = e.clientY - b.top; hot = 1; }); host.addEventListener("pointerleave", () => { hot = 0; v.dirty = true; });
    v.moving = () => hot || t0 === null || performance.now() / 1000 - t0 < 2.4;
    v.layout = () => { const gap = v.w * .022, k = (v.w - gap * (P.length - 1)) / wide.reduce((a, b) => a + b), drop = Math.max(...P.map(p => p.d || 0)), H = v.h * (1 - drop); let X = 0; parts = P.map((p, i) => { const W = wide[i] * k, o = { ...p, X, Y: v.h * (p.d || 0), W, H, f: letters(p.t, Math.max(8, Math.round(W)), Math.max(8, Math.round(H)), 100 * k) }; X += W + gap; return o; }); };
    v.draw = t => { const { x, c, w } = v; t0 ??= t; for (const p of parts) {
      const [body, ink] = plain ? [null, c["on-main"]] : p.seen === 0 ? [c.rule, c.bg] : p.tone === "B" ? [c.second, c["on-second"]] : p.tone === "C" ? [c.scr, c.glow] : [c.main, c["on-main"]];
      if (body) { x.fillStyle = body; x.fillRect(p.X, p.Y, p.W, p.H); } x.fillStyle = ink;
      rows(x, p.X, p.Y, p.W, p.H, n, (X, Y) => { const g = calm ? 1 : smooth((t - t0 - .1 - X / w * .9) / .5), r = Math.hypot(X - px, Y - py), s = hot ? .3 * Math.exp(-r * r / 5200) : 0; return (p.seen === 0 ? .3 : (plain ? .06 : .1) + .8 * p.f((X - p.X) / p.W, (Y - p.Y) / p.H)) * g + s; }, 2.5);
    } };
  })));
  requestAnimationFrame(loop);
})();
