// The network's timeline, playback, the step reader and page navigation.
const PU = (() => {
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v)), lerp = (a, b, t) => a + (b - a) * t;
  const smooth = t => (t = clamp(t)) * t * (3 - 2 * t), span = (t, a, b) => smooth((t - a) / (b - a));
  const rnd = n => { const v = Math.sin(n * 91.345 + 7.1) * 43758.5453; return v - Math.floor(v); };

  // ---------- Inference: draft locally, stitch a route, send bursts round the ring, shadow-check one stage, fail over to a standby.
  const ASK = "Why is the sky blue?", BURSTS = [["Air", "scatters"], ["blue", "light"], ["more", "than"], ["red."]], WORDS = BURSTS.flat();
  const GO = 2.6, ROUND = 3.6, LATE = 1.5, HOLD = 2.6;
  const starts = fail => BURSTS.reduce((a, _, n) => [...a, a[n] + ROUND + (n === fail ? LATE : 0)], [GO]);
  /** leg 0 to 4 is the link being crossed, go is how far along it, node is the stage at work (0 to 3, or -1) and work is its progress. */
  function inf(t, fail = 2) {
    const S = starts(fail), end = S[BURSTS.length], s = { typed: clamp(t / .9), draft: span(t, .9, 1.4), route: span(t, 1.4, 2.5), leg: -1, go: 0, node: -1, work: 0, off: 0, kv: 0, swap: false, shadow: 0, ok: 0, words: 0, round: -1, fade: 1 - span(t, end + HOLD - .6, end + HOLD - .05) };
    if (t < GO) return s;
    let n = 0; while (n < BURSTS.length - 1 && t >= S[n + 1]) n++;
    const lt = t - S[n], failing = n === fail; s.round = n; s.swap = fail >= 0 && n > fail; s.off = s.swap ? 1 : 0;
    let u = lt / 3.2 * 5;
    if (failing) { const stop = 2.75, at = stop / 5 * 3.2; if (lt > at) u = Math.max(stop, stop + (lt - at - LATE) / 3.2 * 5); s.off = span(lt, at, at + .3); s.kv = span(lt, at + .4, at + LATE); s.swap = lt > at + LATE; }
    if (u < 5) { s.leg = Math.floor(u); const f = u - s.leg; s.go = smooth(f / .62); if (f > .55 && s.leg < 4) { s.node = s.leg; s.work = clamp((f - .55) / .45); } if (s.leg > 0 && f < .1) { s.node = s.leg - 1; s.work = 1; } }
    if (n === 0 || n === 3) { s.shadow = span(lt, 1.35, 2.1); s.ok = span(lt, 2.3, 2.6) * (1 - span(lt, 3.4, 3.6)); if (s.ok === 0 && lt > 2.6) s.shadow = 0; }
    s.words = BURSTS.slice(0, n).flat().length + (u >= 4.62 ? BURSTS[n].length : 0);
    return s;
  }
  const INF = starts(2)[BURSTS.length] + HOLD;

  // ---------- Training: four islands take local steps, pass updates round a ring, drop the outlier, commit a checkpoint.
  const ROUNDS = 5, STEP = 4.2, T0 = .8, TRN = T0 + ROUNDS * STEP + 1.6, LOSS = [1, .78, .62, .47, .35, .26];
  function trn(t) {
    const n = clamp(Math.floor((t - T0) / STEP), 0, ROUNDS - 1), r = t < T0 ? 0 : (t - T0 - n * STEP) / STEP, commit = span(r, .84, .95);
    return { n, r, inner: clamp(r / .36), sync: clamp((r - .4) / .22), gather: clamp((r - .64) / .18), commit, done: n + (commit > .5 ? 1 : 0), bad: n === 2 ? 2 : -1, fade: 1 - span(t, TRN - .6, TRN - .05) };
  }
  const JOBS = [{ at: inf, len: INF, still: GO + 1.35 }, { at: trn, len: TRN, still: T0 + STEP * 2.76 }];

  /** Runs draw(job, state, seconds) while the host is on screen. Tabs pick a workload, the pause button holds it. */
  function play(host, draw) {
    const box = host.closest("[data-stage]") || host, tabs = [...box.querySelectorAll("[data-job]")], hold = box.querySelector("[data-pause]");
    let job = 0, t = calm ? JOBS[0].still : 0, last = 0, seen = false, paused = calm;
    const show = () => { tabs.forEach((b, i) => b.setAttribute("aria-pressed", i === job)); if (hold) { hold.setAttribute("aria-label", paused ? "Play animation" : "Pause animation"); hold.classList.toggle("paused", paused); } };
    const paint = () => draw(job, JOBS[job].at(t), t);
    tabs.forEach((b, i) => b.addEventListener("click", () => { job = i; t = paused ? JOBS[i].still : 0; show(); paint(); }));
    hold?.addEventListener("click", () => { paused = !paused; show(); });
    new IntersectionObserver(e => { seen = e[e.length - 1].isIntersecting; }, { threshold: .15 }).observe(host);
    const loop = now => { const dt = Math.min(.05, (now - last) / 1000); last = now; if (seen && !paused) { t += dt; if (t >= JOBS[job].len) { t = 0; job = (job + 1) % JOBS.length; show(); } paint(); } requestAnimationFrame(loop); };
    host.seek = (j, v) => { job = j; t = v; paused = true; show(); paint(); };
    show(); paint(); addEventListener("palette", paint); requestAnimationFrame(loop); return paint;
  }

  // The moment in the inference timeline that each of the five steps describes.
  const HELD = [1.4, 2.5, GO + 1.05, GO + 2.5, starts(0)[0] + 1.76 + LATE + 1.1];
  /** Follows the step being read: the last one whose top has passed `mark`, a share of the window height. draw(index, state, seconds) eases from one step's moment to the next. */
  function steps(draw, mark = innerWidth < 900 ? .72 : .5) {
    const list = [...document.querySelectorAll(".steps > li")], links = [...document.querySelectorAll("[data-step]")]; if (!list.length) return;
    // When the scene sits above the text, a step link has to stop below the scene.
    let pinned = document.querySelector(".rig"); while (pinned && getComputedStyle(pinned).position !== "sticky") pinned = pinned.parentElement;
    const clear = () => { if (!pinned) return; const a = pinned.getBoundingClientRect(), b = list[0].getBoundingClientRect(), over = a.left < b.right && b.left < a.right; list.forEach(li => { li.style.scrollMarginTop = over ? `${parseFloat(getComputedStyle(pinned).top) + a.height + 20 - (parseFloat(getComputedStyle(document.documentElement).scrollPaddingTop) || 0)}px` : ""; }); };
    clear(); addEventListener("resize", clear); addEventListener("load", clear);
    let i = -1, t = HELD[0], from = t, began = 0, running = false;
    const at = v => inf(v, i === 4 ? 0 : -1);
    const run = now => { const k = calm ? 1 : clamp((now - began) / 1100); t = lerp(from, HELD[i], smooth(k)); draw(i, at(t), t); if (k < 1) requestAnimationFrame(run); else running = false; };
    const pick = () => {
      const mid = innerHeight * mark; let n = 0; list.forEach((li, k) => { if (li.getBoundingClientRect().top < mid) n = k; });
      if (n === i) return; i = n; from = i === 4 ? GO + .9 : t > HELD[3] ? HELD[3] : t; began = performance.now();
      list.forEach((li, k) => li.classList.toggle("on", k === i)); links.forEach((a, k) => k === i ? a.setAttribute("aria-current", "step") : a.removeAttribute("aria-current"));
      if (!running) { running = true; requestAnimationFrame(run); }
    };
    addEventListener("scroll", pick, { passive: true }); addEventListener("resize", pick); addEventListener("palette", () => draw(i, at(t), t)); pick();
  }

  // ---------- Page navigation: the menu on small screens, and the section link for the part being read.
  function nav() {
    const b = document.querySelector("[data-menu]"), m = document.getElementById("menu");
    if (b && m) {
      const set = v => { b.setAttribute("aria-expanded", v); m.classList.toggle("open", v); };
      b.addEventListener("click", () => set(b.getAttribute("aria-expanded") !== "true"));
      addEventListener("keydown", e => { if (e.key === "Escape" && b.getAttribute("aria-expanded") === "true") { set(false); b.focus(); } });
    }
    const links = [...document.querySelectorAll("[data-spy] a[href^='#']")], parts = links.map(a => document.getElementById(a.hash.slice(1)));
    if (!links.length) return;
    const mark = () => {
      let n = -1; parts.forEach((p, i) => { if (p && p.getBoundingClientRect().top < innerHeight * .4) n = i; });
      if (scrollY + innerHeight > document.documentElement.scrollHeight - 4) n = links.length - 1;
      links.forEach((a, i) => { if (i === n) { if (!a.hasAttribute("aria-current")) { a.setAttribute("aria-current", "true"); const r = a.parentElement; if (r.scrollWidth > r.clientWidth) r.scrollTo({ left: a.offsetLeft - 24, behavior: calm ? "auto" : "smooth" }); } } else a.removeAttribute("aria-current"); });
    };
    addEventListener("scroll", mark, { passive: true }); mark();
  }

  // ---------- Small drawing helpers.
  const NS = "http://www.w3.org/2000/svg";
  function el(tag, attrs = {}, parent) { const e = document.createElementNS(NS, tag); for (const k in attrs) k === "text" ? e.textContent = attrs[k] : e.setAttribute(k, attrs[k]); parent?.append(e); return e; }
  const set = (e, attrs) => { for (const k in attrs) { const v = typeof attrs[k] === "number" ? +attrs[k].toFixed(2) : attrs[k]; if (e["_" + k] !== v) { e["_" + k] = v; e.setAttribute(k, v); } } };
  const long = p => p.slice(1).reduce((a, q, i) => a + Math.hypot(q[0] - p[i][0], q[1] - p[i][1]), 0);
  function along(p, u) { let left = long(p) * clamp(u); for (let i = 1; i < p.length; i++) { const l = Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]); if (left <= l || i === p.length - 1) { const q = l ? clamp(left / l) : 1; return [lerp(p[i - 1][0], p[i][0], q), lerp(p[i - 1][1], p[i][1], q), Math.atan2(p[i][1] - p[i - 1][1], p[i][0] - p[i - 1][0])]; } left -= l; } }
  const line = p => "M" + p.map(q => q.map(v => +v.toFixed(1)).join(" ")).join("L");
  return { calm, clamp, lerp, smooth, span, rnd, ASK, WORDS, LOSS, inf, trn, JOBS, HELD, play, steps, nav, el, set, long, along, line };
})();

// The labelled schematic: solid blocks, one-pixel-true links and a burst of data that travels along them.
// Colors, corners and type come from the stylesheet.
function schematic(host, only, opts = {}) {
  const { el, set, clamp, lerp, along, long, line, rnd, ASK, WORDS, LOSS } = PU;
  let svg, scenes, tall;
  const names = ["Client", "S0", "S1", "S2", "S3"];

  /** A burst: a bright trail on the link, led by three bars of rising weight. */
  function burst(parent, cls = "") {
    const g = el("g", { class: "burst " + cls }, parent), trail = el("path", { class: "trail" }, g), head = el("g", {}, g);
    if (opts.dot) el("circle", { class: "head", r: opts.dot }, head); else [[-15, 2], [-8, 4], [0, 7]].forEach(([x, w]) => el("rect", { class: "head", x: x - w / 2, y: -11, width: w, height: 22 }, head));
    return (pts, u) => {
      if (!pts || u <= 0 || u >= 1) return set(g, { visibility: "hidden" });
      const a = clamp(u - .45), n = 12, seg = []; for (let i = 0; i <= n; i++) seg.push(along(pts, lerp(a, u, i / n)).slice(0, 2));
      const [x, y, r] = along(pts, u); set(trail, { d: line(seg) }); set(head, { transform: `translate(${x.toFixed(1)} ${y.toFixed(1)}) rotate(${(r * 180 / Math.PI).toFixed(1)})` }); set(g, { visibility: "visible" });
    };
  }
  /** A block with a name and rows that fill while it works. */
  function block(parent, [x, y, w, h], label, cls, rows = 3) {
    if (opts.block) return opts.block(parent, [x, y, w, h], label, cls);
    const g = el("g", { class: "node " + cls }, parent); el("rect", { class: "box", x, y, width: w, height: h }, g); el("text", { class: "name", x: x + 16, y: y + 31, text: label }, g);
    const bw = w - 32, bh = (h - 58) / rows, bars = Array.from({ length: rows }, (_, i) => { const Y = y + 46 + i * bh; el("rect", { class: "slot", x: x + 16, y: Y, width: bw, height: bh - 5 }, g); return el("rect", { class: "fill", x: x + 16, y: Y, width: 0, height: bh - 5 }, g); });
    return (state, p) => { set(g, { class: `node ${cls} ${state}` }); bars.forEach((b, i) => set(b, { width: bw * clamp(p * rows - i) })); };
  }

  function buildInf(root) {
    const g = el("g", {}, root), P = tall
      ? { c: [30, 16, 340, 176], n: [[24, 244], [24, 376], [232, 376], [232, 244]], sh: [24, 516], sb: [232, 516], w: 144, h: 88 }
      : { c: [24, 82, 312, 336], n: [[430, 82], [690, 82], [690, 308], [430, 308]], sh: [968, 82], sb: [968, 308], w: 168, h: 110 };
    const { w, h, n } = P, [cx, cy, cw, ch] = P.c, mx = i => n[i][0] + w / 2, my = i => n[i][1] + h / 2;
    const legs = tall
      ? [[[mx(0), cy + ch], [mx(0), n[0][1]]], [[mx(0), n[0][1] + h], [mx(0), n[1][1]]], [[n[1][0] + w, my(1)], [n[2][0], my(2)]], [[mx(2), n[2][1]], [mx(3), n[3][1] + h]], [[mx(3), n[3][1]], [mx(3), cy + ch]]]
      : [[[cx + cw, my(0)], [n[0][0], my(0)]], [[n[0][0] + w, my(0)], [n[1][0], my(1)]], [[mx(1), n[1][1] + h], [mx(1), n[2][1]]], [[n[2][0], my(2)], [n[3][0] + w, my(3)]], [[n[3][0], my(3)], [cx + cw, my(3)]]];
    const sbm = [P.sb[0] + w / 2, P.sb[1] + h / 2], shm = [P.sh[0] + w / 2, P.sh[1] + h / 2];
    const alt = tall
      ? { 2: [[n[1][0] + w, my(1)], [200, my(1)], [200, sbm[1]], [P.sb[0], sbm[1]]], 3: [[P.sb[0] + w, sbm[1]], [388, sbm[1]], [388, my(3)], [n[3][0] + w, my(3)]] }
      : { 2: [[mx(1), n[1][1] + h], [mx(1), 250], [sbm[0], 250], [sbm[0], P.sb[1]]], 3: [[sbm[0], P.sb[1] + h], [sbm[0], 456], [mx(3), 456], [mx(3), n[3][1] + h]] };
    const kv = tall ? [[mx(2), n[2][1] + h], [mx(2), P.sb[1]]] : [[n[2][0] + w, my(2)], [P.sb[0], sbm[1]]], tap = tall ? [[mx(1), n[1][1] + h], [mx(1), P.sh[1]]] : [[n[1][0] + w, my(1)], [P.sh[0], shm[1]]];
    const links = legs.map(p => el("path", { class: "link", d: line(p), pathLength: 1 }, g)), alts = [2, 3].map(k => el("path", { class: "link", d: line(alt[k]) }, g));
    const kvl = el("path", { class: "link side", d: line(kv) }, g), tapl = el("path", { class: "link side", d: line(tap) }, g), run = burst(g), copy = burst(g, "quiet"), peek = burst(g, "quiet");
    // The client: the question, then the answer as it arrives.
    const cl = el("g", { class: "client" }, g); el("rect", { class: "box", x: cx, y: cy, width: cw, height: ch }, cl); el("text", { class: "name", x: cx + 20, y: cy + 36, text: names[0] }, cl);
    el("path", { class: "hair", d: `M${cx + 20} ${cy + 54}H${cx + cw - 20}` }, cl);
    const ask = el("text", { class: "ask", x: cx + 20, y: cy + (tall ? 80 : 88) }, cl), fs = tall ? 25 : 38, answer = [[0, 2], [2, 4], [4, 7]].map(([a, b], i) => ({ a, b, e: el("text", { class: "say", x: cx + 20, y: cy + (tall ? 114 : 148) + i * fs }, cl) }));
    const dx = cx + 20, dw = cw - 40, dy = cy + ch - 44; let draft = null;
    if (!tall) { el("text", { class: "note", x: dx, y: dy - 2, text: "embed + draft" }, cl); el("rect", { class: "slot", x: dx, y: dy + 12, width: dw, height: 12 }, cl); draft = el("rect", { class: "fill", x: dx, y: dy + 12, width: 0, height: 12 }, cl); }
    const stages = n.map((p, i) => block(g, [...p, w, h], names[i + 1], "stage")), shadow = block(g, [...P.sh, w, h], "Async shadow", "aux"), standby = block(g, [...P.sb, w, h], "Standby", "aux");
    return { g, draw(s) {
      set(g, { opacity: s.fade });
      ask.textContent = ASK.slice(0, Math.round(ASK.length * s.typed)); answer.forEach(l => { l.e.textContent = WORDS.slice(l.a, Math.max(l.a, Math.min(l.b, s.words))).join(" "); });
      if (draft) set(draft, { width: dw * (s.round >= 0 && s.leg < 0 ? 1 : s.draft) });
      links.forEach((l, i) => set(l, { visibility: s.route * 5 > i ? "inherit" : "hidden", "stroke-dasharray": `${clamp(s.route * 5 - i).toFixed(3)} 2`, opacity: s.off && (i === 2 || i === 3) ? 1 - .75 * s.off : 1 })); alts.forEach(l => set(l, { opacity: s.swap ? 1 : 0 }));
      const via = s.swap && alt[s.leg] ? alt[s.leg] : legs[s.leg]; run(via, s.leg < 0 || (s.off > .1 && !s.swap) ? 0 : s.go);
      copy(kv.slice().reverse(), s.kv > 0 && s.kv < 1 ? 0 : 0); peek(tap, s.ok > 0 ? 0 : s.shadow * .999); set(kvl, { class: "link side" + (s.kv > 0 ? " live" : "") }); set(tapl, { class: "link side" + (s.shadow > 0 ? " live" : "") });
      stages.forEach((d, i) => { const lost = i === 2 && s.off > .4, here = s.node === i && !(i === 2 && s.swap); d(lost ? "lost" : here ? "busy" : "", lost ? 0 : here ? s.work : 0); });
      const mine = s.node === 2 && s.swap; standby(s.swap || s.kv > 0 ? "busy" : "", mine ? s.work : s.swap ? 0 : s.kv); shadow(s.ok > .5 ? "good" : s.shadow > .5 ? "busy" : "", s.ok > 0 ? 1 : 0);
    } };
  }

  function buildTrn(root) {
    const g = el("g", {}, root), P = tall
      ? { w: 140, h: 92, n: [[16, 16], [244, 16], [244, 502], [16, 502]], c: [44, 176, 312, 258] }
      : { w: 160, h: 116, n: [[24, 34], [1016, 34], [1016, 350], [24, 350]], c: [380, 130, 440, 240] };
    const { w, h, n } = P, [cx, cy, cw, ch] = P.c, mid = n.map(([x, y]) => [x + w / 2, y + h / 2]);
    const L = tall ? 26 : mid[0][0], R = tall ? 374 : mid[1][0];
    const ring = [[[n[0][0] + w, mid[0][1]], [n[1][0], mid[1][1]]], [[R, n[1][1] + h], [R, n[2][1]]], [[n[2][0], mid[2][1]], [n[3][0] + w, mid[3][1]]], [[L, n[3][1]], [L, n[0][1] + h]]];
    const spokes = tall
      ? n.map((p, i) => [[mid[i][0], i < 2 ? p[1] + h : p[1]], [mid[i][0], i < 2 ? cy : cy + ch]])
      : n.map((p, i) => { const left = i === 0 || i === 3, up = i < 2, y = mid[i][1] + (up ? 34 : -34), x = left ? 290 : 910; return [[left ? p[0] + w : p[0], y], [x, y], [x, up ? 215 : 285], [left ? cx : cx + cw, up ? 215 : 285]]; });
    const rl = ring.map(p => el("path", { class: "link", d: line(p) }, g)), sl = spokes.map(p => el("path", { class: "link side", d: line(p) }, g)), rb = ring.map(() => burst(g)), sb = spokes.map((_, i) => burst(g, i === 2 ? "maybe" : ""));
    const isl = n.map((p, i) => block(g, [...p, w, h], "Island " + (i + 1), "stage", 4));
    const cg = el("g", { class: "client" }, g); el("rect", { class: "box", x: cx, y: cy, width: cw, height: ch }, cg); el("text", { class: "name", x: cx + 20, y: cy + 36, text: "Trimmed mean" }, cg); el("text", { class: "note", x: cx + cw - 20, y: cy + 35, "text-anchor": "end", text: "LoRA r=16" }, cg); el("path", { class: "hair", d: `M${cx + 20} ${cy + 54}H${cx + cw - 20}` }, cg);
    const size = tall ? 19 : 23, my = cy + 74, cells = Array.from({ length: 36 }, (_, i) => el("rect", { class: "cell", x: cx + 20 + (i % 6) * size, y: my + Math.floor(i / 6) * size, width: size - 3, height: size - 3 }, cg));
    const bx = cx + 20 + size * 6 + (tall ? 22 : 40), bw = cx + cw - 20 - bx, base = my + size * 6 - 34, step = bw / LOSS.length, bars = LOSS.map((v, i) => { el("rect", { class: "slot", x: bx + i * step, y: base - 2, width: step - 5, height: 2 }, cg); return el("rect", { class: "fill", x: bx + i * step, y: base, width: step - 5, height: 0 }, cg); });
    el("path", { class: "hair", d: `M${bx} ${base + 24}H${bx + bw - 5}` }, cg); const chain = LOSS.map((_, i) => el("rect", { class: "link-cell", x: bx + i * step + (step - 5) / 2 - 7, y: base + 17, width: 14, height: 14 }, cg));
    let note = null; if (tall) note = el("text", { class: "note", x: cx + 20, y: cy + ch - 18, text: "BLAKE3" }, cg);
    return { g, draw(s) {
      set(g, { opacity: s.fade });
      const live = s.sync > 0 && s.sync < 1; ring.forEach((p, i) => { rb[i](p, live ? s.sync : 0); set(rl[i], { class: "link" + (live ? " live" : "") }); });
      spokes.forEach((p, i) => { const bad = i === s.bad, u = s.gather > 0 && s.gather < 1 ? s.gather : 0; sb[i](p, bad ? Math.min(u, .86) : u); set(sl[i], { class: "link side" + (bad && s.r > .64 ? " lost" : u ? " live" : "") }); });
      set(g, { "data-bad": s.bad >= 0 && s.r > .3 ? 1 : 0 });
      isl.forEach((d, i) => { const bad = i === s.bad && s.r > .36; d(bad ? "bad" : s.inner < 1 && s.r > 0 ? "busy" : "", s.r > 0 ? s.inner : 0); });
      cells.forEach((c, i) => { const v = rnd(i * 13 + s.done * 31); set(c, { class: "cell c" + (v > .62 ? 2 : v > .3 ? 1 : 0) }); });
      bars.forEach((b, i) => { const on = i <= s.done, k = i === s.n + 1 ? s.commit : 1, H = on ? Math.max(3, (base - my) * LOSS[i] * (s.n + 1 === i ? k : 1)) : 0; set(b, { y: base - H, height: H }); });
      chain.forEach((c, i) => set(c, { class: "link-cell" + (i <= s.done ? " on" : "") }));
    } };
  }

  let last = null;
  function build() {
    const { width: w, height: h } = host.getBoundingClientRect(), next = w / Math.max(1, h) < 1.25; if (svg && next === tall) return; tall = next;
    svg?.remove(); svg = el("svg", { viewBox: tall ? "0 0 400 620" : "0 0 1160 480", "aria-hidden": "true", class: "schematic" + (tall ? " tall" : "") }, host);
    scenes = only === 0 ? [buildInf(svg)] : [buildInf(svg), buildTrn(svg)]; if (last) paint(...last);
  }
  function paint(job, s) { last = [job, s]; scenes.forEach((c, i) => set(c.g, { display: i === job ? "inline" : "none" })); scenes[job].draw(s); }
  build(); new ResizeObserver(build).observe(host); return paint;
}

// The home schematic and the step-by-step ring.
(() => {
  document.documentElement.classList.add("js"); PU.nav();
  const show = document.querySelector(".show .scene"); if (show) PU.play(show, schematic(show));
  const rig = document.querySelector(".rig .scene"); if (rig) { const draw = schematic(rig, 0); PU.steps((i, s) => draw(0, s)); }
})();
