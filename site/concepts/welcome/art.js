// The network's timeline, playback, accurate step-synced schematic, copy helper, and page navigation.
const PU = (() => {
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v)), lerp = (a, b, t) => a + (b - a) * t;
  const smooth = t => (t = clamp(t)) * t * (3 - 2 * t), span = (t, a, b) => smooth((t - a) / (b - a));
  const rnd = n => { const v = Math.sin(n * 91.345 + 7.1) * 43758.5453; return v - Math.floor(v); };

  // ---------- Inference: local prompt/embed, Tor route, layer pipeline, spot verification, standby failover.
  const ASK = "Why is the sky blue?", BURSTS = [["Air", "scatters"], ["blue", "light"], ["more", "than"], ["red."]], WORDS = BURSTS.flat();
  const GO = 2.6, ROUND = 3.6, LATE = 1.5, HOLD = 2.6;
  const starts = fail => BURSTS.reduce((a, _, n) => [...a, a[n] + ROUND + (n === fail ? LATE : 0)], [GO]);
  function inf(t, fail = 2) {
    const S = starts(fail), end = S[BURSTS.length], s = { typed: clamp(t / .9), draft: span(t, .9, 1.4), route: span(t, 1.4, 2.5), leg: -1, go: 0, node: -1, work: 0, off: 0, kv: 0, swap: false, shadow: 0, ok: 0, words: 0, round: -1, fade: 1 - span(t, end + HOLD - .6, end + HOLD - .05), focus: -1 };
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

  // Dedicated, accurate looping state for each of the 5 steps on /how-it-works.
  function infStep(stepIdx, t) {
    const base = { typed: 1, draft: 1, route: 1, leg: -1, go: 0, node: -1, work: 0, off: 0, kv: 0, swap: false, shadow: 0, ok: 0, words: 0, round: 0, fade: 1, focus: stepIdx };
    if (stepIdx === 0) {
      // Step 1: Prompt types locally, embeddings fill inside Your device, nothing crosses the wire yet.
      const p = (t % 3.2) / 3.2;
      return { ...base, typed: clamp(p / .45), draft: span(p, .42, .82), route: 0, words: 0, round: -1 };
    }
    if (stepIdx === 1) {
      // Step 2: Tor v3 onion links establish one by one across the 4 volunteer stages.
      const p = (t % 3.4) / 3.4;
      return { ...base, route: span(p, .06, .82), words: 0, round: -1 };
    }
    if (stepIdx === 2) {
      // Step 3: Hidden activations stream smoothly through Stage 1 -> 2 -> 3 -> 4 -> Your device.
      const cyc = 3.4, lt = t % cyc, u = (lt / cyc) * 5;
      const leg = Math.min(4, Math.floor(u)), f = u - leg;
      const go = smooth(f / .68);
      const node = f > .5 && leg < 4 ? leg : (leg > 0 && f < .12 ? leg - 1 : -1);
      const work = node === leg ? clamp((f - .5) / .48) : (node >= 0 ? 1 : 0);
      const words = Math.min(WORDS.length, Math.floor(t / cyc) % 4 * 2 + (u >= 4.55 ? 2 : 0));
      return { ...base, leg, go, node, work, words };
    }
    if (stepIdx === 3) {
      // Step 4: Verifier independently taps Stage 2, runs comparison, and marks verified.
      const p = (t % 3.6) / 3.6;
      const sh = span(p, .08, .48);
      const ok = span(p, .54, .72) * (1 - span(p, .9, 1));
      const leg = p < .45 ? 1 : -1;
      return { ...base, leg, go: p < .45 ? smooth(p / .42) : 0, node: p >= .32 && p < .62 ? 1 : -1, work: clamp((p - .32) / .25), shadow: ok > 0 ? 1 : sh, ok, words: 4 };
    }
    // Step 5: Stage 3 goes offline, Standby takes over via alternate link, and the answer finishes.
    const cyc = 4.6, lt = t % cyc;
    const off = span(lt, .45, .85);
    const kv = span(lt, .9, 1.85);
    const swap = lt >= 1.85;
    let leg = -1, go = 0, node = -1, work = 0;
    if (lt < .55) { leg = 1; go = smooth(lt / .5); node = 1; work = .7; }
    else if (swap) {
      const u = ((lt - 1.85) / (cyc - 2.0)) * 3; // legs 2 -> 3 -> 4 via standby
      if (u < 3) {
        leg = 2 + Math.floor(u);
        const f = u - Math.floor(u);
        go = smooth(f / .68);
        if (leg === 2 && f > .52) { node = 2; work = clamp((f - .52) / .45); }
        else if (leg === 3 && f > .52) { node = 3; work = clamp((f - .52) / .45); }
      }
    }
    const words = swap && lt > cyc - .8 ? WORDS.length : 4;
    return { ...base, leg, go, node, work, off, kv, swap, words };
  }

  // ---------- Training: four nodes take local steps, sync compressed deltas, drop an outlier, commit a verified checkpoint.
  const ROUNDS = 5, STEP = 4.2, T0 = .8, TRN = T0 + ROUNDS * STEP + 1.6, LOSS = [1, .78, .62, .47, .35, .26];
  function trn(t) {
    const n = clamp(Math.floor((t - T0) / STEP), 0, ROUNDS - 1), r = t < T0 ? 0 : (t - T0 - n * STEP) / STEP, commit = span(r, .84, .95);
    return { n, r, inner: clamp(r / .36), sync: clamp((r - .4) / .22), gather: clamp((r - .64) / .18), commit, done: n + (commit > .5 ? 1 : 0), bad: n === 2 ? 2 : -1, fade: 1 - span(t, TRN - .6, TRN - .05) };
  }
  const JOBS = [{ at: inf, len: INF, still: GO + 1.35 }, { at: trn, len: TRN, still: T0 + STEP * 2.76 }];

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

  // Active, accurate step-synced animation on /how-it-works (scroll or click a stage tab).
  function steps(draw) {
    const list = [...document.querySelectorAll(".steps > li")], links = [...document.querySelectorAll("[data-step]")];
    const rig = document.querySelector(".rig");
    if (!list.length || !rig) return;
    let active = 0, t = 0, last = performance.now(), seen = true, manualUntil = 0;
    const stillAt = [2.0, 2.4, 1.8, 2.1, 2.8];
    const setActive = (idx, resetT = true) => {
      if (idx === active && !resetT) return;
      active = clamp(idx, 0, list.length - 1);
      if (resetT) t = calm ? stillAt[active] : 0;
      list.forEach((li, k) => li.classList.toggle("on", k === active));
      links.forEach((a, k) => k === active ? a.setAttribute("aria-current", "step") : a.removeAttribute("aria-current"));
      draw(active, infStep(active, t), t);
    };
    links.forEach((a, k) => a.addEventListener("click", () => { manualUntil = performance.now() + 900; setActive(k, true); }));
    list.forEach((li, k) => li.addEventListener("click", () => setActive(k, true)));
    new IntersectionObserver(e => { seen = e[e.length - 1].isIntersecting; }, { threshold: .1 }).observe(rig);
    const pick = () => {
      if (performance.now() < manualUntil) return;
      const mark = innerHeight * (innerWidth < 900 ? .65 : .42);
      let n = 0;
      list.forEach((li, k) => { if (li.getBoundingClientRect().top < mark) n = k; });
      if (n !== active) setActive(n, true);
    };
    const loop = now => {
      const dt = Math.min(.05, (now - last) / 1000); last = now;
      if (seen && !calm) { t += dt; draw(active, infStep(active, t), t); }
      requestAnimationFrame(loop);
    };
    addEventListener("scroll", pick, { passive: true });
    addEventListener("resize", pick);
    addEventListener("palette", () => draw(active, infStep(active, t), t));
    setActive(0, true);
    requestAnimationFrame(loop);
  }

  // ---------- Page navigation, mobile menu, section spy, and CSP-safe copy buttons.
  function nav() {
    const b = document.querySelector("[data-menu]"), m = document.getElementById("menu");
    if (b && m) {
      const set = v => { b.setAttribute("aria-expanded", v); m.classList.toggle("open", v); };
      b.addEventListener("click", () => set(b.getAttribute("aria-expanded") !== "true"));
      addEventListener("keydown", e => { if (e.key === "Escape" && b.getAttribute("aria-expanded") === "true") { set(false); b.focus(); } });
    }
    document.querySelectorAll("[data-copy]").forEach(btn => {
      btn.addEventListener("click", async () => {
        const target = document.getElementById(btn.getAttribute("data-copy"));
        if (!target) return;
        const orig = btn.textContent;
        try {
          await navigator.clipboard.writeText(target.textContent.trim());
          btn.textContent = "Copied";
          btn.classList.add("copied");
        } catch {
          const sel = window.getSelection(), range = document.createRange();
          range.selectNodeContents(target); sel.removeAllRanges(); sel.addRange(range);
          btn.textContent = "Selected — press Ctrl/Cmd+C";
        }
        setTimeout(() => { btn.textContent = orig; btn.classList.remove("copied"); }, 2200);
      });
    });
    const links = [...document.querySelectorAll("[data-spy] a[href^='#']")], parts = links.map(a => document.getElementById(a.hash.slice(1)));
    if (!links.length) return;
    const mark = () => {
      let n = -1; parts.forEach((p, i) => { if (p && p.getBoundingClientRect().top < innerHeight * .4) n = i; });
      if (scrollY + innerHeight > document.documentElement.scrollHeight - 4) n = links.length - 1;
      links.forEach((a, i) => { if (i === n) { if (!a.hasAttribute("aria-current")) { a.setAttribute("aria-current", "true"); const r = a.parentElement; if (r.scrollWidth > r.clientWidth) r.scrollTo({ left: a.offsetLeft - 24, behavior: calm ? "auto" : "smooth" }); } } else a.removeAttribute("aria-current"); });
    };
    addEventListener("scroll", mark, { passive: true }); mark();
  }

  const NS = "http://www.w3.org/2000/svg";
  function el(tag, attrs = {}, parent) { const e = document.createElementNS(NS, tag); for (const k in attrs) k === "text" ? e.textContent = attrs[k] : e.setAttribute(k, attrs[k]); parent?.append(e); return e; }
  const set = (e, attrs) => { for (const k in attrs) { const v = typeof attrs[k] === "number" ? +attrs[k].toFixed(2) : attrs[k]; if (e["_" + k] !== v) { e["_" + k] = v; e.setAttribute(k, v); } } };
  const long = p => p.slice(1).reduce((a, q, i) => a + Math.hypot(q[0] - p[i][0], q[1] - p[i][1]), 0);
  function along(p, u) { let left = long(p) * clamp(u); for (let i = 1; i < p.length; i++) { const l = Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]); if (left <= l || i === p.length - 1) { const q = l ? clamp(left / l) : 1; return [lerp(p[i - 1][0], p[i][0], q), lerp(p[i - 1][1], p[i][1], q), Math.atan2(p[i][1] - p[i - 1][1], p[i][0] - p[i - 1][0])]; } left -= l; } }
  const line = p => "M" + p.map(q => q.map(v => +v.toFixed(1)).join(" ")).join("L");
  return { calm, clamp, lerp, smooth, span, rnd, ASK, WORDS, LOSS, inf, infStep, trn, JOBS, play, steps, nav, el, set, long, along, line };
})();

// Labelled schematic: plain-English labels (Your device, Stage 1-4, Verifier, Standby).
function schematic(host, only, opts = {}) {
  const { el, set, clamp, lerp, along, line, rnd, ASK, WORDS, LOSS } = PU;
  let svg, scenes, tall;
  const names = ["Your device", "Stage 1", "Stage 2", "Stage 3", "Stage 4"];

  function burst(parent, cls = "") {
    const g = el("g", { class: "burst " + cls }, parent), trail = el("path", { class: "trail" }, g), head = el("g", {}, g);
    if (opts.dot) el("circle", { class: "head", r: opts.dot }, head); else [[-15, 2], [-8, 4], [0, 7]].forEach(([x, w]) => el("rect", { class: "head", x: x - w / 2, y: -11, width: w, height: 22 }, head));
    return (pts, u) => {
      if (!pts || u <= 0 || u >= 1) return set(g, { visibility: "hidden" });
      const a = clamp(u - .45), n = 12, seg = []; for (let i = 0; i <= n; i++) seg.push(along(pts, lerp(a, u, i / n)).slice(0, 2));
      const [x, y, r] = along(pts, u); set(trail, { d: line(seg) }); set(head, { transform: `translate(${x.toFixed(1)} ${y.toFixed(1)}) rotate(${(r * 180 / Math.PI).toFixed(1)})` }); set(g, { visibility: "visible" });
    };
  }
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
    const cl = el("g", { class: "client" }, g); el("rect", { class: "box", x: cx, y: cy, width: cw, height: ch }, cl); el("text", { class: "name", x: cx + 20, y: cy + 36, text: names[0] }, cl);
    el("path", { class: "hair", d: `M${cx + 20} ${cy + 54}H${cx + cw - 20}` }, cl);
    const ask = el("text", { class: "ask", x: cx + 20, y: cy + (tall ? 80 : 88) }, cl), fs = tall ? 25 : 38, answer = [[0, 2], [2, 4], [4, 7]].map(([a, b], i) => ({ a, b, e: el("text", { class: "say", x: cx + 20, y: cy + (tall ? 114 : 148) + i * fs }, cl) }));
    const dx = cx + 20, dw = cw - 40, dy = cy + ch - 44; let draft = null;
    if (!tall) { el("text", { class: "note", x: dx, y: dy - 2, text: "local prompt & tokens" }, cl); el("rect", { class: "slot", x: dx, y: dy + 12, width: dw, height: 12 }, cl); draft = el("rect", { class: "fill", x: dx, y: dy + 12, width: 0, height: 12 }, cl); }
    const stages = n.map((p, i) => block(g, [...p, w, h], names[i + 1], "stage")), shadow = block(g, [...P.sh, w, h], "Verifier", "aux"), standby = block(g, [...P.sb, w, h], "Standby", "aux");
    return { g, draw(s) {
      set(g, { opacity: s.fade });
      ask.textContent = ASK.slice(0, Math.round(ASK.length * s.typed)); answer.forEach(l => { l.e.textContent = WORDS.slice(l.a, Math.max(l.a, Math.min(l.b, s.words))).join(" "); });
      if (draft) set(draft, { width: dw * (s.round >= 0 && s.leg < 0 ? 1 : s.draft) });
      links.forEach((l, i) => set(l, { visibility: s.route * 5 > i ? "inherit" : "hidden", "stroke-dasharray": `${clamp(s.route * 5 - i).toFixed(3)} 2`, opacity: s.off && (i === 2 || i === 3) ? 1 - .75 * s.off : 1 })); alts.forEach(l => set(l, { opacity: s.swap ? 1 : 0 }));
      const via = s.swap && alt[s.leg] ? alt[s.leg] : legs[s.leg]; run(via, s.leg < 0 || (s.off > .1 && !s.swap) ? 0 : s.go);
      copy(kv, s.kv > 0 && s.kv < 1 ? s.kv : 0); peek(tap, s.ok > 0 ? 0 : s.shadow * .999); set(kvl, { class: "link side" + (s.kv > 0 ? " live" : "") }); set(tapl, { class: "link side" + (s.shadow > 0 ? " live" : "") });
      stages.forEach((d, i) => { const lost = i === 2 && s.off > .4, here = s.node === i && !(i === 2 && s.swap); d(lost ? "lost" : here ? "busy" : "", lost ? 0 : here ? s.work : 0); });
      const mine = s.node === 2 && s.swap; standby(s.swap || s.kv > 0 ? "busy" : "", mine ? s.work : s.swap ? 0 : s.kv); shadow(s.ok > .5 ? "good" : s.shadow > .2 ? "busy" : "", s.ok > 0 ? 1 : s.shadow);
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
    const isl = n.map((p, i) => block(g, [...p, w, h], "Worker " + (i + 1), "stage", 4));
    const cg = el("g", { class: "client" }, g); el("rect", { class: "box", x: cx, y: cy, width: cw, height: ch }, cg); el("text", { class: "name", x: cx + 20, y: cy + 36, text: "Safe average" }, cg); el("text", { class: "note", x: cx + cw - 20, y: cy + 35, "text-anchor": "end", text: "Local-SGD" }, cg); el("path", { class: "hair", d: `M${cx + 20} ${cy + 54}H${cx + cw - 20}` }, cg);
    const size = tall ? 19 : 23, my = cy + 74, cells = Array.from({ length: 36 }, (_, i) => el("rect", { class: "cell", x: cx + 20 + (i % 6) * size, y: my + Math.floor(i / 6) * size, width: size - 3, height: size - 3 }, cg));
    const bx = cx + 20 + size * 6 + (tall ? 22 : 40), bw = cx + cw - 20 - bx, base = my + size * 6 - 34, step = bw / LOSS.length, bars = LOSS.map((v, i) => { el("rect", { class: "slot", x: bx + i * step, y: base - 2, width: step - 5, height: 2 }, cg); return el("rect", { class: "fill", x: bx + i * step, y: base, width: step - 5, height: 0 }, cg); });
    el("path", { class: "hair", d: `M${bx} ${base + 24}H${bx + bw - 5}` }, cg); const chain = LOSS.map((_, i) => el("rect", { class: "link-cell", x: bx + i * step + (step - 5) / 2 - 7, y: base + 17, width: 14, height: 14 }, cg));
    if (tall) el("text", { class: "note", x: cx + 20, y: cy + ch - 18, text: "BLAKE3" }, cg);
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

(() => {
  document.documentElement.classList.add("js"); PU.nav();
  const show = document.querySelector(".show .scene"); if (show) PU.play(show, schematic(show));
  const rig = document.querySelector(".rig .scene"); if (rig) { const draw = schematic(rig, 0); PU.steps((i, s) => draw(0, s)); }
})();
