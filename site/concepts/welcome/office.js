// The office. Turns the feed (office-feed.js) into rooms, desks and people walking around.
// Nothing here knows a model, a stage list or a head count: rooms grow with the data, and unknown names get a generated look.
(() => {
  const host = document.querySelector("[data-office]"); if (!host) return;
  const $ = s => host.querySelector(s), canvas = $("canvas"), ctx = canvas.getContext("2d");
  const calm = matchMedia("(prefers-reduced-motion:reduce)").matches;
  const FONT = '"IBM Plex Sans",Arial,sans-serif';
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v)), hash = s => { let h = 2166136261; for (const c of String(s)) h = Math.imul(h ^ c.codePointAt(0), 16777619); return h >>> 0; };

  // ---------- Colors
  const LIGHT = { bg: "#0f62fe", floor: "#edf5ff", tile: "#dfebff", street: "#a6c8ff", mark: "#78a9ff", slab: "#0043ce", wall: "#ffffff", desk: "#ffffff", leg: "#4589ff", dark: "#001d6c", screen: "#001141", paint: "#78a9ff", lawn: "#d0e2ff", plant: "#24a148", pot: "#0043ce", shadow: "rgba(0,29,108,.18)", bubble: "#ffffff", ink: "#161616", soft: "#525252" };
  const DARK = { bg: "#000f3d", floor: "#0b2a78", tile: "#0e3189", street: "#001d5e", mark: "#1f4fb8", slab: "#000926", wall: "#2456c7", desk: "#4b7de8", leg: "#16398f", dark: "#000926", screen: "#00061c", paint: "#3f73dd", lawn: "#0a2468", plant: "#198038", pot: "#78a9ff", shadow: "rgba(0,0,0,.35)", bubble: "#f4f8ff", ink: "#161616", soft: "#525252" };
  let C = LIGHT, themeKey = "light";
  const shades = new Map(), shade = (hex, by) => { // by < 0 darkens, by > 0 lightens
    const k = hex + by; let v = shades.get(k);
    if (!v) { const n = parseInt(hex.slice(1), 16), to = by < 0 ? 0 : 255, f = Math.abs(by); v = "#" + [16, 8, 0].map(s => Math.round(((n >> s) & 255) * (1 - f) + to * f).toString(16).padStart(2, "0")).join(""); shades.set(k, v); }
    return v;
  };

  // ---------- Who looks like what. First matching rule wins; anything new gets a stable color from its own name.
  const LOOKS = [
    [/hermes/, { shirt: "#8a3ffc", trim: "#f1c21b", face: "#ffe08a", cape: "#6929c4", hat: "wings" }],
    [/redteam|uncensored/, { shirt: "#da1e28", trim: "#750e13", face: "#ff8389", hat: "hood" }],
    [/astra/, { shirt: "#f1c21b", trim: "#b28600", face: "#ffe28a", hat: "star" }],
    [/neon/, { shirt: "#08bdba", trim: "#005d5d", face: "#3ddbd9", hat: "visor" }],
    [/deepseek/, { shirt: "#e8eaff", trim: "#4f46c8", face: "#a5b4ff", hat: "glasses" }],
  ];
  const HUES = ["#ff832b", "#ee5396", "#a56eff", "#24a148", "#33b1ff", "#d12771", "#009d9a", "#8a3800", "#6fdc8c", "#ba4e00"], SKIN = ["#ffd9b8", "#f0b98d", "#c98a5e", "#8f5a3a", "#5e3a26"], HAIR = ["#2b1a12", "#5b3a1e", "#a8632a", "#d9a441", "#1c1c28", "#b9b9c4"];
  const looks = new Map();
  function lookOf(a) {
    const key = a.kind === "human_contributor" ? "human:" + a.actor_id : a.kind === "ai_redteam" ? "redteam" : `${a.avatar_theme || ""} ${a.model_badge || a.label || ""}`.toLowerCase();
    let l = looks.get(key); if (l) return l;
    const h = hash(key), hue = HUES[h % HUES.length];
    // People share a limited wardrobe so a thousand of them still fit in the sprite cache.
    if (key.startsWith("human:")) { const skin = h % 5, hair = (h >>> 4) % 6, shirt = (h >>> 9) % HUES.length, cut = (h >>> 14) % 3; l = { id: `h${skin}${hair}${shirt}${cut}`, human: true, skin: SKIN[skin], hair: HAIR[hair], shirt: HUES[shirt], trim: shade(HUES[shirt], -.3), hat: ["", "bun", "cap"][cut] }; }
    else l = { ...(LOOKS.find(r => r[0].test(key))?.[1] || { shirt: hue, trim: shade(hue, -.35), face: shade(hue, .55), hat: "antenna" }) };
    l.id ||= key; l.color = l.shirt === "#e8eaff" ? "#6f66e8" : l.shirt; looks.set(key, l); return l;
  }

  // ---------- Isometric drawing. One tile is 64 by 32 at zoom 1; x runs down-right, y runs down-left, z is up.
  const U = 32, sx = (x, y) => (x - y) * U, sy = (x, y, z = 0) => (x + y) * U / 2 - z * U;
  const poly = (g, color, ...p) => { g.fillStyle = color; g.beginPath(); for (let i = 0; i < p.length; i += 3) g[i ? "lineTo" : "moveTo"](sx(p[i], p[i + 1]), sy(p[i], p[i + 1], p[i + 2])); g.closePath(); g.fill(); };
  function box(g, x, y, z, w, d, h, color, left = -.12, right = -.26) {
    const X = x + w, Y = y + d, Z = z + h;
    poly(g, shade(color, left), x, Y, z, X, Y, z, X, Y, Z, x, Y, Z);
    poly(g, shade(color, right), X, y, z, X, Y, z, X, Y, Z, X, y, Z);
    poly(g, color, x, y, Z, X, y, Z, X, Y, Z, x, Y, Z);
  }
  const rectY = (g, color, y, x, X, z, Z) => poly(g, color, x, y, z, X, y, z, X, y, Z, x, y, Z); // on a face looking toward +y
  const rectX = (g, color, x, y, Y, z, Z) => poly(g, color, x, y, z, x, Y, z, x, Y, Z, x, y, Z); // on a face looking toward +x
  /** Draws in flat coordinates on a surface: "floor", or a wall facing "y" or "x". Units are hundredths of a tile. */
  function onto(g, plane, x, y, z, draw) {
    const k = .01; g.save(); g.translate(sx(x, y), sy(x, y, z));
    if (plane === "floor") g.transform(U * k, U / 2 * k, -U * k, U / 2 * k, 0, 0); else if (plane === "y") g.transform(U * k, U / 2 * k, 0, U * k, 0, 0); else g.transform(U * k, -U / 2 * k, 0, U * k, 0, 0);
    draw(g); g.restore();
  }

  // Sprites: everything repeated is drawn once per size and theme, then copied.
  const sprites = new Map();
  function sprite(key, half, up, down, draw) {
    const k = `${key}|${level}|${themeKey}`; let s = sprites.get(k);
    if (!s) {
      const c = document.createElement("canvas"); c.width = Math.ceil(half * 2 * level); c.height = Math.ceil((up + down) * level);
      const g = c.getContext("2d"); g.setTransform(level, 0, 0, level, half * level, up * level); draw(g);
      s = { c, half, up, w: half * 2, h: up + down }; if (sprites.size > 4000) sprites.clear(); sprites.set(k, s);
    }
    return s;
  }
  const put = (s, x, y) => ctx.drawImage(s.c, x - s.half, y - s.up, s.w, s.h);

  // ---------- Characters. AI agents have screens for faces, people have faces. Drawn facing +y (or away), mirrored for x.
  function drawPerson(g, l, back, pose, f) {
    const sit = pose === "sit" || pose === "type", dz = sit ? -.12 : 0, swing = pose === "walk" ? (f % 2 ? (f === 1 ? .11 : -.11) : 0) : 0, B = (x, y, z, w, d, h, c) => box(g, x, y, z + dz, w, d, h, c);
    const pants = l.human ? "#27396b" : shade(l.trim, -.15), arm = l.human ? l.skin : l.trim, skull = l.human ? l.skin : l.hat === "hood" ? l.shirt : "#f4f4f4";
    const cape = () => { B(-.2, back ? .13 : -.2, .1, .4, .06, .56, l.cape); };
    if (!sit) { B(-.16, -.09 + swing, 0, .13, .18, .3, pants); B(.03, -.09 - swing, 0, .13, .18, .3, pants); }
    if (l.cape && !back) cape();
    const reach = pose === "type" ? (back ? -.16 : .14) : 0, tap = pose === "type" ? (f % 2 ? .05 : 0) : 0;
    B(-.31, -.08 + swing * -.8 + reach, .32 + tap, .1, .17, .3, arm);
    B(-.21, -.13, .28, .42, .26, .38, l.shirt); if (!back) rectY(g, l.trim, .13, -.03, .03, .3 + dz, .66 + dz);
    if (l.cape && back) cape();
    B(.21, -.08 + swing * .8 + reach, .32 + (pose === "type" ? .05 - tap : 0), .1, .17, .3, arm);
    const z = .66, W = .25, D = .21; // the head
    if (l.hat === "wings") { B(-W - .08, -.14, z + .3, .08, .14, .34, "#ffffff"); B(-W - .06, -.02, z + .24, .06, .12, .2, "#ffffff"); }
    B(-W, -D, z, W * 2, D * 2, .44, skull);
    if (l.human) {
      B(-W - .01, -D - .01, z + .36, W * 2 + .02, D * 2 + .02, .13, l.hair); rectX(g, shade(l.hair, -.2), W + .01, -D, D * .15, z + .12 + dz, z + .4 + dz);
      if (back) rectY(g, l.hair, D + .005, -W, W, z + .1 + dz, z + .4 + dz); else { const open = f === 9 ? .02 : .09; for (const e of [-.12, .07]) rectY(g, "#161616", D, e, e + .06, z + .14 + dz, z + .14 + open + dz); }
      if (l.hat === "bun") B(-.09, -.09, z + .48, .18, .18, .14, l.hair);
      if (l.hat === "cap") { B(-W - .02, -D - .02, z + .34, W * 2 + .04, D * 2 + .04, .16, l.trim); if (!back) B(-W, D, z + .34, W * 2, .13, .04, l.trim); }
      return;
    }
    if (!back) {
      rectY(g, "#0b1026", D, -W + .05, W - .05, z + .08 + dz, z + .37 + dz);
      const open = f === 9 ? .025 : .12; if (l.hat === "visor") rectY(g, l.face, D, -W + .08, W - .08, z + .19 + dz, z + .19 + Math.min(open, .1) + dz); else for (const e of [-.13, .05]) rectY(g, l.face, D, e, e + .08, z + .17 + dz, z + .17 + open + dz);
      if (l.hat === "glasses") { rectY(g, l.trim, D + .01, -.17, .17, z + .3 + dz, z + .33 + dz); }
    } else rectY(g, shade(skull, -.3), D, -.12, .12, z + .14 + dz, z + .18 + dz);
    if (l.hat === "wings") { B(-W, -D, z + .44, W * 2, D * 2, .08, l.trim); B(-.12, -.1, z + .52, .24, .2, .07, l.trim); B(W, -.16, z + .3, .08, .14, .38, "#ffffff"); B(W, -.02, z + .24, .07, .12, .24, "#ffffff"); }
    if (l.hat === "star") { B(-.02, -.02, z + .44, .04, .04, .14, l.trim); B(-.08, -.08, z + .56, .16, .16, .15, l.shirt); }
    if (l.hat === "visor") B(-W, -D, z + .44, W * 2, D * 2, .05, l.shirt);
    if (l.hat === "hood") B(-W + .04, -D + .02, z + .44, W * 2 - .1, D * 2 - .08, .08, l.shirt);
    if (l.hat === "glasses") B(-W, -D, z + .44, W * 2, D * 2, .06, l.trim);
    if (l.hat === "antenna") { B(-.02, -.02, z + .44, .04, .04, .16, "#8d8d8d"); B(-.05, -.05, z + .6, .1, .1, .1, l.shirt); }
  }
  /** face: 0 +x, 1 +y, 2 -x, 3 -y */
  function putPerson(l, face, pose, f, x, y) {
    const back = face >= 2, mirror = face % 2 === 0, s = sprite(`p|${l.id}|${back}|${pose}|${f}`, 26, 52, 14, g => drawPerson(g, l, back, pose, f));
    if (!mirror) return put(s, x, y);
    ctx.save(); ctx.translate(x, y); ctx.scale(-1, 1); put(s, 0, 0); ctx.restore();
  }

  // ---------- Furniture
  const F = {
    desk(g, o) { // two tiles wide; the person sits behind it, facing us
      box(g, .1, .2, 0, .1, .6, .5, C.leg); box(g, 1.8, .2, 0, .1, .6, .5, C.leg); box(g, 0, .1, .5, 2, .8, .08, C.desk);
      if (o.bare) return;
      box(g, .62, .5, .58, .16, .12, .06, "#8d8d8d"); box(g, .3, .52, .64, .8, .07, .46, C.dark); if (o.glow) rectY(g, o.glow, .6, .62, .78, .82, .92);
      box(g, 1.45, .3, .58, .14, .14, .14, o.mug || "#ff832b");
    },
    small(g, o) { box(g, .08, .12, 0, .08, .5, .42, C.leg); box(g, 1.24, .12, 0, .08, .5, .42, C.leg); box(g, 0, .06, .42, 1.4, .62, .07, C.desk); if (!o.bare) { box(g, .25, .4, .49, .56, .05, .34, C.dark); if (o.glow) rectY(g, o.glow, .455, .48, .58, .62, .7); } },
    chair(g) { box(g, -.22, -.22, .1, .44, .44, .16, C.dark); box(g, -.22, -.28, .26, .44, .08, .4, C.dark); },
    plant(g) { box(g, -.18, -.18, 0, .36, .36, .3, C.pot); for (const [x, y, z, s] of [[-.26, -.26, .3, .34], [-.02, -.2, .42, .3], [-.2, 0, .5, .3], [-.12, -.12, .74, .26]]) box(g, x, y, z, s, s, s, C.plant); },
    couch(g) { box(g, 0, 0, 0, 2.6, .9, .3, "#ff7eb6"); box(g, 0, 0, .3, 2.6, .25, .4, "#ff7eb6"); box(g, 0, .25, .3, .25, .65, .2, "#ee5396"); box(g, 2.35, .25, .3, .25, .65, .2, "#ee5396"); },
    coffee(g) { box(g, 0, 0, 0, 1.6, .7, .62, C.desk); box(g, .2, .1, .62, .5, .45, .6, "#393939"); rectY(g, "#ff8389", .551, .3, .4, 1.02, 1.1); box(g, .34, .5, .62, .14, .12, .12, "#ffffff"); for (let i = 0; i < 3; i++) box(g, .9 + i * .2, .25, .62, .13, .13, .13, HUES[i]); },
    booth(g) { box(g, 0, 0, 0, 1.3, 1.3, .1, C.dark); box(g, 0, 0, .1, .12, 1.3, 1.9, "#24a148"); box(g, .12, 0, .1, 1.18, .12, 1.9, "#24a148"); box(g, .14, .5, .9, .14, .3, .4, "#ffffff"); box(g, 0, 0, 2, 1.3, 1.3, .2, "#198038"); },
    console(g) { box(g, 0, 0, 0, 2.6, .8, .7, C.dark); box(g, .1, .05, .7, 2.4, .12, .75, C.dark); box(g, 1.05, .4, .7, .5, .28, .08, "#f1c21b"); box(g, 1.17, .46, .78, .26, .16, .08, "#da1e28"); },
    rack(g) { box(g, 0, 0, 0, .8, .8, 1.5, "#262626"); for (let i = 0; i < 5; i++) { rectY(g, "#525252", .8, .08, .72, .18 + i * .26, .34 + i * .26); rectY(g, i % 2 ? "#42be65" : "#ff8389", .801, .6, .68, .22 + i * .26, .29 + i * .26); } },
    shelf(g, o) { box(g, 0, 0, 0, 2.4, .4, 1.7, C.leg); for (let r = 0; r < 3; r++) { rectY(g, C.dark, .4, .1, 2.3, .15 + r * .5, .55 + r * .5); for (let i = 0; i < 12; i++) if (r * 12 + i < o.n) rectY(g, HUES[hash(`${r}${i}`) % HUES.length], .401, .14 + i * .178, .27 + i * .178, .15 + r * .5, .44 + r * .5 + (i * 7 % 3) * .03); } },
    sign(g) { box(g, -.04, -.04, 0, .08, .08, .7, "#8d8d8d"); box(g, -.35, 0, .55, .7, .06, .4, "#f1c21b"); },
  };
  const spriteBox = { desk: [70, 60, 60], small: [60, 50, 44], chair: [24, 36, 20], plant: [30, 44, 18], couch: [100, 40, 60], coffee: [66, 56, 44], booth: [60, 84, 50], console: [100, 60, 64], rack: [40, 60, 34], shelf: [90, 70, 50], sign: [24, 40, 16] };

  // ---------- The floor plan. HQ never moves; every other room starts at a fixed corner and grows away from it.
  let world = null, planKey = "";
  const slots = new Map(), seats = new Map(); // which pod each job has, which desk each contributor has: kept while they are here
  const slotAt = i => { let cols = 3, rows = 2; const out = []; for (let c = 0; c < cols; c++) for (let r = 0; r < rows; r++) out.push([c, r]); while (out.length <= i) { if (cols <= rows * 1.5) { for (let r = 0; r < rows; r++) out.push([cols, r]); cols++; } else { for (let c = 0; c < cols; c++) out.push([c, rows]); rows++; } } return out[i]; };
  const claim = (map, ids, limit = Infinity) => { const live = new Set(ids); for (const k of map.keys()) if (!live.has(k)) map.delete(k); const used = new Set(map.values()); let n = 0; for (const k of ids) if (!map.has(k)) { while (used.has(n)) n++; if (n >= limit) break; map.set(k, n); used.add(n); } };
  const short = name => name.includes(":") ? name.split(":")[0].slice(0, 12) : name.length > 14 ? name.slice(0, 13) + "…" : name;

  function plan(snapshot, people) {
    const desks = snapshot.desks, cfg = snapshot.office_config || {};
    claim(slots, desks.map(d => d.desk_id));
    const crowd = people?.people || [], towns = new Map();
    for (const m of cfg.milestones || []) towns.set(m.name, { name: m.name, open: m.open || 0, closed: m.closed || 0, url: m.github_url, people: [] });
    for (const p of crowd) { const n = p.district || "Everywhere else"; if (!towns.has(n)) towns.set(n, { name: n, open: 0, closed: 0, people: [] }); towns.get(n).people.push(p); }
    if (!towns.size) towns.set("Contributors", { name: "Contributors", open: 6, closed: 0, people: [] });
    const spots = Math.max(5, ...[...slots.values()].map(v => v)) + 1, cap = Math.max(6, cfg.builder_hosts?.reduce((n, h) => n + (h.hard_cap || 0), 0) || 0, spots);
    let cols = 0, rows = 0; for (let i = 0; i < cap; i++) { const [c, r] = slotAt(i); cols = Math.max(cols, c + 1); rows = Math.max(rows, r + 1); }
    const list = [...towns.values()].sort((a, b) => a.name.localeCompare(b.name, "en", { numeric: true }));
    for (const t of list) { if (!seats.has(t.name)) seats.set(t.name, new Map()); claim(seats.get(t.name), t.people.map(p => p.actor_id)); t.desks = Math.max(8, ...[...seats.get(t.name).values()].map(v => v + 1), Math.min(t.people.length + t.open, t.people.length + 8)); t.desks = Math.ceil(t.desks / 6) * 6; }
    const key = JSON.stringify([cols, rows, list.map(t => [t.name, t.desks])]); if (key === planKey) { world.towns.forEach((t, i) => Object.assign(t, list[i], { x: t.x, y: t.y, w: t.w, d: t.d })); return; }
    planKey = key;

    const w = { rooms: [], items: [], blocked: new Set(), cuts: new Set(), towns: list, cols, rows };
    const block = (x, y, W = 1, D = 1) => { for (let i = x; i < x + W; i++) for (let j = y; j < y + D; j++) w.blocked.add(`${i},${j}`); };
    const item = (kind, x, y, o = {}, k = 0) => w.items.push({ kind, x, y, o, k: x + y + k, key: kind + JSON.stringify(o) });
    const room = (id, name, x, y, W, D, o = {}) => { const r = { id, name, x, y, w: W, d: D, ...o }; w.rooms.push(r); if (!o.open) { wall("y", x, y, W); wall("x", x, y, D); } return r; };
    const wall = (axis, x, y, n) => { for (let i = 0; i < n; i++) { w.cuts.add(axis === "y" ? `${x + i},${y},n` : `${x},${y + i},w`); w.items.push({ wall: axis, x: axis === "y" ? x + i : x, y: axis === "y" ? y : y + i, k: x + y + i - .5 }); } };

    // Head office
    const hq = room("hq", "Head office", 0, 0, 14, 12); hq.letter = [2.4, 9.6, 1.5];
    item("desk", 5, 6, { glow: "#8a3ffc", mug: "#8a3ffc" }, 1.5); block(5, 6, 2); item("chair", 5.75, 5.45);
    item("console", 10.6, .4, {}, 1.2); block(10, 0, 4); item("booth", .4, 9.3, {}, 1.2); block(0, 9, 2, 2);
    item("couch", 10.6, 7.3, {}, 1); block(10, 7, 3); item("coffee", 11.4, 4.2, {}, .8); block(11, 4, 2); item("plant", 13.4, 11.4); item("plant", .6, .7); item("plant", 9.7, .6); block(13, 11); block(0, 0); block(9, 0);
    // Build floor: one pod per job
    const W = Math.max(18, cols * 6 + 1), north = 12 - rows * 6, b = room("build", "Build floor", 17, north, W, rows * 6 + 3); b.letter = [17.8, 12.5, 1.6];
    w.pod = i => { const [c, r] = slotAt(i); return { x: 18 + c * 6, y: 6 - r * 6 }; };
    for (let i = 0; i < cols * rows; i++) { const p = w.pod(i); w.items.push({ pod: i, x: p.x, y: p.y, k: p.x + p.y + 2 }); for (const s of [0, 2]) { item("desk", p.x + s + .5, p.y + 2, { pod: 1 }, 1.5); } item("chair", p.x + 1.4, p.y + 1.5); item("chair", p.x + 3.5, p.y + 1.5); block(p.x, p.y + 2, 5); for (let j = 0; j < 5; j++) w.cuts.add(`${p.x + j},${p.y},n`); }
    for (const i of w.items) if (i.wall === "y" && i.y === 0 && i.x >= 1 && i.x < 10) Object.assign(i, { show: "status", part: i.x - 1 }); else if (i.wall === "x" && i.x === 0 && i.y >= 2 && i.y < 8) Object.assign(i, { show: "todo", part: 7 - i.y });
    // Labs
    const s = room("security", "Security lab", -14, -2, 11, 7); s.letter = [-13.4, 3.3, 1];
    item("rack", -13.6, -1.6, {}, .8); item("rack", -12.6, -1.6, {}, .8); block(-14, -2, 3); for (let i = 0; i < 2; i++) { item("desk", -11 + i * 3.5, 1, { glow: "#da1e28", mug: "#da1e28" }, 1.5); block(Math.floor(-11 + i * 3.5), 1, 3); item("chair", -10.1 + i * 3.5, .5); } item("plant", -3.5, -1.4); block(-4, -2);
    for (const i of w.items) if (i.wall === "y" && i.y === -2 && i.x >= -11 && i.x < -5) Object.assign(i, { show: "shields", part: i.x + 11 });
    const l = room("research", "Research lab", -14, 6, 11, 8); l.letter = [-13.4, 12.2, 1];
    w.items.push({ shelf: 1, x: -13.5, y: 6.25, k: -5.5 }, { shelf: 2, x: -10.9, y: 6.25, k: -2.9 }); block(-14, 6, 6); for (let i = 0; i < 2; i++) { item("desk", -11 + i * 3.5, 9, { glow: "#6f66e8", mug: "#33b1ff" }, 1.5); block(Math.floor(-11 + i * 3.5), 9, 3); item("chair", -10.1 + i * 3.5, 8.5); } item("plant", -3.5, 13.4); block(-4, 13);
    // Contributors: one district per milestone
    let x = -14; for (const t of list) {
      const across = Math.max(5, Math.ceil(Math.sqrt(t.desks * 1.5) / 1.15)); t.w = across * 2 + 2; t.d = Math.ceil(t.desks / across) * 3 + 4; t.x = x; t.y = 18; t.across = across;
      const r = room("town", short(t.name), x, 18, t.w, t.d, { open: true, town: t }); r.letter = [x + .8, 18.5, 1.7]; x += t.w + 2;
      t.seat = i => ({ x: t.x + 1 + i % across * 2, y: t.y + 3 + Math.floor(i / across) * 3 });
      for (let i = 0; i < t.desks; i++) { const p = t.seat(i); w.items.push({ kind: "small", town: t, seat: i, x: p.x, y: p.y + 1, o: {}, k: p.x + p.y + 2, key: "small" }); block(p.x, p.y + 1, 1); }
    }
    const right = Math.max(17 + W, x - 2); w.street = { x: -14, y: 15, w: right + 14, d: 2 }; w.halls = [{ x: -3, y: -2, w: 3, d: 17 }, { x: 14, y: 0, w: 3, d: 15 }, { x: 0, y: 12, w: 14, d: 3 }, { x: -14, y: 14, w: 11, d: 1 }];
    w.box = { x0: -15, y0: Math.min(-3, north) - 1, x1: Math.max(right, x) + 1, y1: Math.max(...list.map(t => t.y + t.d)) + 2 };
    w.items.sort((a, c) => a.k - c.k);
    w.stations = {
      "ops-wall": [5.5, 2, 3], "release-console": [11.8, 1.7, 3], comms: [2.5, 9.9, 2], "backlog-board": [1.4, 5, 2], "command-hq": [5.9, 5.5, 1, "sit"], "research-lab": [-8.5, 10.6, 3], "security-lab": [-8, 2.7, 3],
    };
    w.lounge = [[10.5, 8.6, 1], [12.5, 8.7, 2], [11.6, 5.4, 3], [13.4, 6, 2], [9.4, 7.5, 0], [9.5, 4.6, 0], [8.7, 10.4, 0], [12, 10.2, 3]];
    w.security = [[-10.1, .55, 1, "sit"], [-6.6, .55, 1, "sit"], [-8.4, 3.4, 1], [-5, 3.4, 1]]; w.research = [[-10.1, 8.55, 1, "sit"], [-6.6, 8.55, 1, "sit"], [-8.4, 11.4, 1], [-5, 11.4, 1]];
    world = w;
    for (const a of cast.values()) { a.path = []; const t = a.target; if (t && (w.blocked.has(`${Math.floor(a.x)},${Math.floor(a.y)}`) || a.human)) { a.goal = ""; if (a.human) a.placed = false; } }
  }

  // ---------- Finding a way around the furniture (A* over tiles, never through a wall or across a desk corner)
  function route(from, to) {
    const { box: b, blocked, cuts } = world, W = b.x1 - b.x0 + 1, id = (x, y) => (y - b.y0) * W + x - b.x0, sxy = [Math.floor(from.x), Math.floor(from.y)], exy = [Math.floor(to.x), Math.floor(to.y)], goal = id(...exy);
    const free = (x, y) => x >= b.x0 && y >= b.y0 && x <= b.x1 && y <= b.y1 && (id(x, y) === goal || !blocked.has(`${x},${y}`));
    const step = (x, y, dx, dy) => free(x + dx, y + dy) && !(dy === -1 && cuts.has(`${x},${y},n`)) && !(dy === 1 && cuts.has(`${x},${y + 1},n`)) && !(dx === -1 && cuts.has(`${x},${y},w`)) && !(dx === 1 && cuts.has(`${x + 1},${y},w`));
    const cost = new Map([[id(...sxy), 0]]), came = new Map(), heap = [[0, ...sxy]], guess = (x, y) => { const a = Math.abs(x - exy[0]), c = Math.abs(y - exy[1]); return Math.max(a, c) + .41 * Math.min(a, c); };
    const push = n => { heap.push(n); let i = heap.length - 1; while (i && heap[i][0] < heap[i - 1 >> 1][0]) { [heap[i], heap[i - 1 >> 1]] = [heap[i - 1 >> 1], heap[i]]; i = i - 1 >> 1; } };
    const pop = () => { const top = heap[0], end = heap.pop(); if (heap.length) { heap[0] = end; let i = 0; for (;;) { let c = 2 * i + 1; if (c >= heap.length) break; if (c + 1 < heap.length && heap[c + 1][0] < heap[c][0]) c++; if (heap[i][0] <= heap[c][0]) break; [heap[i], heap[c]] = [heap[c], heap[i]]; i = c; } } return top; };
    for (let n = 0; heap.length && n < 40000; n++) {
      const [, x, y] = pop(), here = id(x, y);
      if (here === goal) { const path = [{ x: to.x, y: to.y }]; let k = came.get(here); while (k !== undefined && came.has(k)) { path.push({ x: k % W + b.x0 + .5, y: Math.floor(k / W) + b.y0 + .5 }); k = came.get(k); } return path.reverse(); }
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
        if (!dx && !dy) continue;
        if (dx && dy ? !(step(x, y, dx, 0) && step(x, y, 0, dy) && step(x + dx, y, 0, dy) && step(x, y + dy, dx, 0)) : !step(x, y, dx, dy)) continue;
        const k = id(x + dx, y + dy), c = cost.get(here) + (dx && dy ? 1.41 : 1);
        if (c < (cost.get(k) ?? Infinity)) { cost.set(k, c); came.set(k, here); push([c + guess(x + dx, y + dy), x + dx, y + dy]); }
      }
    }
    return [{ x: to.x, y: to.y }];
  }

  // ---------- Everyone in the building
  const cast = new Map(); let data = null, clock = 0, first = true, seen = new Set();
  const DOOR = { x: 15.5, y: 16 }; // people come and go by the street
  const idleSpot = (a, spots) => spots[[...cast.values()].filter(o => o.kind === a.kind && !o.leaving).indexOf(a) % spots.length] || spots[0];
  const asSpot = s => ({ x: s[0], y: s[1], face: s[2], sit: s[3] === "sit" });

  function spotFor(a) {
    const d = a.d, pod = d.current_target_desk && slots.has(d.current_target_desk) ? world.pod(slots.get(d.current_target_desk)) : null;
    if (a.human) { const t = world.towns.find(t => t.name === (d.district || "Everywhere else")), i = t && seats.get(t.name)?.get(d.actor_id); if (i === undefined || !t) return null; const p = t.seat(i); return { x: p.x + .55, y: p.y + .55, face: 1, sit: true }; }
    if (d.kind === "orchestrator") {
      const rank = [...cast.values()].filter(o => o.kind === "orchestrator").indexOf(a), side = Math.max(0, rank) * .8;
      if (d.zone && world.stations[d.zone]) { const s = asSpot(world.stations[d.zone]); s.x += side; return s; }
      if (pod) return { x: pod.x + 2.5 + side * .5, y: pod.y + 1.35, face: 1 };
      const s = asSpot(world.stations["command-hq"]); if (rank > 0) { s.x += 2 + side; s.sit = false; } return s;
    }
    if (pod) {
      if (d.kind === "ai_author" || d.kind === "ai_docs") return { x: pod.x + 1.4, y: pod.y + 1.55, face: 1, sit: true };
      const rest = [...cast.values()].filter(o => o.d.current_target_desk === d.current_target_desk && !["orchestrator", "ai_author", "ai_docs"].includes(o.kind)), i = Math.max(0, rest.indexOf(a));
      return i ? { x: pod.x + i, y: pod.y + 3.5, face: 3 } : { x: pod.x + 3.5, y: pod.y + 1.55, face: 1, sit: true };
    }
    return asSpot(idleSpot(a, d.kind === "ai_redteam" || d.home_zone === "security-lab" ? world.security : d.kind === "ai_researcher" || d.home_zone === "research-lab" ? world.research : world.lounge));
  }
  function send(a) {
    const spot = a.leaving ? { ...DOOR, face: 1 } : spotFor(a); if (!spot) return;
    const goal = `${spot.x},${spot.y}`; if (goal === a.goal) { a.target = spot; return; }
    a.goal = goal; a.target = spot; a.since = clock;
    const far = a.human && [...cast.values()].filter(o => o.human && o.path.length).length > 40;
    if (!a.placed || calm || far) { a.x = spot.x; a.y = spot.y; a.path = []; a.placed = true; a.face = spot.face; return; }
    a.path = route(a, spot); a.speed = a.path.length > 26 ? 5.2 : 2.9;
  }
  function meet(d, human) {
    let a = cast.get(d.actor_id);
    if (!a) { a = { id: d.actor_id, human, x: DOOR.x, y: DOOR.y, face: 3, path: [], goal: "", alpha: first ? 1 : 0, placed: !first, beat: hash(d.actor_id) % 1000 / 100, since: clock, lift: 0 }; cast.set(a.id, a); }
    a.d = human ? { ...d, kind: "human_contributor" } : d; a.kind = a.d.kind; a.look = lookOf(a.d); a.leaving = false; return a;
  }
  function update(feed) {
    data = feed; const s = feed.snapshot, off = feed.mode === "offline"; if (!s) return;
    const here = new Set(), folk = [];
    for (const d of s.actors) { here.add(d.actor_id); folk.push(meet(off ? { ...d, state: "idle", action_summary: "Offline", zone: undefined, current_target_desk: undefined } : d, false)); }
    for (const p of feed.people?.people || []) if (!here.has(p.actor_id)) { here.add(p.actor_id); folk.push(meet(p, true)); }
    for (const a of cast.values()) if (!here.has(a.id) && !a.leaving) { a.leaving = true; if (calm || a.human) cast.delete(a.id); else send(a); }
    plan(s, feed.people);
    // Hermes finishes a visit before starting the next one, so quick commands are still visible.
    for (const a of folk) if (a.kind === "orchestrator" && a.placed && (a.path.length || clock - a.since < 2.5) && !calm) a.wants = true; else send(a);
    for (const e of [...(s.recent_events || [])].reverse()) if (!seen.has(e.id)) { seen.add(e.id); if (!first && !off) celebrate(e); }
    if (seen.size > 2000) seen = new Set((s.recent_events || []).map(e => e.id));
    first = false; panel(); if (!moved) goTo(home(), true); dirty = true;
  }

  // ---------- Moments: confetti for a merge, sparks for a bounce
  const bits = [], CONFETTI = ["#f1c21b", "#ff7eb6", "#42be65", "#ffffff", "#a56eff", "#ff832b"];
  function celebrate(e) {
    if (calm) return; const spots = []; if (e.desk_id && slots.has(e.desk_id)) { const p = world.pod(slots.get(e.desk_id)); spots.push([p.x + 2.5, p.y + 1.5]); }
    if (e.type === "merge") spots.push([11.8, 1]); else if (e.type !== "bounce" && e.type !== "exploit") return;
    for (const [x, y] of spots) for (let i = 0; i < (e.type === "merge" ? 90 : 26); i++) bits.push({ x: sx(x, y), y: sy(x, y, 1.2), vx: (Math.random() - .5) * 190, vy: -90 - Math.random() * 190, c: e.type === "merge" ? CONFETTI[i % 6] : i % 2 ? "#da1e28" : "#ffb3b8", t: 1.6 + Math.random() * .9, r: Math.random() * 6 });
  }

  // The cat. The only one in the building who isn't in the feed.
  const cat = { x: 7.5, y: 13.5, path: [], face: 1, until: 3 };
  const drawCat = (g, walk, back) => { const c = "#ff832b", d = "#ba4e00", s = walk === 1 ? .04 : 0; box(g, -.09, -.24 + s, 0, .06, .06, .12, d); box(g, .05, -.24 - s, 0, .06, .06, .12, d); if (back) { box(g, -.1, -.38, .22, .2, .18, .2, c); box(g, -.1, -.34, .42, .06, .06, .08, d); box(g, .04, -.34, .42, .06, .06, .08, d); } box(g, -.11, -.26, .1, .22, .5, .19, c); box(g, -.09, .14 - s, 0, .06, .06, .12, d); box(g, .05, .14 + s, 0, .06, .06, .12, d); if (back) box(g, -.03, .24, .22, .06, .06, .34, d); else { box(g, -.03, -.3, .24, .06, .06, .32, d); box(g, -.13, .16, .2, .26, .2, .22, c); box(g, -.12, .22, .42, .07, .06, .08, d); box(g, .05, .22, .42, .07, .06, .08, d); rectY(g, "#161616", .36, -.08, -.04, .29, .35); rectY(g, "#161616", .36, .04, .08, .29, .35); } };

  function move(a, dt, speed) {
    let left = speed * dt; a.stride = (a.stride || 0) + left;
    while (left > 0 && a.path.length) { const p = a.path[0], dx = p.x - a.x, dy = p.y - a.y, n = Math.hypot(dx, dy); if (n > .01) a.face = Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 0 : 2) : dy > 0 ? 1 : 3; if (n <= left) { a.x = p.x; a.y = p.y; a.path.shift(); left -= n; } else { a.x += dx / n * left; a.y += dy / n * left; left = 0; } }
  }
  function tick(dt) {
    clock += dt;
    for (const a of cast.values()) {
      if (a.alpha < 1 && !a.leaving) a.alpha = Math.min(1, a.alpha + dt * 2);
      if (a.path.length) { move(a, dt, a.speed); if (!a.path.length) { a.since = clock; a.face = a.target.face; } }
      else if (a.leaving) { a.alpha -= dt * 2; if (a.alpha <= 0) cast.delete(a.id); }
      else if (a.wants && clock - a.since > 2.5) { a.wants = false; send(a); }
    }
    if (cat.path.length) move(cat, dt, 1.5); else if (clock > cat.until && world) { const friend = [...cast.values()].filter(a => !a.human && !a.path.length), f = friend[Math.floor(Math.random() * friend.length)], to = f && Math.random() < .6 ? { x: Math.floor(f.x) + .5, y: Math.floor(f.y) + 2.5 } : { x: 1.5 + Math.random() * 30, y: 15.6 }; if (!world.blocked.has(`${Math.floor(to.x)},${Math.floor(to.y)}`)) cat.path = route(cat, to); cat.until = clock + 6 + Math.random() * 14; }
    for (let i = bits.length; i--;) { const b = bits[i]; b.t -= dt; if (b.t <= 0) { bits.splice(i, 1); continue; } b.vy += 260 * dt; b.vx *= .985; b.x += b.vx * dt; b.y += b.vy * dt; b.r += dt * 6; }
  }

  // ---------- Drawing a frame
  const cam = { x: 0, y: 0, z: .8 }, want = { x: 0, y: 0, z: .8 }; let W = 0, H = 0, dpr = 1, level = 2, dirty = true, moved = false, follow = null, picked = null, hover = null, spotsOnScreen = [];
  const STATE_GLOW = { thinking: "#78a9ff", coding: "#42be65", testing: "#f1c21b", reviewing: "#3ddbd9", redteaming: "#fa4d56", merging: "#6fdc8c", communicating: "#33b1ff" };
  const lettering = new Map();
  function letters(text, size) { // floor lettering with the site's stripes cut out of it
    const k = `${text}|${size}|${themeKey}`; let c = lettering.get(k); if (c) return c;
    c = document.createElement("canvas"); const g = c.getContext("2d"), px = size * 100, font = `600 ${px}px ${FONT}`; g.font = font; c.width = Math.ceil(g.measureText(text).width) + 8; c.height = Math.ceil(px * 1.1);
    g.font = font; g.fillStyle = C.paint; g.textBaseline = "alphabetic"; g.fillText(text, 2, px * .92); g.globalCompositeOperation = "destination-out"; for (let y = 0, p = px * .0875; y < c.height; y += p) g.fillRect(0, y + p * .72, c.width, p * .28);
    lettering.set(k, c); return c;
  }
  const slabs = r => { poly(ctx, shade(C.slab, -.15), r.x, r.y + r.d, 0, r.x + r.w, r.y + r.d, 0, r.x + r.w, r.y + r.d, -.4, r.x, r.y + r.d, -.4); poly(ctx, shade(C.slab, -.35), r.x + r.w, r.y, 0, r.x + r.w, r.y + r.d, 0, r.x + r.w, r.y + r.d, -.4, r.x + r.w, r.y, -.4); };
  const visible = (x, y, m = 90) => { const X = (x - cam.x) * cam.z + W / 2, Y = (y - cam.y) * cam.z + H / 2, k = m * cam.z; return X > -k && Y > -k && X < W + k && Y < H + k; };
  const onScreen = (x, y) => [(x - cam.x) * cam.z + W / 2, (y - cam.y) * cam.z + H / 2];

  function floors() {
    const ground = [world.street, ...world.halls]; for (const r of [...ground, ...world.rooms]) slabs(r);
    for (const r of ground) poly(ctx, C.street, r.x, r.y, 0, r.x + r.w, r.y, 0, r.x + r.w, r.y + r.d, 0, r.x, r.y + r.d, 0);
    if (cam.z > .3) for (let x = world.street.x + 1; x < world.street.x + world.street.w - 1; x += 2) poly(ctx, C.mark, x, 15.95, 0, x + 1, 15.95, 0, x + 1, 16.05, 0, x, 16.05, 0);
    for (const r of world.rooms) {
      poly(ctx, r.town ? C.lawn : C.floor, r.x, r.y, 0, r.x + r.w, r.y, 0, r.x + r.w, r.y + r.d, 0, r.x, r.y + r.d, 0);
      if (cam.z > .45 && !r.town) for (let x = r.x; x < r.x + r.w; x++) for (let y = r.y + (Math.abs(x) % 2); y < r.y + r.d; y += 2) if (visible(sx(x, y), sy(x, y), 60)) poly(ctx, C.tile, x, y, 0, x + 1, y, 0, x + 1, y + 1, 0, x, y + 1, 0);
      const [x, y, size] = r.letter, art = letters(r.name, size); onto(ctx, "floor", x, y, 0, g => g.drawImage(art, 0, 0));
    }
    poly(ctx, "#8a3ffc", 3.8, 4.6, 0, 8.2, 4.6, 0, 8.2, 7.8, 0, 3.8, 7.8, 0); poly(ctx, shade("#8a3ffc", .25), 4, 4.8, 0, 8, 4.8, 0, 8, 7.6, 0, 4, 7.6, 0); // Hermes's rug
  }
  const label = (g, s, x, y, size, color, weight = 600, max) => { g.font = `${weight} ${size}px ${FONT}`; g.fillStyle = color; g.fillText(s, x, y, max); };
  // The big wall displays. Each is painted flat, then shown one tile at a time on the wall pieces, so people sort in front of it correctly.
  const DISPLAYS = {
    status: { w: 900, key: s => [s.office_config?.milestones, data.mode], paint(g, cfg) {
      g.fillStyle = C.screen; g.fillRect(0, 0, 900, 122); const off = data.mode === "offline", ms = (cfg.milestones || []).filter(m => m.open + m.closed > 0).slice(0, 5), w = 870 / Math.max(3, ms.length);
      if (off || !ms.length) return label(g, off ? "Offline" : "No milestones yet", 24, 72, 34, "#78a9ff");
      ms.forEach((m, i) => { const x = 24 + i * w, all = m.open + m.closed; label(g, short(m.name), x, 42, 30, "#fff", 600, w - 34); g.fillStyle = "#0043ce"; g.fillRect(x, 58, w - 34, 18); g.fillStyle = "#42be65"; g.fillRect(x, 58, (w - 34) * m.closed / all, 18); label(g, `${m.closed} of ${all} done`, x, 104, 22, "#a6c8ff", 400, w - 34); });
    } },
    todo: { w: 600, key: s => s.office_config?.milestones, paint(g, cfg) {
      g.fillStyle = "#fff"; g.fillRect(0, 0, 600, 122); g.fillStyle = "#0f62fe"; g.fillRect(0, 0, 600, 8); const n = (cfg.milestones || []).reduce((s, m) => s + (m.open || 0), 0); label(g, "To do", 18, 40, 26, "#001d6c"); label(g, `${n} open`, 100, 40, 26, "#525252", 400);
      for (let i = 0; i < Math.min(n, 18); i++) { g.fillStyle = CONFETTI[[0, 1, 2, 4, 5][i * 3 % 5]]; g.fillRect(18 + i % 9 * 63, 54 + Math.floor(i / 9) * 32, 50, 25); }
    } },
    shields: { w: 600, key: s => [s.office_config?.redteam_tests, s.desks.map(d => d.redteam_shields)], paint(g, cfg, s) {
      const n = cfg.redteam_tests ?? s.desks.reduce((t, d) => t + (d.redteam_shields || 0), 0); g.fillStyle = C.screen; g.fillRect(0, 0, 600, 122); label(g, `${n} attack test${n === 1 ? "" : "s"} kept`, 20, 40, 28, "#fff");
      for (let i = 0; i < Math.min(n, 20); i++) { const x = 34 + i % 10 * 58, y = 56 + Math.floor(i / 10) * 32; g.fillStyle = "#fa4d56"; g.beginPath(); g.moveTo(x - 12, y); g.lineTo(x + 12, y); g.lineTo(x + 12, y + 13); g.lineTo(x, y + 26); g.lineTo(x - 12, y + 13); g.fill(); }
    } },
  };
  const painted = {};
  function display(name) {
    const d = DISPLAYS[name], k = themeKey + JSON.stringify(d.key(data.snapshot)), old = painted[name]; if (old?.k === k) return old.c;
    const c = document.createElement("canvas"); c.width = d.w * 2; c.height = 244; const g = c.getContext("2d"); g.scale(2, 2); d.paint(g, data.snapshot.office_config || {}, data.snapshot); painted[name] = { k, c }; return c;
  }
  function wallPiece(i) {
    const h = 1.5, t = .12; if (i.wall === "y") box(ctx, i.x, i.y - t, 0, 1, t, h, C.wall, -.1, -.22); else box(ctx, i.x - t, i.y, 0, t, 1, h, C.wall, -.1, -.16);
    if (i.show && cam.z > .15) onto(ctx, i.wall, i.x, i.wall === "y" ? i.y : i.y + 1, 1.4, g => g.drawImage(display(i.show), i.part * 200, 0, 200, 244, 0, 0, 100.5, 122));
  }
  const STEPS = [["AUTHOR", "Build"], ["REVIEW", "Review"], ["REDTEAM", "Attack"], ["READY", "Sign-off"], ["MERGED", "Merged"]];
  const base = d => (d.stage || "").replace(/_R\d+$/, "");
  const stepsOf = d => { const b = base(d), i = STEPS.findIndex(s => b.startsWith(s[0])); return { i, b, steps: b === "DOCS" ? [["DOCS", "Docs"]] : STEPS }; };
  const podJob = () => { const m = new Map(); for (const d of data.snapshot.desks) m.set(slots.get(d.desk_id), d); return m; };
  function podWall(p, d) {
    box(ctx, p.x, p.y - .1, 0, 5, .1, 1.45, d ? shade(C.wall, 0) : C.floor); if (cam.z < .28) return;
    onto(ctx, "y", p.x, p.y, 1.36, g => {
      g.fillStyle = d ? C.screen : shade(C.floor, -.08); g.fillRect(20, 0, 460, 66); if (!d) return label(g, "Free desk", 40, 44, 28, themeKey === "dark" ? "#78a9ff" : "#4589ff", 400);
      const off = data.mode === "offline", { i, b, steps } = stepsOf(d); label(g, d.issue_number ? `#${d.issue_number}` : "Job", 36, 47, 40, "#fff", 600, 130);
      if (["FAILED", "NEEDS_HUMAN_OR_HERMES", "CANCELLED"].includes(d.status) || b === "EXHAUSTED" || b === "CANCELLED") return label(g, d.status === "CANCELLED" || b === "CANCELLED" ? "Cancelled" : "Needs help", 180, 44, 30, "#ff8389");
      if (b === "QUEUED") return label(g, "In the queue", 180, 44, 30, "#a6c8ff");
      if (i < 0 && b !== "DOCS") return label(g, b.toLowerCase().replaceAll("_", " "), 180, 44, 30, "#a6c8ff", 600, 280);
      const n = steps.length, w = 280 / n; steps.forEach((s, k) => { const on = k === Math.max(0, i), done = k < i || b === "MERGED"; g.fillStyle = done ? "#42be65" : on ? (off || calm || clock % 1.2 < .8 ? "#f1c21b" : "#8e6a00") : "#0043ce"; g.fillRect(180 + k * w, 14, w - 8, 16); }); label(g, steps[Math.max(0, i)][1] + (/_R[2-9]|_R\d\d/.test(d.stage) ? `, round ${d.stage.match(/\d+$/)[0]}` : ""), 180, 56, 22, "#d0e2ff", 400, 280);
    });
    for (let k = 0; k < Math.min(6, d?.redteam_shields || 0); k++) { const x = p.x + .4 + k * .3; poly(ctx, "#fa4d56", x, p.y, .6, x + .22, p.y, .6, x + .22, p.y, .42, x + .11, p.y, .28, x, p.y, .42); }
  }
  function drawActor(a) {
    const X = sx(a.x, a.y), Y = sy(a.x, a.y); if (!visible(X, Y)) return;
    const walking = a.path.length > 0, off = data.mode === "offline", asleep = a.d.state === "paused", busy = !off && !["idle", "waiting", "paused", undefined].includes(a.d.state);
    const t = calm ? 0 : clock + a.beat, sit = !walking && a.target?.sit, typing = sit && busy && a.d.state !== "thinking", blink = !calm && t % 4.1 < .13;
    const pose = walking ? "walk" : typing ? "type" : sit ? "sit" : "stand", f = walking ? Math.floor((a.stride || 0) * 3.4) % 4 : asleep || blink ? 9 : typing ? Math.floor(t * 7) % 2 : 0;
    ctx.globalAlpha = clamp(a.alpha, 0, 1) * (off ? .55 : 1);
    if (!sit) { ctx.fillStyle = C.shadow; ctx.beginPath(); ctx.ellipse(X, Y + 2, 13, 6.5, 0, 0, 7); ctx.fill(); }
    if (picked === a.id || hover === a.id) { ctx.strokeStyle = "#f1c21b"; ctx.lineWidth = 3; ctx.beginPath(); ctx.ellipse(X, Y + 2, 17, 8.5, 0, 0, 7); ctx.stroke(); }
    const bob = walking && f % 2 ? 1.5 : !walking && busy && !calm ? Math.sin(t * 3) * .5 : 0; putPerson(a.look, a.face, pose, f, X, Y - bob);
    if (asleep && !calm) for (let i = 0; i < 3; i++) { const p = (t * .35 + i / 3) % 1; ctx.globalAlpha = (1 - p) * .9; label(ctx, "z", X + 12 + p * 14, Y - 38 - p * 26, 8 + p * 8, themeKey === "dark" ? "#a6c8ff" : "#0043ce"); }
    ctx.globalAlpha = 1; const s = onScreen(X, Y - 18); spotsOnScreen.push({ a, x: s[0], y: s[1] });
  }
  function draw() {
    if (!world || !data) return; const v = Math.max(1, cam.z * dpr); level = v <= 1 ? 1 : v <= 2 ? 2 : v <= 3.2 ? 3.2 : 5;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.fillStyle = C.bg; ctx.fillRect(0, 0, W, H);
    ctx.setTransform(dpr * cam.z, 0, 0, dpr * cam.z, dpr * (W / 2 - cam.x * cam.z), dpr * (H / 2 - cam.y * cam.z)); spotsOnScreen = [];
    floors(); const jobs = podJob(), far = cam.z < .3, occupied = new Map(); for (const a of cast.values()) if (!a.human && a.target?.sit && !a.path.length) occupied.set(`${Math.floor(a.x)},${Math.floor(a.y)}`, a);
    const actors = [...cast.values()].filter(a => !(far && a.human)).map(a => ({ a, k: a.x + a.y })); if (!far) actors.push({ cat: 1, k: cat.x + cat.y }); actors.sort((p, q) => p.k - q.k); let n = 0;
    const person = e => { if (e.a) return drawActor(e.a); const X = sx(cat.x, cat.y), Y = sy(cat.x, cat.y); if (!visible(X, Y)) return; const w = cat.path.length ? Math.floor(cat.stride * 5) % 2 + 1 : 0, back = cat.face >= 2, s = sprite(`cat${w}${back}`, 22, 26, 14, g => drawCat(g, w, back)); if (cat.face % 2) put(s, X, Y); else { ctx.save(); ctx.translate(X, Y); ctx.scale(-1, 1); put(s, 0, 0); ctx.restore(); } };
    for (const i of world.items) {
      while (n < actors.length && actors[n].k < i.k) person(actors[n++]);
      const X = sx(i.x, i.y), Y = sy(i.x, i.y);
      if (i.wall) { if (visible(X, Y)) wallPiece(i); continue; }
      if (i.pod !== undefined) { if (visible(X + 80, Y + 40, 220)) podWall(i, jobs.get(i.pod)); continue; }
      if (i.shelf) { const done = data.snapshot.office_config?.research_counts?.done || 0; if (visible(X, Y, 120)) put(sprite(`shelf${i.shelf}|${done}`, 90, 70, 50, g => F.shelf(g, { n: done - (i.shelf - 1) * 36 })), X, Y); continue; }
      if (i.town && far || !visible(X, Y, 110)) continue;
      let o = i.o, key = i.key;
      if (i.kind === "desk") { const who = occupied.get(`${Math.floor(i.x + .9)},${Math.floor(i.y - .5)}`), glow = who && STATE_GLOW[data.mode === "offline" ? "" : who.d.state]; o = { ...o, glow }; key = `desk${glow}${o.mug || ""}`; }
      if (i.town) { const used = i.seat < i.town.desks && townSeat(i.town, i.seat), glow = used && STATE_GLOW[used.state]; o = { bare: !used, glow }; key = `small${!!used}${glow}`; }
      put(sprite(key, ...spriteBox[i.kind], g => F[i.kind](g, o)), X, Y);
    }
    while (n < actors.length) person(actors[n++]);
    for (const b of bits) { ctx.save(); ctx.translate(b.x, b.y); ctx.rotate(b.r); ctx.globalAlpha = Math.min(1, b.t * 2); ctx.fillStyle = b.c; ctx.fillRect(-3, -2, 6, 4); ctx.restore(); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); if (far) headcounts(); bubbles();
  }
  let seatCache = null; const townSeat = (t, i) => { if (!seatCache || seatCache.from !== data.people) { seatCache = { from: data.people, map: new Map() }; for (const p of data.people?.people || []) { const n = p.district || "Everywhere else", s = seats.get(n)?.get(p.actor_id); seatCache.map.set(`${n}|${s}`, p); } } return seatCache.map.get(`${t.name}|${i}`); };
  function headcounts() { // far away, each person is a dot and each district says how many are in
    const s = clamp(cam.z * 30, 1.5, 7); for (const a of cast.values()) if (a.human) { const [x, y] = onScreen(sx(a.x, a.y), sy(a.x, a.y, .5)); if (x < 0 || y < 0 || x > W || y > H) continue; ctx.globalAlpha = a.d.state === "idle" ? .45 : 1; ctx.fillStyle = a.look.color; ctx.fillRect(x - s / 2, y - s / 2, s, s); } ctx.globalAlpha = 1;
    for (const t of world.towns) { if ((t.w + t.d) * U * cam.z < 170) continue; const [x, y] = onScreen(sx(t.x + t.w / 2, t.y + t.d / 2), sy(t.x + t.w / 2, t.y + t.d / 2)), busy = t.people.filter(p => p.state !== "idle").length, a = short(t.name), b = `${t.people.length} here` + (busy ? `, ${busy} active` : ""); ctx.font = `600 15px ${FONT}`; const w = Math.max(ctx.measureText(a).width, ctx.measureText(b).width) + 24; ctx.fillStyle = "#001d6c"; ctx.fillRect(x - w / 2, y - 24, w, 46); label(ctx, a, x - w / 2 + 12, y - 5, 15, "#fff"); label(ctx, b, x - w / 2 + 12, y + 13, 14, "#a6c8ff", 400); }
  }
  function wrap(s, max) { const words = s.split(" "), lines = [""]; for (const w of words) { const t = lines[lines.length - 1]; if (t && ctx.measureText(`${t} ${w}`).width > max) lines.push(w); else lines[lines.length - 1] = t ? `${t} ${w}` : w; } return lines.slice(0, 3); }
  function bubbles() {
    const small = W < 600, tight = cam.z < (small ? .4 : .34), show = spotsOnScreen.filter(s => s.a.alpha > .5 && (s.a.id === picked || s.a.id === hover || (s.a.human ? cam.z > 1.5 : !tight || s.a.kind === "orchestrator")));
    show.sort((p, q) => (q.a.id === picked) - (p.a.id === picked) || (q.a.kind === "orchestrator") - (p.a.kind === "orchestrator") || q.y - p.y); const placed = [], tags = [];
    for (const s of show) {
      const a = s.a, quiet = ["idle", "waiting", "paused"].includes(a.d.state) || data.mode === "offline", chosen = a.id === picked || a.id === hover, full = chosen || (!quiet && !a.human && cam.z > .5), size = small ? 13 : 14;
      ctx.font = `400 ${size}px ${FONT}`; const lines = full && a.d.action_summary ? wrap(a.d.action_summary, 170) : []; let w = Math.max(...lines.map(l => ctx.measureText(l).width), 0); ctx.font = `600 ${size}px ${FONT}`; w = Math.ceil(Math.max(w, ctx.measureText(a.d.label).width) + 20 + (full ? 0 : 14)); const h = 10 + size * 1.3 * (lines.length + 1);
      const x = s.x - w / 2, top = s.y - 34 * cam.z - 12 - h; let y = top; for (let k = 0; k < 12; k++) { const hit = placed.find(p => x < p.x + p.w + 4 && x + w + 4 > p.x && y < p.y + p.h + 4 && y + h + 4 > p.y); if (!hit) break; y = hit.y - h - 5; }
      placed.push({ x, y, w, h }); a.lift += (top - y - a.lift) * (calm ? 1 : .2); tags.push({ a, s, x, y: top - a.lift, w, h, full, lines, size });
    }
    for (const t of tags) { ctx.fillStyle = t.full ? C.bubble : "#001d6c"; if (t.a.lift > 6) ctx.fillRect(t.s.x - 1, t.y + t.h, 2, t.a.lift); ctx.beginPath(); ctx.moveTo(t.s.x - 6, t.y + t.h - .5); ctx.lineTo(t.s.x + 6, t.y + t.h - .5); ctx.lineTo(t.s.x, t.y + t.h + 7); ctx.fill(); }
    for (const t of tags) { ctx.fillStyle = t.full ? C.bubble : "#001d6c"; ctx.fillRect(t.x, t.y, t.w, t.h); ctx.fillStyle = t.a.look.color; ctx.fillRect(t.x, t.y, 4, t.h); label(ctx, t.a.d.label, t.x + 12, t.y + 5 + t.size, t.size, t.full ? C.ink : "#fff"); t.lines.forEach((l, i) => label(ctx, l, t.x + 12, t.y + 5 + t.size + (i + 1) * t.size * 1.3, t.size, C.soft, 400)); }
  }

  // ---------- Camera
  const home = () => W < 600 ? "hq" : "all"; // a phone starts in the head office, where Hermes is
  const minZoom = () => { const b = bounds("everything"); return Math.min(.5, fit(b).z * .9); };
  function bounds(id) {
    const r = id === "campus" ? world.towns : id === "everything" ? [...world.rooms] : id === "all" ? world.rooms.filter(r => !r.town) : world.rooms.filter(r => r.id === id); let a = Infinity, b = Infinity, c = -Infinity, d = -Infinity;
    for (const q of r) { a = Math.min(a, sx(q.x, q.y + q.d)); c = Math.max(c, sx(q.x + q.w, q.y)); b = Math.min(b, sy(q.x, q.y, 2)); d = Math.max(d, sy(q.x + q.w, q.y + q.d)); } return [a, b, c, d];
  }
  const fit = ([a, b, c, d]) => ({ x: (a + c) / 2, y: (b + d) / 2 + 10, z: clamp(Math.min(W / (c - a + 60), (H - 110) / (d - b + 60)), .05, 1.6) });
  function goTo(id, snap) {
    if (!world) return; follow = null; if (id === "hermes") { const h = [...cast.values()].find(a => a.kind === "orchestrator"); if (h) { pick(h.id); follow = h.id; want.z = Math.max(1.05, Math.min(want.z, 1.4)); } } else Object.assign(want, fit(bounds(id)));
    if (snap || calm) Object.assign(cam, want); if (!snap) moved = true; dirty = true; for (const b of host.querySelectorAll("[data-room]")) b.setAttribute("aria-pressed", b.dataset.room === id);
  }
  const free = () => { follow = null; moved = true; dirty = true; for (const b of host.querySelectorAll("[data-room]")) b.setAttribute("aria-pressed", false); };
  function zoom(by, x = W / 2, y = H / 2) { const z = clamp(want.z * by, minZoom(), 3), wx = (x - W / 2) / want.z + want.x, wy = (y - H / 2) / want.z + want.y; if (Math.abs(z - want.z) < 1e-4) return false; if (!follow) { want.x = wx - (x - W / 2) / z; want.y = wy - (y - H / 2) / z; } want.z = z; moved = true; dirty = true; return true; }
  const hold = pan => { const [a, b, c, d] = bounds("everything"); pan.x = clamp(pan.x, a, c); pan.y = clamp(pan.y, b, d); };

  // ---------- The list beside the floor
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; };
  const ago = iso => { const s = Math.max(0, (Date.now() + (data?.skew || 0) - Date.parse(iso)) / 1000); return s < 60 ? "just now" : s < 3600 ? `${Math.floor(s / 60)} min ago` : s < 86400 ? `${Math.floor(s / 3600)} h ago` : `${Math.floor(s / 86400)} d ago`; };
  const link = (text, url) => { if (!/^https:\/\/github\.com\//.test(url || "")) return el("span", "", text); const a = el("a", "", text); a.href = url; return a; };
  const ROLE = { orchestrator: "Runs the office", ai_author: "Writes code", ai_reviewer: "Reviews code", ai_redteam: "Attacks the code before it ships", ai_docs: "Writes the docs", ai_researcher: "Research", human_contributor: "Contributor on GitHub" };
  let rosterKey = "", logKey = "", cardKey = "";
  function panel() {
    const s = data.snapshot, bar = $(".feed"); bar.className = `feed ${data.mode}`;
    bar.lastElementChild.textContent = data.mode === "live" ? "Live" : data.mode === "offline" ? `Offline. Last heard from ${ago(s.received_at)}` : "Demo. The live feed isn’t connected, so this is a made-up day";
    const agents = s.actors.map(d => cast.get(d.actor_id)).filter(Boolean), resting = a => ["idle", "paused"].includes(a.d.state); agents.sort((p, q) => (q.kind === "orchestrator") - (p.kind === "orchestrator") || resting(p) - resting(q));
    const people = data.people?.people || [], key = JSON.stringify([picked, data.mode, people.length, agents.map(a => [a.id, a.d.label, a.d.action_summary, a.d.state])]);
    if (key !== rosterKey) {
      rosterKey = key; const list = $(".roster"), focused = document.activeElement?.dataset?.actor; list.replaceChildren(...agents.map(a => { const li = el("li", resting(a) ? "rest" : ""), b = el("button"), i = el("i"); b.type = "button"; b.dataset.actor = a.id; b.setAttribute("aria-pressed", a.id === picked); i.style.background = a.look.color; b.append(i, el("b", "", a.d.label), el("span", "", a.d.action_summary || a.d.state || "")); li.append(b); return li; }));
      if (people.length) { const li = el("li"), b = el("button"), i = el("i"), busy = people.filter(p => p.state !== "idle").length; i.style.background = "#ff832b"; b.type = "button"; b.dataset.go = "campus"; b.append(i, el("b", "", `${data.people.total || people.length} contributor${people.length === 1 ? "" : "s"}`), el("span", "", busy ? `${busy} active lately` : "Nobody active right now")); li.append(b); list.append(li); }
      if (!list.children.length) list.append(el("li", "none", "Nobody is in yet.")); if (focused) list.querySelector(`[data-actor="${CSS.escape(focused)}"]`)?.focus();
      const busy = agents.filter(a => !resting(a)).length; canvas.setAttribute("aria-label", `A cutaway office with ${agents.length} AI agents, ${busy} of them working, and ${people.length} contributors. Everyone is also listed beside it. Arrow keys move the view, plus and minus zoom.`);
    }
    const events = s.recent_events || [], lk = JSON.stringify(events.map(e => [e.id, ago(e.ts)])); if (lk !== logKey) { logKey = lk; $(".log").replaceChildren(...(events.length ? events.slice(0, 12).map(e => { const li = el("li"), t = el("time", "", ago(e.ts)); t.dateTime = e.ts; li.append(link(e.summary, e.github_url), t); return li; }) : [el("li", "none", "Nothing yet. Finished work shows up here.")])); }
    card();
  }
  function card() {
    const box = $(".card"), a = picked && cast.get(picked), kitty = picked === "cat", pod = !a && !kitty && picked && data.snapshot.desks.find(d => d.desk_id === picked), d = a ? data.snapshot.desks.find(d => d.desk_id === a.d.current_target_desk) : pod;
    if (picked && !a && !d && !kitty) picked = null; const key = JSON.stringify([picked, a?.d, d, follow === picked, data.mode]); if (key === cardKey) return; cardKey = key; box.hidden = !picked; if (!picked) return;
    const shut = el("button", "shut"); shut.type = "button"; shut.dataset.shut = ""; shut.setAttribute("aria-label", "Close"); shut.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 6.4 6.4 5 12 10.6 17.6 5 19 6.4 13.4 12 19 17.6 17.6 19 12 13.4 6.4 19 5 17.6 10.6 12z"/></svg>'; const out = [shut];
    if (kitty) out.push(el("h2", "", "The office cat"), el("p", "", "The only one here who isn’t real. Everybody else shows up because they did some work."));
    if (a) { out.push(el("h2", "", a.d.label), el("p", "role", [ROLE[a.kind], a.d.model_badge].filter(Boolean).join(", ")), el("p", "", a.d.action_summary || "")); if (a.human) { const p = el("p"); p.append(link("See their work on GitHub", a.d.github_url)); if (a.d.github_url) out.push(p); } }
    if (d) {
      const name = `#${d.issue_number ?? ""} ${d.title || ""}`.trim(); if (a) { const p = el("p", "task"); p.append(link(name, d.github_url)); out.push(p); } else { const h = el("h2"); h.append(link(name, d.github_url)); out.push(h); }
      const { i, b, steps } = stepsOf(d); if (i >= 0 || b === "DOCS") { const ol = el("ol", "stages"); steps.forEach((s, k) => { const li = el("li", k < i || b === "MERGED" ? "done" : k === Math.max(0, i) ? "current" : "", s[1]); if (k === Math.max(0, i)) li.setAttribute("aria-current", "step"); ol.append(li); }); out.push(ol); } else out.push(el("p", "", `Stage: ${b.toLowerCase().replaceAll("_", " ")}`));
      const round = d.stage?.match(/_R(\d+)$/)?.[1]; if (round > 1) out.push(el("p", "", `Round ${round}. It went back for changes ${round - 1} time${round > 2 ? "s" : ""}.`)); if (d.public_pr_url) { const p = el("p"); p.append(link("Open the pull request", d.public_pr_url)); out.push(p); }
    }
    if (a) { const f = el("button", "", follow === picked ? "Stop following" : "Follow"); f.type = "button"; f.dataset.follow = ""; out.push(f); } box.replaceChildren(...out);
  }
  function pick(id, look) { picked = id; follow = null; const a = cast.get(id); if (look && a) { want.x = sx(a.x, a.y); want.y = sy(a.x, a.y, .5); want.z = Math.max(want.z, 1); moved = true; } if (data) panel(); dirty = true; }
  function at(x, y) {
    let best = null, near = Math.max(18, 26 * cam.z); for (const s of spotsOnScreen) { const d = Math.hypot(s.x - x, (s.y - y) * .8); if (d < near) { near = d; best = s.a.id; } } if (best) return best;
    const [kx, ky] = onScreen(sx(cat.x, cat.y), sy(cat.x, cat.y, .3)); if (cam.z > .3 && Math.hypot(kx - x, ky - y) < 14 * cam.z + 4) return "cat";
    const X = ((x - W / 2) / cam.z + cam.x) / U, Y = ((y - H / 2) / cam.z + cam.y) / (U / 2), tx = (X + Y) / 2, ty = (Y - X) / 2; for (const [i, d] of podJob()) { const p = world.pod(i); if (tx > p.x - .5 && tx < p.x + 5 && ty > p.y - .5 && ty < p.y + 3) return d.desk_id; } return null;
  }

  // ---------- Input
  const fingers = new Map(); let travel = 0, gap = 0;
  const xy = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  canvas.addEventListener("pointerdown", e => { if (e.button) return; canvas.setPointerCapture(e.pointerId); fingers.set(e.pointerId, xy(e)); if (fingers.size === 1) travel = 0; gap = 0; });
  canvas.addEventListener("pointermove", e => {
    if (!world) return; const p = xy(e), was = fingers.get(e.pointerId); if (!was) { const h = at(...p); if (h !== hover) { hover = h; dirty = true; canvas.classList.toggle("over", !!h); } return; }
    fingers.set(e.pointerId, p); travel += Math.hypot(p[0] - was[0], p[1] - was[1]);
    if (fingers.size === 2) { const [a, b] = [...fingers.values()], g = Math.hypot(a[0] - b[0], a[1] - b[1]); if (gap) { zoom(g / gap, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2); cam.z = want.z; cam.x = want.x; cam.y = want.y; } gap = g; travel = 99; return; }
    if (travel > 5) { if (follow) { follow = null; want.x = cam.x; want.y = cam.y; panel(); } free(); canvas.classList.add("drag"); want.x -= (p[0] - was[0]) / cam.z; want.y -= (p[1] - was[1]) / cam.z; hold(want); cam.x = want.x; cam.y = want.y; }
  });
  const lift = e => { const p = fingers.get(e.pointerId); if (!p) return; fingers.delete(e.pointerId); gap = 0; canvas.classList.remove("drag"); if (e.type === "pointerup" && travel <= 5 && world && !fingers.size) pick(at(...p)); };
  canvas.addEventListener("pointerup", lift); canvas.addEventListener("pointercancel", lift); canvas.addEventListener("pointerleave", () => { hover = null; dirty = true; });
  // Scrolling down zooms out; once it can't zoom out further, the page scrolls on to the footer.
  canvas.addEventListener("wheel", e => { if (!world || scrollY > 0) return; if (zoom(Math.exp(-clamp(e.deltaY * (e.deltaMode ? 30 : 1), -240, 240) * .0022), ...xy(e))) { e.preventDefault(); for (const b of host.querySelectorAll("[data-room]")) if (!follow) b.setAttribute("aria-pressed", false); } }, { passive: false });
  canvas.addEventListener("keydown", e => { const s = 90 / cam.z, go = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, -s], ArrowDown: [0, s] }[e.key]; if (!world) return; if (go) { free(); want.x += go[0]; want.y += go[1]; hold(want); } else if (e.key === "+" || e.key === "=") zoom(1.25); else if (e.key === "-") zoom(.8); else if (e.key === "Escape") pick(null); else return; e.preventDefault(); if (calm) Object.assign(cam, want); });
  let paused = calm;
  const showHold = () => { const b = $("[data-hold]"); b.classList.toggle("paused", paused); b.setAttribute("aria-label", paused ? "Play animation" : "Pause animation"); };
  host.addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return; if (b.dataset.room) goTo(b.dataset.room); else if (b.dataset.zoom) zoom(b.dataset.zoom > 0 ? 1.35 : .74); else if ("hold" in b.dataset) { paused = !paused; showHold(); }
    else if (b.dataset.actor) pick(b.dataset.actor === picked ? null : b.dataset.actor, true); else if (b.dataset.go) goTo(b.dataset.go); else if ("shut" in b.dataset) { const id = picked; pick(null); (host.querySelector(`[data-actor="${CSS.escape(id)}"]`) || canvas).focus({ preventScroll: true }); }
    else if ("follow" in b.dataset) { const id = picked, on = follow !== id; follow = on ? id : null; if (on) { want.z = Math.max(want.z, 1.05); moved = true; for (const r of host.querySelectorAll("[data-room]")) r.setAttribute("aria-pressed", false); } card(); $("[data-follow]")?.focus({ preventScroll: true }); }
    if (calm) Object.assign(cam, want); dirty = true;
  });

  // ---------- Running
  const theme = () => { const dark = document.documentElement.dataset.theme === "dark"; themeKey = dark ? "dark" : "light"; C = dark ? DARK : LIGHT; sprites.clear(); lettering.clear(); dirty = true; };
  addEventListener("palette", theme); theme(); document.fonts?.load(`600 20px "IBM Plex Sans"`).then(theme).catch(() => {});
  new ResizeObserver(() => { const r = canvas.parentElement.getBoundingClientRect(); W = r.width; H = r.height; dpr = Math.min(2.5, devicePixelRatio || 1); canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); if (world && !moved) goTo(home(), true); dirty = true; }).observe(canvas.parentElement);
  let onView = true, last = 0; new IntersectionObserver(e => { onView = e[0].isIntersecting; }).observe(canvas);
  function frame(now) {
    const dt = Math.min(.05, (now - last) / 1000); last = now; requestAnimationFrame(frame); if (!onView || !world) return;
    if (!paused) tick(dt); if (calm && dirty) for (const a of cast.values()) if (a.wants) { a.wants = false; send(a); }
    const f = follow && cast.get(follow); if (f) { want.x = sx(f.x, f.y); want.y = sy(f.x, f.y, .6); } const k = calm ? 1 : 1 - Math.exp(-dt * 7), gliding = Math.abs(want.x - cam.x) + Math.abs(want.y - cam.y) > .1 || Math.abs(want.z - cam.z) > .001;
    if (gliding) { cam.x += (want.x - cam.x) * k; cam.y += (want.y - cam.y) * k; cam.z += (want.z - cam.z) * k; } if (!paused || gliding || dirty) { dirty = false; draw(); }
  }
  showHold(); requestAnimationFrame(frame); setInterval(() => { if (data?.snapshot && !document.hidden) panel(); }, 20000);
  window.officeState = () => ({ cast: [...cast.values()].map(a => ({ id: a.id, x: a.x, y: a.y, walking: a.path.length > 0, leaving: !!a.leaving, sit: !!a.target?.sit, target: a.target && [a.target.x, a.target.y] })), blocked: [...(world?.blocked || [])], cuts: [...(world?.cuts || [])], zoom: cam.z });
  window.officeFeed.start(update);
})();
