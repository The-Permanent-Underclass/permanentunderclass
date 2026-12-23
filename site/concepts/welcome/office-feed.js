// Where the office page gets its data: the live feed, or a made-up working day when there is no feed (always labelled as a demo).
(() => {
  const query = new URLSearchParams(location.search), crowd = Math.min(5000, Number(query.get("crowd")) || 0);
  const FAST = 4000, SLOW = 15000, STALE = 150; // milliseconds, milliseconds, seconds

  // ---------- Demo day. Same shape as the live feed, looping. Every task in it is invented.
  const DAY = 170, start = Date.now();
  const JOBS = [
    { n: 101, title: "Teach the packet framer some manners", ms: "M0: Demo milestone", who: "astra", other: "neon", plan: [[0, "AUTHOR_R1"], [34, "REVIEW_R1"], [58, "AUTHOR_R2"], [78, "REVIEW_R2"], [94, "REDTEAM_R2"], [124, "READY_FOR_MERGE"], [136, "MERGED"]] },
    { n: 102, title: "Split one very large file into many small ones", ms: "M0: Demo milestone", who: "neon", other: "astra", plan: [[0, "REVIEW_R1"], [20, "REDTEAM_R1"], [52, "AUTHOR_R2"], [90, "REVIEW_R2"], [118, "AUTHOR_R3"]] },
    { n: 103, title: "Find the shortest path to the coffee machine", ms: "M1: Demo milestone", who: "astra", other: "neon", plan: [[44, "QUEUED"], [52, "AUTHOR_R1"], [128, "REVIEW_R1"]] },
    { n: 104, title: "Write the guide nobody asked for", ms: "M1: Demo milestone", who: "neon", other: "", plan: [[12, "DOCS_R1"], [100, "MERGED"]] },
  ];
  const HERMES = [
    [0, "ops-wall", 0, "reviewing", "Scanning the status wall"], [10, "", 101, "reviewing", "Reading the logs for #101"], [22, "command-hq", 0, "idle", "Drinking coffee, watching dashboards"],
    [40, "backlog-board", 0, "thinking", "Picking the next issue"], [50, "", 103, "coding", "Handing out #103"], [62, "", 101, "reviewing", "Sending #101 back for changes"], [76, "comms", 0, "communicating", "Answering a text"],
    [90, "", 102, "reviewing", "Checking the review on #102"], [104, "research-lab", 0, "thinking", "Updating the research plan"], [118, "ops-wall", 0, "reviewing", "Scanning the status wall"],
    [130, "release-console", 101, "merging", "Merging #101"], [146, "command-hq", 0, "idle", "Drinking coffee, watching dashboards"],
  ];
  const CODING = [["thinking", "Thinking it over"], ["coding", "Reading the spec"], ["coding", "Writing Rust"], ["testing", "Running the tests"], ["coding", "Writing Rust"], ["testing", "Compiling"]];
  const MODELS = { astra: "gpt-6.3-astra", neon: "gemini-4-neon", redteam: "deepseek-v4-1-flash-1214-uncensored" }, NAMES = { astra: "Astra", neon: "Neon" };
  const at = (plan, t) => plan.filter(p => p[0] <= t).pop();
  const iso = ms => new Date(ms).toISOString();

  function demoPeople() {
    const n = crowd || 14, towns = ["M0: Demo milestone", "M1: Demo milestone", "M2: Demo milestone", "M3: Demo milestone"], acts = [["coding", "Pushed a commit"], ["reviewing", "Reviewed a pull request"], ["idle", "Last seen yesterday"], ["communicating", "Commented on an issue"]];
    return { generated_at: iso(Date.now()), total: n, people: Array.from({ length: n }, (_, i) => { const a = acts[(i * 7 + 3) % acts.length]; return { actor_id: `gh-demo-${i}`, label: `demo-person-${i + 1}`, state: a[0], action_summary: a[1], district: towns[(i * i + i) % 7 % 4], updated_at: iso(Date.now() - i * 6e5) }; }) };
  }
  function demo() {
    const t = (Date.now() - start) / 1000 % DAY, lap = Math.floor((Date.now() - start) / 1000 / DAY), desks = [], actors = [], events = [], now = iso(Date.now());
    const guest = {}, add = (actor_id, kind, label, theme, state, action_summary, more) => actors.push({ actor_id, kind, label, model_badge: MODELS[theme], avatar_theme: theme, state, action_summary, updated_at: now, ...more });
    const h = at(HERMES, t); add("hermes", "orchestrator", "Hermes", "hermes", h[3], h[4], { model_badge: MODELS.neon, home_zone: "command-hq", zone: h[1] || undefined, current_target_desk: h[2] ? `issue-${h[2]}` : undefined });
    for (const j of JOBS) {
      const now_ = at(j.plan, t); if (!now_) continue;
      const [since, stage] = now_, desk_id = `issue-${j.n}`, base = stage.replace(/_R\d+$/, ""), seat = { home_zone: "build-floor", current_target_desk: desk_id };
      desks.push({ desk_id, wing: "build-floor", milestone: j.ms, issue_number: j.n, title: j.title, branch: `demo/issue-${j.n}`, stage, status: ["MERGED", "READY_FOR_MERGE"].includes(stage) ? stage : "RUNNING", redteam_shields: base === "MERGED" ? 1 : 0 });
      const c = CODING[Math.floor((t - since) / 8) % CODING.length], docs = base === "DOCS", mine = base === "AUTHOR" || docs;
      if (stage !== "QUEUED") add(`author-${j.n}`, docs || !j.other ? "ai_docs" : "ai_author", `${NAMES[j.who]} #${j.n}`, j.who, mine ? c[0] : base === "MERGED" ? "idle" : "waiting", mine ? (docs ? "Writing the docs" : c[1]) + ` for #${j.n}` : base === "MERGED" ? `Done with #${j.n}` : base === "READY_FOR_MERGE" ? "Waiting for sign-off" : `Waiting on feedback for #${j.n}`, seat);
      if (base === "REVIEW") guest[j.other] = ["reviewing", `Reviewing the diff for #${j.n}`, seat];
      if (base === "REDTEAM") guest.redteam = ["redteaming", `Trying to break #${j.n}`, seat];
      j.plan.forEach(([when, s], i) => { if (when <= t && when > 0) events.push({ id: `demo-${lap}-${j.n}-${i}`, ts: iso(Date.now() - (t - when) * 1000), type: s === "MERGED" ? "merge" : /^AUTHOR_R[2-9]/.test(s) ? "bounce" : s === "QUEUED" ? "dispatch" : "stage", desk_id, summary: s === "MERGED" ? `Merged #${j.n}` : /^AUTHOR_R[2-9]/.test(s) ? `#${j.n} went back for changes` : s.startsWith("REVIEW") ? `#${j.n} went to review` : s.startsWith("REDTEAM") ? `#${j.n} went to the red team` : s === "QUEUED" ? `#${j.n} joined the queue` : s === "READY_FOR_MERGE" ? `#${j.n} passed every check` : `Work started on #${j.n}` }); });
    }
    for (const who of ["neon", "astra"]) { const g = guest[who] || ["idle", "Waiting for something to review", { home_zone: "lounge" }]; add(`reviewer-${who}`, "ai_reviewer", `${NAMES[who]} (reviewer)`, who, g[0], g[1], g[2]); }
    const r = guest.redteam || ["idle", "Waiting for something to break", { home_zone: "security-lab" }]; add("redteam", "ai_redteam", "Red team", "redteam", r[0], r[1], r[2]);
    const paused = t < 90; for (const [i, name] of ["Researcher", "Research lead"].entries()) add(`research-${i}`, "ai_researcher", name, i ? "neon" : "deepseek", paused ? "paused" : i ? "thinking" : "coding", paused ? "Asleep. Research is paused" : i ? "Planning the next question" : "Reading papers", { model_badge: i ? MODELS.neon : "deepseek-v4", home_zone: "research-lab" });
    return {
      schema_version: 1, generated_at: now, received_at: now, people_rev: "demo", desks, actors, recent_events: events.sort((a, b) => a.ts < b.ts ? 1 : -1).slice(0, 12),
      office_config: { builder_hosts: [{ id: "builder-01", max_workers: 2, hard_cap: 4 }], research_status: paused ? "PAUSED" : "ACTIVE", research_counts: { done: 26, open: 3, review: 1 }, active_models: Object.values(MODELS), redteam_tests: 7,
        milestones: [{ name: "M0: Demo milestone", open: 4, closed: 3 }, { name: "M1: Demo milestone", open: 5, closed: 1 }, { name: "M2: Demo milestone", open: 6, closed: 0 }, { name: "M3: Demo milestone", open: 3, closed: 0 }] },
    };
  }

  // ---------- Live feed
  window.officeFeed = {
    /** Calls onUpdate({mode, age, snapshot, people}) whenever something changes. mode is "live", "offline" (old data) or "demo". */
    start(onUpdate) {
      let people = null, rev = null, last = null, lastAt = 0, live = false, timer = 0, busy = false, skew = 0; // skew: how far this device's clock is from the server's
      const send = mode => onUpdate({ mode, age: last ? Math.max(0, (Date.now() + skew - Date.parse(last.received_at)) / 1000) : 0, skew, snapshot: last, people });
      const playDemo = () => { people ||= demoPeople(); last = demo(); send("demo"); };
      const get = async url => { const r = await fetch(url, { cache: "no-cache", signal: AbortSignal.timeout(10000) }); if (!r.ok) throw new Error(url); skew = (Date.parse(r.headers.get("date")) || Date.now()) - Date.now(); return r.json(); };
      async function poll() {
        if (busy) return; busy = true; clearTimeout(timer);
        let wait = SLOW;
        try {
          const next = await get("/api/office");
          if (!live) { live = true; people = null; }
          last = next; lastAt = Date.now();
          if (next.people_rev && next.people_rev !== rev) try { people = await get("/api/office?part=people"); rev = next.people_rev; } catch { /* the crowd can wait for the next round */ }
          const stale = (Date.now() + skew - Date.parse(next.received_at)) / 1000 > STALE;
          send(stale ? "offline" : "live");
          if (!stale && next.actors.some(a => !["idle", "paused"].includes(a.state))) wait = FAST;
        } catch { if (live) send(Date.now() - lastAt > STALE * 1000 ? "offline" : "live"); else { playDemo(); wait = 60000; } }
        busy = false;
        if (!document.hidden) timer = setTimeout(poll, wait + Math.random() * 1000);
      }
      if (query.has("demo") || crowd) { playDemo(); setInterval(() => document.hidden || playDemo(), 2000); return; }
      setInterval(() => { if (!live && last && !document.hidden) playDemo(); }, 2000);
      document.addEventListener("visibilitychange", () => document.hidden ? clearTimeout(timer) : poll());
      poll();
    },
  };
})();
