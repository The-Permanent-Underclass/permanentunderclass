#!/usr/bin/env python3
"""Watches the agents and pushes a public-safe snapshot to the office page. Outbound HTTPS only, standard library only.

  collector.py run          push forever (this is what the service runs)
  collector.py once         print one snapshot and send nothing: read this before going live
  collector.py probe ROOT   summarize one builder; `run` sends this file over SSH to do it, so raw tool arguments never leave the builder

Words that reach the page are written in this file or come from the public GitHub repo. Prompts, replies, commands, file
contents and messages are only ever matched against patterns here, and never copied. Every private path and host is a
setting (see collector.env.example), not code.
"""

import collections
import datetime as dt
import glob
import hashlib
import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request

TAIL = 400_000  # bytes read from the end of an agent's event stream
SAFE_ID = re.compile(r"[A-Za-z0-9][\w.:/-]{0,79}")
SAFE_BRANCH = re.compile(r"[\w./-]{1,100}")
SAFE_STAGE = re.compile(r"[A-Z][A-Z_]{0,30}(_R\d{1,3})?")
LEAK = re.compile(
    r"\b\d{1,3}(\.\d{1,3}){3}\b|\b[0-9a-f]{1,4}(:[0-9a-f]{0,4}){3,}\b|\+\d[\d\s().-]{7,}|\(?\b\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"
    r"|[\w.+-]+@[\w-]+\.\w+|\.ts\.net\b|PRIVATE KEY|\b(sk|pk|rk|gh[a-z]|github_pat|glpat|xox[a-z]|hf|AKIA|ASIA|AIza|Bearer|eyJ)[-_ ]?[A-Za-z0-9_-]{12,}"
    r"|(^|[\s\"'(=])(~|/(home|opt|root|workspace|etc|var|usr|srv|mnt|tmp|proc))/", re.I)
TIMES = {"generated_at", "updated_at", "ts"}


# ---------- Small helpers

def now():
    return dt.datetime.now(dt.timezone.utc)


def iso(value):
    return value.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def when(value):
    """A datetime from an ISO string or a Unix time in seconds or milliseconds; None if it is neither."""
    try:
        if isinstance(value, (int, float)) or re.fullmatch(r"\d+(\.\d+)?", str(value)):
            seconds = float(value)
            return dt.datetime.fromtimestamp(seconds / 1000 if seconds > 1e11 else seconds, dt.timezone.utc)
        parsed = dt.datetime.fromisoformat(re.sub(r"\.\d+", "", str(value)).replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None


def age(value):
    parsed = when(value)
    return (now() - parsed).total_seconds() if parsed else float("inf")


def safe(value, pattern=SAFE_ID):
    return value if isinstance(value, str) and pattern.fullmatch(value) and not LEAK.search(value) else None


def scrub(value):
    """Last line of defense: drop any string that looks like an address, phone number, path or credential."""
    if isinstance(value, dict):
        cleaned = {k: v if k in TIMES else scrub(v) for k, v in value.items()}
        return {k: v for k, v in cleaned.items() if v is not None}
    if isinstance(value, list):
        return [v for v in map(scrub, value) if v is not None]
    if isinstance(value, str) and not value.startswith("https://github.com/") and LEAK.search(value):
        return None
    return value


def settings(path, allowed):
    """Only the named keys from a KEY=value file. Nothing else in the file is kept."""
    found = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as lines:
            for line in lines:
                match = re.match(r"\s*(?:export\s+)?([A-Z_]+)\s*=\s*[\"']?([^\"'\s#]*)", line)
                if match and match[1] in allowed:
                    found[match[1]] = match[2]
    except OSError:
        pass
    return found


def load(path):
    try:
        with open(path, encoding="utf-8") as source:
            return json.load(source)
    except (OSError, ValueError):
        return None


# ---------- What an agent is doing, from its tool calls

LANGUAGES = {".rs": "Rust", ".py": "Python", ".md": "docs", ".js": "JavaScript", ".mjs": "JavaScript", ".ts": "TypeScript", ".toml": "settings", ".yml": "settings", ".yaml": "settings", ".html": "a web page", ".css": "styles"}
COMMANDS = [
    (r"\b(cargo\s+(\+\S+\s+)?(test|nextest)|pytest|check\.py|unittest|npm\s+(run\s+)?test)\b", "testing", "Running the tests"),
    (r"\bcargo\s+(\+\S+\s+)?fmt\b", "coding", "Tidying the code"),
    (r"\bcargo\s+(\+\S+\s+)?(build|clippy|check|run)\b", "testing", "Compiling"),
    (r"\bgit\s+(-\S+\s+\S+\s+)?(diff|status|log|show|blame)\b", "reviewing", "Reading the diff"),
    (r"\bgit\s+(-\S+\s+\S+\s+)?(commit|push|add|merge|rebase)\b", "coding", "Committing work"),
    (r"\b(curl|wget|gh|tor|torsocks)\b", "coding", "Looking something up"),
    (r"\b(rg|grep|find|ls|cat|sed|head|tail)\b", "coding", "Searching the code"),
]


def tool_action(name, args):
    """(state, words) for one tool call. The words are always from this file, never from the arguments."""
    args = args if isinstance(args, dict) else {}
    name = str(name).lower()
    if name in ("write", "edit", "multiedit", "apply_patch"):
        path = str(args.get("path") or args.get("file_path") or "")
        return "coding", f"Writing {LANGUAGES.get(os.path.splitext(path)[1].lower(), 'code')}"
    if name == "read":
        path = str(args.get("path") or args.get("file_path") or "")
        return "coding", "Reading the spec" if path.lower().endswith(".md") else "Reading the code"
    if name in ("grep", "find", "ls", "glob"):
        return "coding", "Searching the code"
    if name in ("bash", "shell", "terminal"):
        command = str(args.get("command") or args.get("cmd") or "")
        for pattern, state, words in COMMANDS:
            if re.search(pattern, command):
                return state, words
        return "coding", "Working in the terminal"
    return "thinking", "Working"


def stream_state(path):
    """The latest activity and model in a Pi event stream."""
    result = {"state": "thinking", "words": "Thinking it over", "model": None, "age": None}
    try:
        size = os.path.getsize(path)
        result["age"] = max(0, time.time() - os.path.getmtime(path))
        with open(path, "rb") as source:
            source.seek(max(0, size - TAIL))
            lines = source.read().split(b"\n")
    except OSError:
        return result
    settled = False
    for line in reversed(lines[1:] if size > TAIL else lines):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind, message = event.get("type"), event.get("message")
        if not result["model"] and isinstance(message, dict):
            result["model"] = safe(message.get("model"))
        if not settled and kind in ("tool_execution_start", "tool_execution_update"):
            result["state"], result["words"] = tool_action(event.get("toolName"), event.get("args"))
            settled = True
        elif kind == "tool_execution_end" and event.get("isError") and not settled:
            result["state"], result["words"], settled = "thinking", "Working out what went wrong", True
        elif kind in ("agent_end", "message_update", "turn_start"):
            settled = True
        if settled and result["model"]:
            break
    return result


# ---------- One builder (runs on the builder itself)

def config_models(root):
    """Every model id in Pi's own config, so a model added there shows up without a change here."""
    found, home = [], os.path.join(root, "pi-home", "agent")
    providers = (load(os.path.join(home, "models.json")) or {}).get("providers")
    for provider in providers.values() if isinstance(providers, dict) else []:
        for model in provider.get("models", []) if isinstance(provider, dict) else []:
            found.append(model.get("id") if isinstance(model, dict) else model)
    chosen = load(os.path.join(home, "settings.json")) or {}
    found += [chosen.get("defaultModel"), *(chosen.get("enabledModels") or [])]
    return sorted({m for m in found if safe(m)})


def memory():
    try:
        with open("/proc/meminfo", encoding="ascii") as source:
            table = dict(re.findall(r"(\w+):\s+(\d+)", source.read()))
        return round(int(table["MemTotal"]) / 2**20), round(int(table["MemAvailable"]) / 2**20)
    except (OSError, KeyError, ValueError):
        return None, None


def containers():
    """Names of running job containers, or None when Docker can't be asked."""
    try:
        out = subprocess.run(["docker", "ps", "--filter", "name=pu-job-", "--format", "{{.Names}}"], capture_output=True, text=True, timeout=8)
        return out.stdout.split() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def probe(root):
    limits = settings(os.path.join(root, ".env"), {"MAX_CONCURRENT_WORKERS", "MAX_WORKERS_HARD_CAP"})
    total, available = memory()
    running, jobs = containers(), []
    for path in glob.glob(os.path.join(root, "jobs", "*", "meta.json")):
        meta = load(path)
        if not isinstance(meta, dict) or not isinstance(meta.get("issue"), int) or not safe(meta.get("job_id")):
            continue
        live = meta.get("status") in ("RUNNING", "READY_FOR_MERGE", "NEEDS_HUMAN_OR_HERMES", "QUEUED")
        if age(meta.get("updated_at")) > (7 * 86400 if live else 86400):
            continue
        job = {k: safe(meta.get(k), p) for k, p in (("job_id", SAFE_ID), ("branch", SAFE_BRANCH), ("author", SAFE_ID), ("reviewer", SAFE_ID), ("redteam", SAFE_ID), ("stage", SAFE_STAGE), ("status", SAFE_STAGE), ("merge_sha", re.compile("[0-9a-f]{7,40}")))}
        job.update(issue=meta["issue"], updated_at=iso(when(meta.get("updated_at"))))
        streams = glob.glob(os.path.join(os.path.dirname(path), "*.jsonl"))
        if live or age(meta.get("updated_at")) < 1800:  # which model each role really ran on, from its own newest stream
            job["models"] = {}
            for role, prefixes in (("author", ("author", "docs")), ("reviewer", ("review",)), ("redteam", ("redteam",))):
                own = [s for s in streams if os.path.basename(s).lower().startswith(prefixes)]
                model = stream_state(max(own, key=os.path.getmtime))["model"] if own else None
                if model:
                    job["models"][role] = model
        if meta.get("status") == "RUNNING":
            if streams:
                job["activity"] = stream_state(max(streams, key=os.path.getmtime))
            job["container"] = None if running is None else any(meta["job_id"] in name for name in running)
        jobs.append(job)
    number = lambda key: int(limits[key]) if limits.get(key, "").isdigit() else None
    return {"jobs": jobs, "models": config_models(root), "host": {"cpu_cores": os.cpu_count(), "ram_gb": total, "ram_avail_gb": available, "max_workers": number("MAX_CONCURRENT_WORKERS"), "hard_cap": number("MAX_WORKERS_HARD_CAP")}}


def ask_builder(command, root):
    """Run probe() on a builder. command is an SSH command line, or "local"."""
    if command == "local":
        return probe(root)
    with open(os.path.abspath(__file__), "rb") as source:
        # The remote shell parses this, so the path is quoted for it.
        out = subprocess.run([*shlex.split(command), "python3 - probe " + shlex.quote(root)], stdin=source, capture_output=True, timeout=25)
    if out.returncode:
        raise RuntimeError(f"builder probe exited with {out.returncode}")
    return json.loads(out.stdout)


# ---------- Hermes

class Hermes:
    """Turns Hermes's tool calls into places to walk to. Quick commands are queued so each one is seen."""

    DESK_WORK = [  # tools that keep Hermes at the command desk
        (r"^(read_file|search_files|session_search|process)", "thinking", "Reading up"), (r"^web_", "thinking", "Looking something up online"),
        (r"^(write_file|patch)", "coding", "Writing something down"), (r"^skill", "thinking", "Checking the playbook"), (r"^cronjob", "thinking", "Setting a reminder"), (r"^vision", "thinking", "Looking at a picture"),
    ]
    HOLD, FRESH = 7, 120  # seconds one action stays on screen; seconds before an action is old news

    def __init__(self, home, research_match=""):
        self.home, self.research = home, re.compile(research_match) if research_match else None
        self.last_id, self.queue, self.shown, self.since = None, collections.deque(maxlen=5), None, 0

    def classify(self, tool, command, path, jobs):
        """(zone, desk, state, words) for one tool call. The words are always from this file."""
        def desk(text):
            for job in jobs:
                if job["job_id"] in text:
                    return job
            found = re.search(r"\bi(\d+)-", text) or re.search(r"(?:--issue[ =]|#)(\d+)", text)
            return next((j for j in jobs if found and j["issue"] == int(found[1])), {"issue": int(found[1]), "desk_id": f"issue-{found[1]}"} if found else None)

        fleet = re.search(r"\bpu-fleet\s+([\w-]+)(.*)", command, re.S)
        if fleet:
            verb, job = fleet[1], desk(fleet[2])
            name, spot = f"#{job['issue']}" if job else "a job", job["desk_id"] if job else None
            known = {
                "report": (None, "reviewing", f"Reading the report for {name}"), "logs": (None, "reviewing", f"Reading the logs for {name}"),
                "bounce": (None, "reviewing", f"Sending {name} back for changes"), "dispatch": (None, "thinking", f"Handing out {name}"),
                "merge": ("release-console", "merging", f"Merging {name}"), "cancel": (None, "thinking", f"Stopping {name}"),
            }
            if verb in known:
                zone, state, words = known[verb]
                return zone or (None if spot else "ops-wall"), spot, state, words
            return "ops-wall", None, "reviewing", "Checking on the builders"
        if re.search(r"\bnotify-\w+", command):
            return "comms", None, "communicating", "Sending an update"
        if self.research and (self.research.search(command) or self.research.search(path)):
            return "research-lab", None, "thinking", "Updating the research plan"
        if re.search(r"\bgh\s+issue\s+(create|edit|close|comment)\b", command):
            return "backlog-board", None, "coding", "Sorting the backlog"
        if re.search(r"\bgh\s+(issue|pr|run|api)\b", command):
            return "ops-wall", None, "reviewing", "Checking GitHub"
        job = next((j for j in jobs if j["job_id"] in command or j["job_id"] in path), None)
        if job:
            return None, job["desk_id"], "reviewing", f"Looking over #{job['issue']}"
        state, words = next(((s, w) for pattern, s, w in self.DESK_WORK if re.match(pattern, tool)), ("thinking", "Working at the command desk"))
        return "command-hq", None, state, words

    @staticmethod
    def calls(raw):
        """(tool, command, path) for each call in a tool_calls column, whatever way it is nested."""
        def walk(value, tool=""):
            if isinstance(value, str) and value[:1] in "[{":
                try:
                    value = json.loads(value)
                except ValueError:
                    return
            if isinstance(value, list):
                for item in value:
                    yield from walk(item, tool)
            elif isinstance(value, dict):
                if isinstance(value.get("name"), str) and "arguments" in value:
                    tool, value = value["name"], value["arguments"]
                    try:
                        value = json.loads(value) if isinstance(value, str) else value
                    except ValueError:
                        value = {}
                    if not isinstance(value, dict) or not any(isinstance(value.get(k), (list, dict)) for k in ("calls", "tool_calls")):
                        value = value if isinstance(value, dict) else {}
                        command, path = value.get("command") or value.get("code"), value.get("path") or value.get("file_path")
                        yield tool, command if isinstance(command, str) else "", path if isinstance(path, str) else ""
                        return
                command = value.get("command") or value.get("cmd") or value.get("code")
                path = value.get("path") or value.get("file_path")
                if isinstance(command, str) or isinstance(path, str):
                    yield tool, command if isinstance(command, str) else "", path if isinstance(path, str) else ""
                else:
                    for item in value.values():
                        yield from walk(item, tool)
        return list(walk(raw))

    def read(self, jobs):
        """Queue what is new in the database, then return (gateway, model)."""
        database = sqlite3.connect(f"file:{os.path.join(self.home, 'state.db')}?mode=ro", uri=True, timeout=2)
        try:
            newest = database.execute("SELECT COALESCE(MAX(rowid), 0) FROM messages").fetchone()[0]
            start = newest - 40 if self.last_id is None else max(self.last_id, newest - 200)
            rows = database.execute("SELECT m.role, m.tool_calls, m.timestamp, s.source FROM messages m LEFT JOIN sessions s ON s.id = m.session_id WHERE m.rowid > ? AND m.rowid <= ? ORDER BY m.rowid", (start, newest)).fetchall()
            model = database.execute("SELECT model FROM sessions WHERE model IS NOT NULL ORDER BY last_activity_at DESC LIMIT 1").fetchone()
        finally:
            database.close()
        self.last_id = newest
        for role, raw, stamp, source in rows:
            if age(stamp) > self.FRESH:
                continue
            found = [("comms", None, "communicating", "Answering a text")] if role == "user" and source == "photon" else []
            for tool, command, path in self.calls(raw) if raw else []:
                found.append(self.classify(tool, command, path, jobs))
            for action in found:
                if not self.queue or self.queue[-1] != action:
                    self.queue.append(action)
        return load(os.path.join(self.home, "gateway_state.json")) or {}, model and model[0]

    def actor(self, jobs):
        gateway, model = self.read(jobs)
        clock = time.time()
        if self.queue and clock - self.since >= self.HOLD:
            self.shown, self.since = self.queue.popleft(), clock
        busy = bool(gateway.get("active_agents"))
        if self.shown and clock - self.since < (self.FRESH if busy else 30):
            zone, desk, state, words = self.shown
        elif gateway.get("gateway_state") != "running":
            zone, desk, state, words = "command-hq", None, "paused", "Restarting"
        elif busy:
            zone, desk, state, words = "command-hq", None, "thinking", "Thinking it over"
        else:
            zone, desk, state, words = "command-hq", None, "idle", "Drinking coffee, watching dashboards"
        actor = {"actor_id": "hermes", "kind": "orchestrator", "label": "Hermes", "avatar_theme": "hermes", "host_label": "control-plane", "home_zone": "command-hq", "state": state, "action_summary": words, "updated_at": iso(now())}
        actor.update({k: v for k, v in (("zone", zone), ("current_target_desk", desk), ("model_badge", safe(str(model or "").split("/")[-1]))) if v})
        return actor


# ---------- Research loop

def research(control, status, logs):
    config = settings(control, {"STATUS", "WORKER_MODEL", "ORCH_MODEL"})
    if not config:
        return None, []
    try:
        with open(status, encoding="utf-8", errors="replace") as source:
            text = source.read(20000)
    except OSError:
        text = ""
    state = re.search(r"\bstate\b[^\w\n]{0,12}([A-Z][A-Z_]{2,})", text, re.I)
    state = state[1].upper() if state else ""
    counts = {k.lower(): int(m[1]) for k in ("DONE", "OPEN", "REVIEW") for m in [re.search(rf"\b{k}\b[^\w\n]{{0,12}}(\d{{1,6}})\b", text)] if m}
    paused = config.get("STATUS", "").upper() != "ACTIVE"
    actors = []
    for number, (kind, label, key) in enumerate((("worker", "Researcher", "WORKER_MODEL"), ("orchestrator", "Research lead", "ORCH_MODEL"))):
        model = safe(config.get(key, "").split("/")[-1])
        busy = not paused and state == f"RUNNING_{kind.upper()}"
        words, mood = ("Asleep. Research is paused", "paused") if paused else ("Taking a break between rounds", "idle")
        if busy:
            streams = glob.glob(os.path.join(logs, f"*-{kind}.jsonl")) if logs else []
            seen = stream_state(max(streams, key=os.path.getmtime)) if streams else {"state": "thinking"}
            mood, words = seen["state"], "Researching" if kind == "worker" else "Planning the next question"
        actor = {"actor_id": f"research-{number}", "kind": "ai_researcher", "label": label, "host_label": "control-plane", "home_zone": "research-lab", "state": mood, "action_summary": words, "updated_at": iso(now())}
        if model:
            actor.update(model_badge=model, avatar_theme=theme(model))
        actors.append(actor)
    return {"research_status": "PAUSED" if paused else "ACTIVE", "research_counts": counts}, actors


# ---------- GitHub: public facts about the public repo

class GitHub:
    def __init__(self, repo, token="", ignore=()):
        self.repo, self.token, self.ignore = repo, token, {i.lower() for i in ignore}
        self.cache, self.next, self.data = {}, 0, None

    def get(self, path):
        request = urllib.request.Request(f"https://api.github.com/repos/{self.repo}{path}", headers={"Accept": "application/vnd.github+json", "User-Agent": "office-collector"})
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        old = self.cache.get(path)
        if old:
            request.add_header("If-None-Match", old[0])
        try:
            with urllib.request.urlopen(request, timeout=15) as reply:
                value = json.load(reply)
                self.cache[path] = (reply.headers.get("ETag", ""), value)
                return value
        except urllib.error.HTTPError as error:
            if error.code == 304 and old:
                return old[1]
            raise

    def refresh(self):
        """Public data, at most once a minute with a token and every 15 minutes without one (GitHub allows 60 calls an hour)."""
        if time.time() < self.next:
            return self.data
        self.next = time.time() + (60 if self.token else 900)
        issues = self.get("/issues?state=all&sort=updated&per_page=100")
        self.data = self.summarize(self.get("/milestones?state=all&per_page=50"), issues, self.get("/events?per_page=100"), self.get("/contributors?per_page=100"), self.get("/git/trees/HEAD?recursive=1"))
        return self.data

    def summarize(self, milestones, issues, events, contributors, tree):
        by_number = {i["number"]: i for i in issues}
        home = lambda n: ((by_number.get(n) or {}).get("milestone") or {}).get("title")
        people, news = {}, []
        for event in events:  # newest first
            login, kind, payload = (event.get("actor") or {}).get("login", ""), event.get("type"), event.get("payload") or {}
            if not re.fullmatch(r"[A-Za-z0-9-]{1,39}", login) or login.lower() in self.ignore:
                continue
            number = (payload.get("pull_request") or payload.get("issue") or {}).get("number") or payload.get("number")
            on, action = f"#{number}" if isinstance(number, int) else "the repo", payload.get("action")
            said = {
                "PushEvent": ("coding", "Pushed commits"), "PullRequestEvent": ("coding", f"{'Opened' if action == 'opened' else 'Closed' if action == 'closed' else 'Updated'} {on}"),
                "PullRequestReviewEvent": ("reviewing", f"Reviewed {on}"), "PullRequestReviewCommentEvent": ("reviewing", f"Commented on {on}"),
                "IssueCommentEvent": ("communicating", f"Commented on {on}"), "IssuesEvent": ("communicating", f"{'Opened' if action == 'opened' else 'Updated'} {on}"), "ForkEvent": ("coding", "Forked the repo"),
            }.get(kind)
            if not said:
                continue
            if login not in people:
                people[login] = {"state": said[0] if age(event.get("created_at")) < 7200 else "idle", "action_summary": said[1], "updated_at": iso(when(event["created_at"]))}
            if home(number) and "district" not in people[login]:
                people[login]["district"] = home(number)
            if kind in ("PullRequestEvent", "IssuesEvent") and action == "opened" and isinstance(number, int):
                where = "pull" if kind == "PullRequestEvent" else "issues"
                news.append({"id": f"gh-{event['id']}", "ts": iso(when(event["created_at"])), "type": "community", "summary": f"{login} opened {on}", "github_url": f"https://github.com/{self.repo}/{where}/{number}"})
        for person in contributors:
            login = person.get("login", "")
            if re.fullmatch(r"[A-Za-z0-9-]{1,39}", login) and login.lower() not in self.ignore:
                people.setdefault(login, {"state": "idle", "action_summary": "Has code in the network"})
        crowd = [{"actor_id": f"gh-{login}", "label": login, "github_url": f"https://github.com/{self.repo}/commits?author={login}", **about} for login, about in list(people.items())[:1500]]
        shown = [m for m in milestones if m.get("state") == "open"]
        return {
            "milestones": [{"name": m["title"][:80], "open": m["open_issues"], "closed": m["closed_issues"], "github_url": m["html_url"]} for m in shown],
            "issues": {i["number"]: {"title": i["title"][:140], "milestone": (i.get("milestone") or {}).get("title"), "github_url": i["html_url"]} for i in issues if "pull_request" not in i},
            "pulls": {},
            "redteam_tests": sum(1 for f in tree.get("tree", []) if re.search(r"(^|/)tests/redteam_[^/]+$", f.get("path", ""))),
            "people": crowd, "news": news[:10],
        }


# ---------- Putting it together

def theme(model):
    """A short slug for the page's looks. The page has its own fallback for names nobody has seen before."""
    name = re.sub(r"[^a-z0-9]+", "-", (model or "").lower()).strip("-")
    return ("redteam" if "uncensored" in name else name)[:32].strip("-") or "agent"


def full_model(alias, models):
    """Job files use short names like "neon"; Pi's config has the full id."""
    return next((m.split("/")[-1] for m in sorted(models, key=len) if alias and alias.lower() in m.lower()), alias)


class Bench:
    """Reviewers and red-teamers are the same people from job to job, so they walk between desks instead of vanishing."""

    def __init__(self):
        self.held = {}

    def seats(self, role, alias, desks):
        held = {d: n for d, n in self.held.get((role, alias), {}).items() if d in desks}
        for desk in desks:
            if desk not in held:
                held[desk] = next(n for n in range(1, len(desks) + 1) if n not in held.values())
        self.held[(role, alias)] = held
        return held


class Office:
    def __init__(self, repo, history=None):
        self.repo, self.bench, self.models = repo, Bench(), {}
        self.events = collections.OrderedDict((e["id"], e) for e in history or [])

    def note(self, key, stamp, kind, desk, words, url=None):
        if key not in self.events:
            self.events[key] = {k: v for k, v in (("id", key), ("ts", stamp), ("type", kind), ("desk_id", desk), ("summary", words), ("github_url", url)) if v}
            while len(self.events) > 60:
                self.events.popitem(last=False)

    def jobs(self, builders):
        """The newest job per issue, with docs jobs beside it, each with a desk id."""
        latest = {}
        for host, found in builders.items():
            for job in found["jobs"]:
                docs = job["job_id"].startswith("docs") or (job.get("stage") or "").startswith("DOCS")
                job = {**job, "docs": docs, "host": host, "desk_id": f"{'docs' if docs else 'issue'}-{job['issue']}"}
                if job["desk_id"] not in latest or job["updated_at"] > latest[job["desk_id"]]["updated_at"]:
                    latest[job["desk_id"]] = job
        return sorted(latest.values(), key=lambda j: j["job_id"])

    def build(self, builders, hermes=None, study=(None, []), public=None):
        public, jobs = public or {}, self.jobs(builders)
        known = sorted({m for b in builders.values() for m in b["models"]} | {m for j in jobs for m in (j.get("models") or {}).values()})
        issues, desks, actors, busy, stamp = public.get("issues", {}), [], [], collections.defaultdict(dict), iso(now())
        roles = {}
        for job in jobs:
            number, stage = job["issue"], job.get("stage") or ""
            phase, cycle = re.sub(r"_R\d+$", "", stage), re.search(r"_R(\d+)$", stage)
            closed = phase == "MERGED" or job.get("status") in ("MERGED", "CANCELLED", "FAILED")
            issue = issues.get(number, {})
            for role in ("author", "reviewer", "redteam"):
                if job.get(role) not in (None, "none", ""):
                    roles[(role, job[role])] = True
            self.log(job, phase, cycle, issue)
            if closed and age(job["updated_at"]) > 1800:
                continue
            desk = {"desk_id": job["desk_id"], "wing": "build-floor", "issue_number": number, "title": issue.get("title") or ("Writing the guide" if job["docs"] else None), "milestone": issue.get("milestone"), "branch": job.get("branch"), "stage": stage, "status": job.get("status"),
                    "cycle": int(cycle[1]) if cycle else None, "merge_sha": job.get("merge_sha"), "redteam_shields": 1 if phase in ("MERGED", "READY_FOR_MERGE") and job.get("redteam") not in (None, "none") else 0, "github_url": issue.get("github_url") or f"https://github.com/{self.repo}/issues/{number}", "updated_at": job["updated_at"]}
            desks.append({k: v for k, v in desk.items() if v is not None})
            seen = job.get("activity") or {}
            state, words = seen.get("state", "thinking"), seen.get("words", "Thinking it over")
            if job.get("container") is False and (seen.get("age") or 1e9) > 120:
                state, words = "waiting", "Between steps"
            working = {"REVIEW": "reviewer", "REDTEAM": "redteam"}.get(phase, "author" if phase in ("AUTHOR", "DOCS") else None)
            if job.get("status") != "RUNNING":
                working = None
            self.models.update({job[role]: model for role, model in (job.get("models") or {}).items() if job.get(role)})
            if job.get("author") not in (None, "none") and phase != "QUEUED":
                rest = "Done with" if phase == "MERGED" else "Waiting for sign-off on" if phase == "READY_FOR_MERGE" else "Asking for help on" if job.get("status") in ("NEEDS_HUMAN_OR_HERMES", "FAILED") else "Waiting on feedback for"
                mine = working == "author"
                actors.append(self.actor(f"author-{job['desk_id']}", "ai_docs" if job["docs"] else "ai_author", job["author"], known, state if mine else "idle" if phase == "MERGED" else "waiting", f"{words} for #{number}" if mine else f"{rest} #{number}", job, stamp, f" #{number}"))
            if working in ("reviewer", "redteam") and job.get(working) not in (None, "none"):
                if working == "redteam":
                    state, words = "redteaming" if state != "waiting" else state, "Writing an attack test for" if words.startswith("Writing") else "Trying to break"
                else:
                    state, words = state if state in ("testing", "waiting") else "reviewing", {"Reading the diff": "Reviewing the diff for", "Between steps": "Between steps on"}.get(words, f"{words} for")
                busy[(working, job[working])][job["desk_id"]] = (state, f"{words} #{number}", job)
        for role, alias in sorted(roles):
            if role == "author":
                continue
            kind, seats = "ai_reviewer" if role == "reviewer" else "ai_redteam", self.bench.seats(role, alias, list(busy[(role, alias)]))
            for desk, seat in seats.items():
                state, words, job = busy[(role, alias)][desk]
                actors.append(self.actor(f"{role}-{theme(alias)}-{seat}", kind, alias, known, state, words, job, stamp, "", seat))
            if not seats:
                actors.append(self.actor(f"{role}-{theme(alias)}-1", kind, alias, known, "idle", "Waiting for something to review" if role == "reviewer" else "Waiting for something to break", None, stamp, ""))
        if hermes:
            actors.insert(0, hermes)
        actors += study[1]
        news = sorted([*self.events.values(), *public.get("news", [])], key=lambda e: e["ts"], reverse=True)[:20]
        badges = {a["model_badge"] for a in actors if a.get("model_badge")}
        config = {"builder_hosts": [{"id": name, **{k: v for k, v in b["host"].items() if v is not None}} for name, b in sorted(builders.items())], "active_models": sorted(badges | {m.split("/")[-1] for m in known})[:32], "milestones": public.get("milestones", []), **(study[0] or {})}
        if "redteam_tests" in public:
            config["redteam_tests"] = public["redteam_tests"]
        return scrub({"schema_version": 1, "generated_at": stamp, "office_config": config, "desks": desks, "actors": actors, "recent_events": news})

    def actor(self, name, kind, alias, known, state, words, job, stamp, suffix, seat=1):
        model = self.models.get(alias) or full_model(alias, known)
        short = "Red team" if kind == "ai_redteam" else re.sub(r"[-_]+", " ", alias)[:24].strip().capitalize() + (" (reviewer)" if kind == "ai_reviewer" else "")
        out = {"actor_id": name[:64], "kind": kind, "label": short + suffix + (f" {seat}" if seat > 1 else ""), "model_badge": model.split("/")[-1], "avatar_theme": "redteam" if kind == "ai_redteam" else theme(alias), "state": state, "action_summary": words, "updated_at": stamp}
        out["home_zone"] = "security-lab" if kind == "ai_redteam" else "build-floor" if job else "lounge"
        if job:
            out.update(current_target_desk=job["desk_id"], host_label=job["host"])
        return out

    def log(self, job, phase, cycle, issue):
        n, url = f"#{job['issue']}", issue.get("github_url")
        again = cycle and int(cycle[1]) > 1
        words = {
            "QUEUED": ("dispatch", f"{n} joined the queue"), "AUTHOR": ("bounce", f"{n} went back for changes") if again else ("dispatch", f"Work started on {n}"), "REVIEW": ("stage", f"{n} went to review"),
            "REDTEAM": ("stage", f"{n} went to the red team"), "DOCS": ("stage", f"Docs started for {n}"), "READY_FOR_MERGE": ("stage", f"{n} passed every check"), "MERGED": ("merge", f"Merged {'the docs for ' if job['docs'] else ''}{n}"),
        }.get(phase)
        if words:
            self.note(f"{job['job_id']}-{job['stage']}"[:64], job["updated_at"], words[0], job["desk_id"], words[1], url)


def fingerprint(value):
    """A hash that ignores clocks, so an unchanged office isn't sent again."""
    strip = lambda v: {k: strip(x) for k, x in v.items() if k not in TIMES and k != "ram_avail_gb"} if isinstance(v, dict) else [strip(x) for x in v] if isinstance(v, list) else v
    return hashlib.sha256(json.dumps(strip(value), sort_keys=True).encode()).hexdigest()[:16]


class Collector:
    def __init__(self, env):
        self.env, self.good = env, {}
        commands = env.get("BUILDERS", "").replace("{creds}", env.get("CREDENTIALS_DIRECTORY", ""))
        self.builders = dict(part.split("=", 1) for part in commands.split(";") if "=" in part)
        self.history = env.get("STATE_FILE", "")
        repo = env.get("GITHUB_REPO", "")
        self.office = Office(repo, load(self.history) if self.history else None)
        self.hermes = Hermes(env["HERMES_HOME"], env.get("RESEARCH_MATCH", "")) if env.get("HERMES_HOME") else None
        self.github = GitHub(repo, env.get("GITHUB_TOKEN", ""), env.get("AGENT_LOGINS", "").split(",")) if repo else None

    def attempt(self, name, action, keep=120):
        """Run one source. If it fails, reuse its last answer for a while, then go without. Only the error type is logged."""
        try:
            self.good[name] = (time.time(), action())
        except Exception as error:  # one broken source must not take the office down
            print(f"{name}: {type(error).__name__}", file=sys.stderr, flush=True)
        stamp, value = self.good.get(name, (0, None))
        return value if time.time() - stamp < keep else None

    def collect(self):
        env, builders = self.env, {}
        for name, command in self.builders.items():
            found = self.attempt(name.strip(), lambda: ask_builder(command.strip(), env.get("BUILDER_ROOT", ".")))
            if found:
                builders[name.strip()] = found
        jobs = self.office.jobs(builders)
        hermes = self.hermes and self.attempt("hermes", lambda: self.hermes.actor(jobs))
        study = env.get("RESEARCH_CONTROL") and self.attempt("research", lambda: research(env["RESEARCH_CONTROL"], env.get("RESEARCH_STATUS", ""), env.get("RESEARCH_LOGS", "")))
        public = self.github and self.attempt("github", self.github.refresh, keep=86400)
        snapshot = self.office.build(builders, hermes, study or (None, []), public)
        people = scrub({"generated_at": snapshot["generated_at"], "total": len(public["people"]), "people": public["people"]}) if public else None
        if people:
            snapshot["people_rev"] = fingerprint(people)
        return snapshot, people

    def push(self, body):
        request = urllib.request.Request(self.env["OFFICE_URL"], data=json.dumps(body, separators=(",", ":")).encode(), method="POST", headers={"Authorization": f"Bearer {self.env['OFFICE_INGEST_TOKEN']}", "Content-Type": "application/json", "User-Agent": "office-collector"})
        with urllib.request.urlopen(request, timeout=15) as reply:
            reply.read()

    def run(self):
        pause, beat = max(2, float(self.env.get("INTERVAL", 6))), 45
        sent, sent_at, people_sent, wait = None, 0, None, pause
        while True:
            started = time.time()
            try:
                snapshot, people = self.collect()
                mark = fingerprint(snapshot)
                if mark != sent or started - sent_at > beat:
                    body = {"snapshot": snapshot}
                    if people and snapshot["people_rev"] != people_sent:
                        body["people"] = people
                    self.push(body)
                    sent, sent_at, people_sent = mark, started, snapshot.get("people_rev")
                    if self.history:
                        with open(self.history + ".new", "w", encoding="utf-8") as out:
                            json.dump(list(self.office.events.values()), out)
                        os.replace(self.history + ".new", self.history)
                wait = pause
            except Exception as error:  # keep going through outages, more slowly each time
                wait = min(120, wait * 2)
                detail = f" {error.code}" if isinstance(error, urllib.error.HTTPError) else ""
                print(f"push: {type(error).__name__}{detail}, next try in {wait:.0f} s", file=sys.stderr, flush=True)
            time.sleep(max(.5, wait - (time.time() - started)))


def main(args):
    if args[:1] == ["probe"] and len(args) == 2:
        json.dump(probe(args[1]), sys.stdout)
    elif args == ["once"]:
        snapshot, people = Collector(os.environ).collect()
        json.dump({"snapshot": snapshot, "people": people}, sys.stdout, indent=2)
        print()
    elif args == ["run"]:
        missing = [k for k in ("OFFICE_URL", "OFFICE_INGEST_TOKEN") if not os.environ.get(k)]
        if missing or not os.environ["OFFICE_URL"].startswith(("https://", "http://127.0.0.1", "http://localhost")):
            sys.exit(f"Set {' and '.join(missing) or 'OFFICE_URL to an https address'} first. See collector.env.example.")
        Collector(os.environ).run()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
