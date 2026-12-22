"""Runs the collector on a made-up copy of both machines, with secrets planted everywhere it reads."""

import datetime as dt
import importlib.util
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("collector", Path(__file__).resolve().parents[1] / "collector" / "collector.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)

SECRETS = ["CANARY", "sk-live-abcdef1234567890", "100.64.12.34", "+1 312 555 0147", "/opt/private/thing", "me@example.com", "box.tail1234.ts.net"]
PLANT = " ".join(SECRETS)


def stamp(seconds_ago=0):
    return c.iso(c.now() - dt.timedelta(seconds=seconds_ago))


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def job(root, name, issue, stage, status="RUNNING", ago=5, events=(), **more):
    meta = {"job_id": name, "issue": issue, "branch": f"feat/issue-{issue}", "worktree": PLANT, "author": "astra", "reviewer": "neon", "redteam": "deepseek-v4-1-flash-1214-uncensored", "stage": stage, "status": status, "created_at": stamp(999), "updated_at": stamp(ago), "note": PLANT, **more}
    write(root / "jobs" / name / "meta.json", json.dumps(meta))
    if events:
        write(root / "jobs" / name / f"{stage}-010101.jsonl", "\n".join(json.dumps(e) for e in events))


def tool(name, **args):
    return {"type": "tool_execution_start", "toolCallId": "1", "toolName": name, "args": {**args, "note": PLANT}}


SAID = {"type": "turn_end", "message": {"role": "assistant", "model": "gpt-6.3-astra", "content": PLANT}, "toolResults": [PLANT]}


class Fixture(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.builder, self.home = self.root / "builder", self.root / "hermes"
        write(self.builder / ".env", f"API_KEY={PLANT}\nMAX_CONCURRENT_WORKERS=2\nMAX_WORKERS_HARD_CAP=4\n")
        write(self.builder / "pi-home/agent/models.json", json.dumps({"providers": {"x": {"apiKey": PLANT, "models": [{"id": "gemini-4-neon"}, {"id": "brand-new-model-9"}]}}}))
        write(self.home / "gateway_state.json", json.dumps({"gateway_state": "running", "active_agents": 1, "active_work": PLANT}))
        write(self.root / "CONTROL.env", f"STATUS=PAUSED\nWORKER_MODEL=deepseek-v4\nORCH_MODEL=google/gemini-4-neon\nKEY={PLANT}\n")
        write(self.root / "STATUS.md", f"State: PAUSED\nDONE=26, OPEN=3, REVIEW=1\n{PLANT}\n")
        self.home.mkdir(exist_ok=True)
        self.db = sqlite3.connect(self.home / "state.db")
        self.addCleanup(self.db.close)
        self.db.executescript("CREATE TABLE sessions(id, source, model, title, last_activity_at); CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id, role, content, tool_name, tool_calls, timestamp);")
        self.db.execute("INSERT INTO sessions VALUES('s','cli','google/gemini-4-neon',?,?)", (PLANT, stamp()))
        self.db.execute("INSERT INTO sessions VALUES('p','photon','google/gemini-4-neon',?,?)", (PLANT, stamp(50)))
        self.db.commit()
        self.env = {"BUILDERS": "builder-01=local", "BUILDER_ROOT": str(self.builder), "HERMES_HOME": str(self.home), "RESEARCH_CONTROL": str(self.root / "CONTROL.env"), "RESEARCH_STATUS": str(self.root / "STATUS.md"), "RESEARCH_MATCH": "research-notes"}

    def hermes_runs(self, command, ago=1):
        calls = json.dumps([{"id": "1", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": command})}}])
        self.db.execute("INSERT INTO messages(session_id, role, content, tool_calls, timestamp) VALUES('s','assistant',?,?,?)", (PLANT, calls, c.time.time() - ago))
        self.db.commit()

    def collect(self):
        self.collector = getattr(self, "collector", None) or c.Collector(self.env)
        snapshot, _ = self.collector.collect()
        self.assertEqual(set(self.collector.good), {"builder-01", "hermes", "research"}, "a source failed")
        text = json.dumps(snapshot)
        for secret in SECRETS:
            self.assertNotIn(secret, text)
        self.assertNotIn(str(self.root).replace("\\", "/"), text.replace("\\\\", "/"))
        return snapshot, {a["actor_id"]: a for a in snapshot["actors"]}


class Privacy(Fixture):
    def test_no_planted_secret_survives(self):
        job(self.builder, "i19-astra-1", 19, "AUTHOR_R2", events=[SAID, tool("write", path=f"/x/{PLANT}/main.rs", content=PLANT)])
        job(self.builder, "i20-astra-1", 20, "REVIEW_R1", events=[SAID, tool("bash", command=f"cargo test {PLANT}")])
        self.hermes_runs(f"/workspace/bin/pu-fleet report i19-astra-1 {PLANT}")
        snapshot, actors = self.collect()
        self.assertEqual(len(snapshot["desks"]), 2)
        self.assertEqual(actors["author-issue-19"]["action_summary"], "Writing Rust for #19")

    def test_hostile_job_fields_are_dropped(self):
        job(self.builder, "i19-astra-1", 19, "AUTHOR_R1", branch=f"x {PLANT}", author="100.64.12.34", reviewer="sk-live-abcdef1234567890", merge_sha=PLANT)
        snapshot, actors = self.collect()
        self.assertNotIn("branch", snapshot["desks"][0])
        self.assertNotIn("author-issue-19", actors)

    def test_scrub_catches_what_slips_through(self):
        for secret in SECRETS[1:]:
            self.assertEqual(c.scrub({"a": f"hello {secret}", "b": "fine"}), {"b": "fine"}, secret)


class Movement(Fixture):
    def where(self, command):
        self.hermes_runs(command)
        self.collector = getattr(self, "collector", None) or c.Collector(self.env)
        self.collector.hermes.since = 0
        hermes = self.collect()[1]["hermes"]
        return hermes.get("zone"), hermes.get("current_target_desk"), hermes["state"]

    def test_hermes_goes_where_the_work_is(self):
        job(self.builder, "i19-astra-1", 19, "REVIEW_R1")
        self.assertEqual(self.where("pu-fleet report i19-astra-1"), (None, "issue-19", "reviewing"))
        self.assertEqual(self.where("pu-fleet bounce i19-astra-1"), (None, "issue-19", "reviewing"))
        self.assertEqual(self.where("pu-fleet dispatch --issue 21 --author astra"), (None, "issue-21", "thinking"))
        self.assertEqual(self.where("pu-fleet merge i19-astra-1"), ("release-console", "issue-19", "merging"))
        self.assertEqual(self.where("pu-fleet status"), ("ops-wall", None, "reviewing"))
        self.assertEqual(self.where("bin/notify-owner hi"), ("comms", None, "communicating"))
        self.assertEqual(self.where("vim research-notes/BACKLOG.md"), ("research-lab", None, "thinking"))

    def test_other_tools(self):
        job(self.builder, "i19-astra-1", 19, "REVIEW_R1")
        self.collector = c.Collector(self.env)
        read = lambda tool, **args: self.collector.hermes.calls(json.dumps([{"id": "1", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]))
        look = lambda call: self.collector.hermes.classify(*call, [{"job_id": "i19-astra-1", "issue": 19, "desk_id": "issue-19"}])
        self.assertEqual(look(read("web_search", query=PLANT)[0]), ("command-hq", None, "thinking", "Looking something up online"))
        self.assertEqual(look(read("read_file", path="/x/i19-astra-1/FINAL_REPORT.md")[0])[1:], ("issue-19", "reviewing", "Looking over #19"))
        self.assertEqual(look(read("terminal", command="ls")[0])[3], "Working at the command desk")
        self.assertEqual(self.collector.hermes.calls("{broken"), [])
        nested = read("tool_call", calls=[{"name": "terminal", "arguments": {"command": "pu-fleet status"}}])
        self.assertEqual(look(nested[0])[0], "ops-wall")

    def test_a_text_message_sends_hermes_to_the_phone(self):
        self.db.execute("INSERT INTO messages(session_id, role, content, timestamp) VALUES('p','user',?,?)", (PLANT, stamp()))
        self.db.commit()
        self.assertEqual(self.collect()[1]["hermes"]["zone"], "comms")

    def test_old_commands_are_ignored(self):
        self.hermes_runs("pu-fleet status", ago=900)
        self.assertEqual(self.collect()[1]["hermes"]["zone"], "command-hq")


class Roster(Fixture):
    def test_stages_put_the_right_people_at_the_desk(self):
        job(self.builder, "i19-astra-1", 19, "REVIEW_R1", events=[tool("bash", command="git diff main")])
        job(self.builder, "i20-astra-1", 20, "REDTEAM_R1", events=[tool("write", path="a.rs")])
        _, actors = self.collect()
        self.assertEqual((actors["author-issue-19"]["state"], actors["reviewer-neon-1"]["current_target_desk"]), ("waiting", "issue-19"))
        self.assertEqual((actors["redteam-redteam-1"]["state"], actors["redteam-redteam-1"]["action_summary"]), ("redteaming", "Writing an attack test for #20"))

    def test_reviewers_keep_their_identity_between_jobs(self):
        job(self.builder, "i19-astra-1", 19, "REVIEW_R1")
        job(self.builder, "i20-astra-1", 20, "REVIEW_R1")
        self.collect()
        job(self.builder, "i19-astra-1", 19, "AUTHOR_R2")
        self.assertEqual(self.collect()[1]["reviewer-neon-2"]["current_target_desk"], "issue-20")
        job(self.builder, "i20-astra-1", 20, "AUTHOR_R2")
        self.assertEqual(self.collect()[1]["reviewer-neon-1"]["home_zone"], "lounge")

    def test_new_models_and_stages_need_no_code(self):
        job(self.builder, "i30-new-1", 30, "PERF_TUNING_R1", author="brand-new")
        snapshot, actors = self.collect()
        self.assertEqual((snapshot["desks"][0]["stage"], actors["author-issue-30"]["model_badge"]), ("PERF_TUNING_R1", "brand-new-model-9"))
        self.assertIn("brand-new-model-9", snapshot["office_config"]["active_models"])

    def test_the_model_in_use_beats_the_short_name(self):
        job(self.builder, "i19-astra-1", 19, "AUTHOR_R1", events=[SAID, tool("read", path="SPEC.md")])
        self.assertEqual(self.collect()[1]["author-issue-19"]["model_badge"], "gpt-6.3-astra")
        job(self.builder, "i19-astra-1", 19, "REVIEW_R1", events=[tool("read", path="SPEC.md")])  # still known during review
        self.assertEqual(self.collect()[1]["author-issue-19"]["model_badge"], "gpt-6.3-astra")

    def test_merged_work_is_announced_once_then_cleared(self):
        job(self.builder, "i19-astra-1", 19, "MERGED", "MERGED", ago=60)
        job(self.builder, "i18-astra-1", 18, "MERGED", "MERGED", ago=7200)
        self.collect()
        snapshot, _ = self.collect()
        self.assertEqual([d["desk_id"] for d in snapshot["desks"]], ["issue-19"])
        self.assertEqual(sorted(e["summary"] for e in snapshot["recent_events"]), ["Merged #18", "Merged #19"])

    def test_paused_research_sleeps(self):
        snapshot, actors = self.collect()
        self.assertEqual(snapshot["office_config"]["research_counts"], {"done": 26, "open": 3, "review": 1})
        self.assertEqual((actors["research-0"]["state"], actors["research-1"]["model_badge"]), ("paused", "gemini-4-neon"))

    def test_broken_files_do_not_stop_the_collector(self):
        write(self.builder / "jobs/bad/meta.json", "{nope")
        job(self.builder, "i19-astra-1", 19, "AUTHOR_R1")
        write(self.builder / "jobs/i19-astra-1/AUTHOR_R1-1.jsonl", "\n[]\n{broken\n")
        self.assertEqual(len(self.collect()[0]["desks"]), 1)


class Community(unittest.TestCase):
    def test_github_events_become_people(self):
        hub = c.GitHub("o/r", ignore=["agent"])
        issue = {"number": 7, "title": "T", "html_url": "https://github.com/o/r/issues/7", "milestone": {"title": "M1: Net"}}
        event = lambda i, who, kind, **p: {"id": str(i), "actor": {"login": who}, "type": kind, "created_at": stamp(60), "payload": p}
        data = hub.summarize([{"title": "M1: Net", "state": "open", "open_issues": 3, "closed_issues": 1, "html_url": "https://github.com/o/r/milestone/1"}], [issue], [
            event(1, "ana", "IssueCommentEvent", issue={"number": 7}, comment={"body": PLANT}), event(2, "agent", "PushEvent"), event(3, "bot[bot]", "PushEvent"), event(4, "lee", "IssuesEvent", action="opened", issue={"number": 7, "title": PLANT}), event(5, "star", "WatchEvent"),
        ], [{"login": "old-hand"}, {"login": "agent"}], {"tree": [{"path": "crates/a/tests/redteam_x.rs"}, {"path": "src/redteam_y.rs"}]})
        self.assertEqual([(p["label"], p["state"]) for p in data["people"]], [("ana", "communicating"), ("lee", "communicating"), ("old-hand", "idle")])
        self.assertEqual((data["people"][0]["district"], data["redteam_tests"], data["news"][0]["summary"]), ("M1: Net", 1, "lee opened #7"))
        self.assertNotIn("CANARY", json.dumps([data["people"], data["news"]]))


if __name__ == "__main__":
    unittest.main()
