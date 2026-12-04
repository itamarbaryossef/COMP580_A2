"""COMP 480/580 Assignment 2 -- policy.py: task-level reuse and the experiment runner.

For every incoming task of a dataset, the runner
  1. builds a fresh working directory holding exactly what INSTRUCTIONS.md promises the agent,
  2. (task-level reuse, added later) looks for a verified previous answer and, if one is safe, uses it,
  3. otherwise runs the unmodified Spartacus agent, metering requests, tokens, tool calls and time,
  4. grades answer.json with the dataset's own verify.py,
  5. appends one JSON row per task to results/<config>/<dataset>.jsonl.

Baseline:
    python3 policy.py --datasets all8 --task-reuse off --content-reuse off
"""

import argparse
import collections
import concurrent.futures
import datetime
import importlib.metadata
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import threading
import time

from spartacus import Harness, config

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(REPO_ROOT, "assignment2", "datasets")
RESULTS_ROOT = os.path.join(REPO_ROOT, "results")
# Outside the repository on purpose: Spartacus' bash tool is not confined to the workdir,
# so the agent must not be able to reach assignment2/datasets/*/hidden by walking upwards.
WORK_ROOT = os.path.join(tempfile.gettempdir(), "comp580-a2-runs")

DATASETS8 = ["tickets", "bugs", "citations", "configs", "hosts", "code", "revisions", "threads"]

# Fixed across all four configurations, so differences come from MinHash alone.
MODEL = "gemini-3.5-flash-lite"
MAX_TURNS = 40
PROMPT = ("Follow the instructions in INSTRUCTIONS.md to complete the request in task.json, "
          "and write your answer to answer.json.")

_append_lock = threading.Lock()


# --------------------------------------------------------------------------- metering

class Meter:
    """Spartacus' on_event callback: counts what the agent does while it runs.

    The harness calls meter(kind, payload) on every model reply ("assistant") and around
    every tool execution ("tool_start" / "tool_end"); the runner reads the totals afterwards.
    """

    def __init__(self):
        self.requests = self.tool_calls = 0
        self.input_tokens = self.output_tokens = 0
        self.tool_output_chars = 0
        self.model_time = self.tool_time = 0.0
        self.tools = collections.Counter()
        self._mark = time.perf_counter()  # end of the last tool (or task start)

    def __call__(self, kind, payload):
        now = time.perf_counter()
        if kind == "assistant":  # one model request has just returned
            self.requests += 1
            usage = payload.get("usage") or {}
            self.input_tokens += usage.get("input", 0)
            self.output_tokens += usage.get("output", 0)
            self.model_time += now - self._mark
            self._mark = now
        elif kind == "tool_start":
            self.tool_calls += 1
            self.tools[payload["name"]] += 1
            self._mark = now
        elif kind == "tool_end":
            self.tool_time += now - self._mark
            self.tool_output_chars += len(str(payload["result"]))
            self._mark = now


# --------------------------------------------------------------------------- task setup

def norm_scenario(name):
    """'CFG-1000', 'cfg1000' and 'CFG1000' are one scenario."""
    return name.replace("-", "").lower()


def load_tasks(dataset_dir):
    """Incoming tasks of one dataset as (path, task) pairs, in arrival (seq) order."""
    incoming = os.path.join(dataset_dir, "env", "incoming")
    tasks = []
    for name in os.listdir(incoming):
        path = os.path.join(incoming, name)
        with open(path, encoding="utf-8") as handle:
            tasks.append((path, json.load(handle)))
    return sorted(tasks, key=lambda pair: pair[1]["seq"])


def make_workdir(dataset_dir, task_path, task, dest):
    """Copy what the agent may see: env/ minus incoming/ and scenarios/, task.json, the scenario."""
    env = os.path.join(dataset_dir, "env")
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest)
    for name in os.listdir(env):
        if name not in ("incoming", "scenarios"):
            shutil.copy(os.path.join(env, name), dest)
    shutil.copy(task_path, os.path.join(dest, "task.json"))
    scenarios = os.path.join(env, "scenarios")
    if task.get("scenario") and os.path.isdir(scenarios):
        wanted = norm_scenario(task["scenario"])
        matches = [d for d in os.listdir(scenarios) if norm_scenario(d) == wanted]
        if not matches:
            raise FileNotFoundError("no scenario directory for %r" % task["scenario"])
        shutil.copytree(os.path.join(scenarios, matches[0]), dest, dirs_exist_ok=True)


# --------------------------------------------------------------------------- grading

def load_grader(dataset_dir, dataset):
    """The dataset's own verify.grade(tid, answer), imported unmodified."""
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    spec = importlib.util.spec_from_file_location("verify_" + dataset,
                                                  os.path.join(dataset_dir, "verify.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.grade


def read_answer(workdir):
    """answer.json as written by the agent, or None when missing or not JSON."""
    try:
        with open(os.path.join(workdir, "answer.json"), encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def grade_answer(grade, tid, answer):
    """(passed, failing check labels) according to verify.py."""
    if answer is None:
        return False, ["answer.json missing or invalid"]
    checks = grade(tid, answer)
    failed = [label for label, (ok, _) in checks.items() if not ok]
    return not failed, failed


# --------------------------------------------------------------------------- one task

def solve_task(dataset, dataset_dir, task_path, task, grade, work_root, transcript_dir):
    """Run one task end to end and return its metrics row."""
    workdir = os.path.join(work_root, dataset, task["tid"])
    make_workdir(dataset_dir, task_path, task, workdir)

    meter = Meter()
    start = time.perf_counter()
    overhead = 0.0  # MinHash lookup / content processing time (zero for the baseline)
    reused = False  # task-level reuse hook: filled in when TaskReusePolicy is added
    error = None
    agent = Harness(workdir, model=MODEL, on_event=meter, extra_tools=None,
                    enable_subagents=False, max_turns=MAX_TURNS, persist=False)
    try:
        agent.run(PROMPT)
    except Exception as exc:  # API failure etc.: record it, grade whatever is on disk
        error = "%s: %s" % (type(exc).__name__, exc)
    wall = time.perf_counter() - start

    _save_transcript(agent.messages, os.path.join(transcript_dir, task["tid"] + ".jsonl"))
    answer = read_answer(workdir)
    passed, failed = grade_answer(grade, task["tid"], answer)
    return {
        "dataset": dataset, "tid": task["tid"], "seq": task["seq"],
        "pass": passed, "failed_checks": failed, "answer": answer, "reused": reused,
        "requests": meter.requests, "tool_calls": meter.tool_calls, "tools": dict(meter.tools),
        "input_tokens": meter.input_tokens, "output_tokens": meter.output_tokens,
        "tool_output_chars": meter.tool_output_chars,
        "wall_s": round(wall, 3), "model_time_s": round(meter.model_time, 3),
        "tool_time_s": round(meter.tool_time, 3), "overhead_s": round(overhead, 4),
        "turn_limit_hit": meter.requests > MAX_TURNS, "error": error,
    }


def _save_transcript(messages, path):
    """Keep the agent's conversation for later analysis (Spartacus runs with persist=False
    so its own session log never appears in the agent's grep/list_files results)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for message in messages:
            handle.write(json.dumps(message, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- one dataset

def load_rows(path):
    """Logged rows, one per task: a later row for the same tid (a retry) replaces the earlier."""
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return list({row["tid"]: row for row in rows}.values())


def done_tids(path):
    """Tasks that finished without an error; errored ones (e.g. API failures) are retried."""
    return {row["tid"] for row in load_rows(path) if not row["error"]}


def append_row(path, row):
    with _append_lock:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_dataset(dataset, args, out_dir):
    dataset_dir = os.path.join(args.data_root, dataset)
    grade = load_grader(dataset_dir, dataset)
    rows_path = os.path.join(out_dir, dataset + ".jsonl")
    transcript_dir = os.path.join(out_dir, "transcripts", dataset)
    work_root = os.path.join(args.work_root, args.config)

    tasks = load_tasks(dataset_dir)[:args.limit]
    finished = done_tids(rows_path)
    todo = [(path, task) for path, task in tasks if task["tid"] not in finished]
    print("[%s] %d tasks, %d already done, %d to run" % (dataset, len(tasks), len(finished), len(todo)))

    def one(pair):
        row = solve_task(dataset, dataset_dir, pair[0], pair[1], grade, work_root, transcript_dir)
        append_row(rows_path, row)
        print("  %s %-9s %s  req=%d tools=%d in_tok=%d %.1fs%s" % (
            dataset, row["tid"], "PASS" if row["pass"] else "FAIL", row["requests"],
            row["tool_calls"], row["input_tokens"], row["wall_s"],
            "  ERROR " + row["error"][:80] if row["error"] else ""), flush=True)

    # Baseline tasks are independent; reuse configs must later run in seq order instead.
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, todo))
    _print_summary(dataset, rows_path)


def _print_summary(dataset, rows_path):
    rows = load_rows(rows_path)
    n = len(rows) or 1
    print("[%s] n=%d accuracy=%.1f%% mean: requests=%.1f tool_calls=%.1f input_tokens=%.0f wall=%.1fs" % (
        dataset, len(rows), 100.0 * sum(r["pass"] for r in rows) / n,
        sum(r["requests"] for r in rows) / n, sum(r["tool_calls"] for r in rows) / n,
        sum(r["input_tokens"] for r in rows) / n, sum(r["wall_s"] for r in rows) / n))


# --------------------------------------------------------------------------- entry point

def config_name(task_reuse, content_reuse):
    return {("off", "off"): "baseline", ("on", "off"): "task",
            ("off", "on"): "content", ("on", "on"): "both"}[(task_reuse, content_reuse)]


def write_run_meta(out_dir, args):
    """Append this invocation's settings to run_meta.json, for reproducibility."""
    path = os.path.join(out_dir, "run_meta.json")
    runs = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            runs = json.load(handle)
    try:
        spartacus_version = importlib.metadata.version("spartacus")
    except importlib.metadata.PackageNotFoundError:
        spartacus_version = "unknown"
    runs.append({"started": datetime.datetime.now().isoformat(timespec="seconds"),
                 "config": args.config, "datasets": args.datasets, "limit": args.limit,
                 "workers": args.workers, "model": MODEL, "max_turns": MAX_TURNS,
                 "prompt": PROMPT, "spartacus": spartacus_version,
                 "python": sys.version.split()[0]})
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(runs, handle, indent=2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=["all8"],
                        help="dataset names, or 'all8' for %s" % ", ".join(DATASETS8))
    parser.add_argument("--task-reuse", choices=["off"], default="off",
                        help="task-level reuse (not implemented yet)")
    parser.add_argument("--content-reuse", choices=["off"], default="off",
                        help="content-level reuse (not implemented yet)")
    parser.add_argument("--limit", type=int, default=None, help="first N tasks per dataset (by seq)")
    parser.add_argument("--workers", type=int, default=4, help="parallel agents per dataset")
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--work-root", default=WORK_ROOT)
    parser.add_argument("--results", default=RESULTS_ROOT)
    args = parser.parse_args(argv)
    if args.datasets == ["all8"]:
        args.datasets = DATASETS8
    args.config = config_name(args.task_reuse, args.content_reuse)

    # Read ~/.config/spartacus/env once, before any worker thread exists: Spartacus loads it
    # lazily and marks it loaded before reading, so concurrent first calls can miss the API key.
    config.load()
    out_dir = os.path.join(args.results, args.config)
    os.makedirs(out_dir, exist_ok=True)
    write_run_meta(out_dir, args)
    for dataset in args.datasets:
        run_dataset(dataset, args, out_dir)


if __name__ == "__main__":
    main()
