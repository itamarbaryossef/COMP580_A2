"""COMP 480/580 Assignment 2 -- policy.py: task-level reuse and the experiment runner.

Task-level reuse (TaskReusePolicy): before the agent runs, an incoming task is compared with every
verified task so far (history.jsonl, then incoming tasks whose answers passed verify.py). A
previous answer is reused only when
  1. MinHash/LSH retrieves the record as a candidate (or, where the fields alone decide, it has
     the same key),
  2. the dataset's validation fields match after normalisation (the rule in its INSTRUCTIONS.md),
  3. the estimated Jaccard of the free text is at least the dataset's threshold, calibrated on
     history twins (same fields, different answers) so near-identical hard negatives are rejected,
  4. all surviving candidates agree on the answer.

The runner, for every incoming task of a dataset:
  1. builds a fresh working directory holding exactly what INSTRUCTIONS.md promises the agent,
  2. tries task-level reuse when enabled,
  3. otherwise runs the unmodified Spartacus agent, metering requests, tokens, tool calls and time,
  4. grades answer.json with the dataset's own verify.py (indexing the answer only on PASS),
  5. appends one JSON row per task to results/<config>/<dataset>.jsonl.

    python3 policy.py --datasets all8 --task-reuse off --content-reuse off   # baseline
    python3 policy.py --datasets all8 --task-reuse on  --workers 8          # task-level reuse
    python3 policy.py --datasets all8 --content-reuse on                     # content-level reuse
    python3 policy.py --datasets all8 --task-reuse on --content-reuse on --workers 8   # both

Content-level reuse lives in content.py: the agent's read_file / grep / bash are replaced by
wrappers (Harness(extra_tools=...)) whose near-duplicate outputs are folded into diffs.
"""

import argparse
import collections
import concurrent.futures
import datetime
import importlib.metadata
import importlib.util
import itertools
import json
import os
import shutil
import sys
import tempfile
import threading
import time

from spartacus import Harness, config

import content
from assignment2.datasets import common
from minhash import LSHIndex, MinHasher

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

# Threshold calibration for datasets whose fields are necessary but not sufficient.
MIN_THRESHOLD, MAX_THRESHOLD, MARGIN = 0.5, 0.95, 0.05

_lock = threading.Lock()


# --------------------------------------------------------------------------- task-level reuse

def norm_scenario(name):
    """'CFG-1000', 'cfg1000' and 'CFG1000' are one scenario."""
    return str(name).replace("-", "").lower()


def _citation_key(record, venues):
    c = record["citation"]
    venue = common.norm_text(c.get("venue", ""))
    return (common.norm_doi(c.get("doi")), common.norm_title(c.get("title", "")),
            tuple(common.norm_author(a) for a in c.get("authors", [])),
            venues.get(venue, venue), str(c.get("year", "")).strip())


def _corpus_spec():
    return {"key": lambda r, v: (norm_scenario(r["scenario"]), common.norm_text(r["kind"]),
                                 common.norm_text(r["target"]) if r.get("target") else ""),
            "text": ("subject", "body"), "answer": lambda h: h["answer"], "sufficient": True}


# Per dataset, from the "Validation" section of its INSTRUCTIONS.md: the normalised fields that
# must match (key), the free text that MinHash compares, where a history record keeps its answer,
# and whether matching fields are *sufficient* for the same answer or only *necessary*.
SPECS = {
    "tickets": {"key": lambda r, v: (common.norm_text(r["product"]), common.norm_code(r["error_code"]),
                                     common.norm_text(r["platform"])),
                "text": ("subject", "body"),
                "answer": lambda h: {"resolution_id": h["resolution_id"]}, "sufficient": False},
    "bugs": {"key": lambda r, v: (str(r["exception"]).split(".")[-1].lower(),
                                  common.norm_frame(r["top_frame"]), common.norm_version(r["version"])),
             "text": ("title", "body"),
             "answer": lambda h: {"component": h["component"], "root_cause": h["root_cause"]},
             "sufficient": False},
    "citations": {"key": _citation_key, "text": ("raw",), "answer": lambda h: h["verdict"],
                  "sufficient": True},
    **{name: _corpus_spec() for name in ("configs", "hosts", "code", "revisions", "threads", "logs")},
}


def _canon(answer):
    return json.dumps(answer, sort_keys=True)


class TaskReusePolicy:
    """MinHash/LSH index of verified tasks plus the dataset's validation gate."""

    def __init__(self, dataset, env_dir, threshold=None):
        start = time.perf_counter()
        self.spec = SPECS[dataset]
        self.hasher, self.lsh = MinHasher(), LSHIndex(bands=32, rows=4)
        self.entries = {}                          # id -> (key, answer, signature)
        self.by_key = collections.defaultdict(list)
        self.venues = self._load_venues(env_dir)
        with open(os.path.join(env_dir, "history.jsonl"), encoding="utf-8") as handle:
            history = [json.loads(line) for line in handle if line.strip()]
        for record in history:
            self.add(record["hid"], record, self.spec["answer"](record))
        self.history_size = len(history)
        self.calibrated = self._calibrate()
        self.threshold = self.calibrated if threshold is None else threshold
        self.build_seconds = time.perf_counter() - start

    @staticmethod
    def _load_venues(env_dir):
        """Venue name or any abbreviation -> canonical abbreviation (citations' db.json)."""
        path = os.path.join(env_dir, "db.json")
        if not os.path.exists(path):
            return {}
        with open(path, encoding="utf-8") as handle:
            venues = json.load(handle).get("venues", [])
        return {common.norm_text(alias): common.norm_text(v["abbrev"][0])
                for v in venues for alias in [v["name"]] + v["abbrev"]}

    def key(self, record):
        return self.spec["key"](record, self.venues)

    def signature(self, record):
        return self.hasher.signature_of("\n".join(str(record.get(f) or "") for f in self.spec["text"]))

    def add(self, record_id, record, answer):
        """Index a verified record (history at start; incoming tasks only after verify.py PASS)."""
        key, sig = self.key(record), self.signature(record)
        self.entries[record_id] = (key, answer, sig)
        self.by_key[key].append(record_id)
        self.lsh.add(record_id, sig)

    def _calibrate(self):
        """Smallest safe threshold: just above the most similar history pair with the same
        fields but a different answer (a visible hard negative). 0 when fields are sufficient."""
        if self.spec["sufficient"]:
            return 0.0
        worst = 0.0
        for ids in self.by_key.values():
            for a, b in itertools.combinations(ids, 2):
                if _canon(self.entries[a][1]) != _canon(self.entries[b][1]):
                    worst = max(worst, MinHasher.similarity(self.entries[a][2], self.entries[b][2]))
        return round(min(MAX_THRESHOLD, max(MIN_THRESHOLD, worst + MARGIN)), 3)

    def lookup(self, task):
        """(answer to reuse or None, decision details for the results row)."""
        key, sig = self.key(task), self.signature(task)
        candidates = {rid: "lsh" for rid in self.lsh.query(sig)}
        if self.spec["sufficient"]:  # fields decide: also catch paraphrases LSH misses
            for rid in self.by_key.get(key, ()):
                candidates.setdefault(rid, "key")
        gated = [(rid, src, MinHasher.similarity(sig, self.entries[rid][2]))
                 for rid, src in candidates.items() if self.entries[rid][0] == key]
        passing = [g for g in gated if g[2] >= self.threshold]
        info = {"candidates": len(candidates), "gated": len(gated), "threshold": self.threshold,
                "best_gated_sim": round(max((g[2] for g in gated), default=0.0), 4),
                "reuse_source": None, "matched_id": None, "match_sim": None, "conflict": False}
        if not passing:
            return None, info
        if len({_canon(self.entries[rid][1]) for rid, _, _ in passing}) > 1:
            info["conflict"] = True  # equally valid matches disagree: let the agent decide
            return None, info
        rid, src, sim = max(passing, key=lambda g: g[2])
        info.update(reuse_source=src, matched_id=rid, match_sim=round(sim, 4))
        return self.entries[rid][1], info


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

def solve_task(dataset, dataset_dir, task_path, task, grade, work_root, transcript_dir, policy=None,
               content_reuse=False):
    """Run one task end to end (reuse or agent, then verify) and return its metrics row."""
    workdir = os.path.join(work_root, dataset, task["tid"])
    make_workdir(dataset_dir, task_path, task, workdir)

    meter = Meter()
    start = time.perf_counter()
    reused, info, error, folding = None, {}, None, None
    if policy is not None:
        reused, info = policy.lookup(task)
    lookup_s = time.perf_counter() - start

    if reused is not None:
        with open(os.path.join(workdir, "answer.json"), "w", encoding="utf-8") as handle:
            json.dump(reused, handle)
    else:
        cache = content.ContentReuse() if content_reuse else None
        tools = content.content_tools(workdir, cache) if cache else None
        agent = Harness(workdir, model=MODEL, on_event=meter, extra_tools=tools,
                        enable_subagents=False, max_turns=MAX_TURNS, persist=False)
        try:
            agent.run(PROMPT)
        except Exception as exc:  # API failure etc.: record it, grade whatever is on disk
            error = "%s: %s" % (type(exc).__name__, exc)
        _save_transcript(agent.messages, os.path.join(transcript_dir, task["tid"] + ".jsonl"))
        folding = cache.stats if cache else None
    wall = time.perf_counter() - start

    answer = read_answer(workdir)
    passed, failed = grade_answer(grade, task["tid"], answer)
    index_s = 0.0
    if policy is not None and passed:  # only verified answers ever become reusable
        t = time.perf_counter()
        policy.add(task["tid"], task, answer)
        index_s = time.perf_counter() - t
    return {
        "dataset": dataset, "tid": task["tid"], "seq": task["seq"],
        "pass": passed, "failed_checks": failed, "answer": answer, "reused": reused is not None,
        "requests": meter.requests, "tool_calls": meter.tool_calls, "tools": dict(meter.tools),
        "input_tokens": meter.input_tokens, "output_tokens": meter.output_tokens,
        "tool_output_chars": meter.tool_output_chars,
        "wall_s": round(wall + index_s, 3), "model_time_s": round(meter.model_time, 3),
        "tool_time_s": round(meter.tool_time, 3),
        "overhead_s": round(lookup_s + index_s + (folding["seconds"] if folding else 0.0), 4),
        "turn_limit_hit": meter.requests > MAX_TURNS, "error": error, **info,
        **(_content_fields(folding) if content_reuse else {}),
    }


def _content_fields(stats):
    """Folding statistics for the row; a task answered by task-level reuse folded nothing."""
    stats = stats or dict.fromkeys(content.ContentReuse().stats, 0)
    return {"content_outputs": stats["outputs"], "content_folds_exact": stats["folds_exact"],
            "content_folds_near": stats["folds_near"], "content_rejected": stats["rejected"],
            "tool_chars_original": stats["chars_original"], "tool_chars_emitted": stats["chars_emitted"],
            "content_s": round(stats["seconds"], 4)}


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


def append_row(path, row):
    with _lock:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_dataset(dataset, args, out_dir):
    dataset_dir = os.path.join(args.data_root, dataset)
    grade = load_grader(dataset_dir, dataset)
    rows_path = os.path.join(out_dir, dataset + ".jsonl")
    transcript_dir = os.path.join(out_dir, "transcripts", dataset)
    work_root = os.path.join(args.work_root, args.config)

    tasks = load_tasks(dataset_dir)[:args.limit]
    finished = {row["tid"]: row for row in load_rows(rows_path) if not row["error"]}
    todo = [(path, task) for path, task in tasks if task["tid"] not in finished]
    print("[%s] %d tasks, %d already done, %d to run" % (dataset, len(tasks), len(finished), len(todo)),
          flush=True)

    policy = None
    if args.task_reuse == "on":
        policy = TaskReusePolicy(dataset, os.path.join(dataset_dir, "env"), args.threshold)
        for _, task in tasks:  # resuming: re-index answers that already passed, in arrival order
            row = finished.get(task["tid"])
            if row and row["pass"]:
                policy.add(task["tid"], task, row["answer"])
        _write_index_meta(out_dir, dataset, policy)

    def one(pair):
        row = solve_task(dataset, dataset_dir, pair[0], pair[1], grade, work_root, transcript_dir,
                         policy, args.content_reuse == "on")
        append_row(rows_path, row)
        how = "REUSE(%s %.2f)" % (row["matched_id"], row["match_sim"]) if row["reused"] else "agent"
        folds = ("  folds=%d+%d" % (row["content_folds_exact"], row["content_folds_near"])
                 if "content_outputs" in row else "")
        error = "  ERROR " + row["error"][:80] if row["error"] else ""
        print("  %s %-9s %s %s req=%d tools=%d in_tok=%d %.1fs%s%s" % (
            dataset, row["tid"], "PASS" if row["pass"] else "FAIL", how, row["requests"],
            row["tool_calls"], row["input_tokens"], row["wall_s"], folds, error), flush=True)

    if policy is not None:  # reuse depends on earlier tasks' verified answers: strict seq order
        for pair in todo:
            one(pair)
    else:  # baseline tasks are independent
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(one, todo))
    _print_summary(dataset, rows_path)


def _write_index_meta(out_dir, dataset, policy):
    """Per-dataset threshold and index cost, for the report and the overhead plot."""
    path = os.path.join(out_dir, "index_meta.json")
    with _lock:
        meta = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                meta = json.load(handle)
        meta[dataset] = {"threshold": policy.threshold, "calibrated_threshold": policy.calibrated,
                         "fields_sufficient": policy.spec["sufficient"],
                         "history_size": policy.history_size,
                         "index_build_s": round(policy.build_seconds, 4)}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)


def _print_summary(dataset, rows_path):
    rows = load_rows(rows_path)
    n = len(rows) or 1
    print("[%s] n=%d accuracy=%.1f%% reused=%d mean: requests=%.1f tool_calls=%.1f "
          "input_tokens=%.0f wall=%.1fs" % (
              dataset, len(rows), 100.0 * sum(r["pass"] for r in rows) / n,
              sum(r["reused"] for r in rows), sum(r["requests"] for r in rows) / n,
              sum(r["tool_calls"] for r in rows) / n, sum(r["input_tokens"] for r in rows) / n,
              sum(r["wall_s"] for r in rows) / n), flush=True)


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
                 "workers": args.workers, "threshold": args.threshold, "model": MODEL,
                 "max_turns": MAX_TURNS, "prompt": PROMPT, "spartacus": spartacus_version,
                 "python": sys.version.split()[0]})
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(runs, handle, indent=2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=["all8"],
                        help="dataset names, or 'all8' for %s" % ", ".join(DATASETS8))
    parser.add_argument("--task-reuse", choices=["off", "on"], default="off")
    parser.add_argument("--content-reuse", choices=["off", "on"], default="off")
    parser.add_argument("--threshold", type=float, default=None,
                        help="override the calibrated similarity threshold (default: calibrate)")
    parser.add_argument("--limit", type=int, default=None, help="first N tasks per dataset (by seq)")
    parser.add_argument("--workers", type=int, default=4,
                        help="parallel agents: tasks at a time (baseline) or datasets at a time (reuse)")
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--work-root", default=WORK_ROOT)
    parser.add_argument("--results", default=RESULTS_ROOT,
                        help="results directory; finished tasks found here are skipped, so a new "
                             "directory starts from scratch (default: results/)")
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
    if args.task_reuse == "on":  # tasks are sequential within a dataset, so parallelise datasets
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(lambda ds: run_dataset(ds, args, out_dir), args.datasets))
    else:
        for dataset in args.datasets:
            run_dataset(dataset, args, out_dir)


if __name__ == "__main__":
    main()
