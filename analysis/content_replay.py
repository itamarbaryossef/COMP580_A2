"""Offline replay of content-level reuse over the baseline transcripts (no model calls).

Every read_file / grep / bash result in a baseline trajectory is passed through ContentReuse in
order, as the live wrappers would. Reported per dataset and similarity threshold: folds, tool-output
characters saved, and an input-token estimate that counts each saved token once for every later
model request of that trajectory (chars / 4 per token). It is an estimate only: in a live run the
agent sees the folded outputs and may act differently.

    python3 analysis/content_replay.py   # -> results/content_replay.csv
"""

import argparse
import csv
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import content  # noqa: E402
import policy  # noqa: E402

THRESHOLDS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def replay(path, threshold):
    """Folding stats for one trajectory, plus estimated input tokens saved."""
    messages = [json.loads(line) for line in open(path, encoding="utf-8")]
    requests_after = []  # for each message index: model requests still to come
    remaining = sum(m["role"] == "assistant" for m in messages)
    for m in messages:
        if m["role"] == "assistant":
            remaining -= 1
        requests_after.append(remaining + 1)  # the next request re-sends this message too
    cache, pending, tokens_saved = content.ContentReuse(threshold), [], 0.0
    for i, m in enumerate(messages):
        if m["role"] == "assistant":
            pending = list(m.get("tool_calls") or [])
        elif m["role"] == "tool":
            call = pending.pop(0) if pending else {"name": m["name"], "args": {}}
            if m["name"] in content.WRAPPED:
                folded = cache.process(content._label(call["name"], call["args"]), m["text"])
                tokens_saved += (len(m["text"]) - len(folded)) / 4 * max(requests_after[i] - 1, 0)
    return cache.stats, tokens_saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=policy.RESULTS_ROOT,
                        help="results directory to read and write (default: results/)")
    policy.RESULTS_ROOT = os.path.abspath(parser.parse_args().results)
    rows = []
    for dataset in policy.DATASETS8:
        paths = sorted(glob.glob(os.path.join(policy.RESULTS_ROOT, "baseline", "transcripts", dataset, "*.jsonl")))
        baseline_tokens = sum(r["input_tokens"] for r in policy.load_rows(
            os.path.join(policy.RESULTS_ROOT, "baseline", dataset + ".jsonl")))
        for threshold in THRESHOLDS:
            total = dict.fromkeys(["outputs", "folds_exact", "folds_near", "rejected",
                                   "chars_original", "chars_emitted", "seconds"], 0)
            saved = 0.0
            for path in paths:
                stats, tokens = replay(path, threshold)
                saved += tokens
                for k in total:
                    total[k] += stats[k]
            row = {"dataset": dataset, "threshold": threshold, **total,
                   "chars_saved_pct": round(100 * (1 - total["chars_emitted"] / max(total["chars_original"], 1)), 2),
                   "est_input_tokens_saved": round(saved),
                   "est_input_tokens_saved_pct": round(100 * saved / baseline_tokens, 2),
                   "ms_per_output": round(1000 * total["seconds"] / max(total["outputs"], 1), 3)}
            rows.append(row)
            print("%-10s tau=%.1f folds=%3d exact + %3d near (rejected %2d)  tool chars -%5.1f%%  "
                  "est. input tokens -%4.1f%%  %.2f ms/output" % (
                      dataset, threshold, row["folds_exact"], row["folds_near"], row["rejected"],
                      row["chars_saved_pct"], row["est_input_tokens_saved_pct"], row["ms_per_output"]))
    with open(os.path.join(policy.RESULTS_ROOT, "content_replay.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
