"""Validate minhash.py against exact Jaccard (no model calls).

  * accuracy: MinHash estimate vs exact Jaccard of the same 3-shingle sets, over pairs of task texts
    (history + incoming) from the 8 datasets: all same-key pairs plus a seeded random sample;
  * LSH: fraction of pairs that become candidates, per Jaccard bin, vs 1 - (1 - J^4)^32;
  * cost: milliseconds per signature; determinism: identical signatures across processes.

    python3 analysis/check_minhash.py   # -> results/minhash_check.json, results/minhash_pairs.csv
"""

import argparse
import csv
import itertools
import json
import math
import os
import random
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import policy  # noqa: E402
from minhash import LSHIndex, MinHasher, shingles  # noqa: E402

RANDOM_PAIRS = 1500
DETERMINISM_SNIPPET = ("import sys; sys.path.insert(0, %r); from minhash import MinHasher; "
                       "print(hash(MinHasher().signature_of('the quick brown fox jumps over the lazy dog')))")


def records(dataset):
    """(key, text) for every history record and incoming task of a dataset."""
    env = os.path.join(policy.DATA_ROOT, dataset, "env")
    reuse = policy.TaskReusePolicy(dataset, env)
    with open(os.path.join(env, "history.jsonl"), encoding="utf-8") as handle:
        items = [json.loads(line) for line in handle if line.strip()]
    items += [task for _, task in policy.load_tasks(os.path.join(policy.DATA_ROOT, dataset))]
    text = lambda r: "\n".join(str(r.get(f) or "") for f in reuse.spec["text"])
    return [(reuse.key(r), text(r)) for r in items]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=policy.RESULTS_ROOT,
                        help="results directory to read and write (default: results/)")
    policy.RESULTS_ROOT = os.path.abspath(parser.parse_args().results)
    hasher, rng = MinHasher(), random.Random(580)
    pairs, sig_times = [], []
    for dataset in policy.DATASETS8:
        items = records(dataset)
        sets = [shingles(t) for _, t in items]
        sigs = []
        for s in sets:
            start = time.perf_counter()
            sigs.append(hasher.signature(s))
            sig_times.append((time.perf_counter() - start) * 1000)
        lsh = LSHIndex()
        for i, sig in enumerate(sigs):
            lsh.add(i, sig)
        same_key = [(i, j) for i, j in itertools.combinations(range(len(items)), 2)
                    if items[i][0] == items[j][0]]
        sample = {tuple(sorted(rng.sample(range(len(items)), 2))) for _ in range(RANDOM_PAIRS)}
        for i, j in set(same_key) | sample:
            exact = len(sets[i] & sets[j]) / len(sets[i] | sets[j])
            pairs.append({"dataset": dataset, "exact": round(exact, 4),
                          "estimate": MinHasher.similarity(sigs[i], sigs[j]),
                          "candidate": j in lsh.query(sigs[i])})

    errors = [p["estimate"] - p["exact"] for p in pairs]
    within = sum(abs(e) <= 3 * math.sqrt(max(p["exact"] * (1 - p["exact"]), 1e-9) / 128) + 1e-9
                 for e, p in zip(errors, pairs))
    bins = []
    for lo in [round(0.1 * b, 1) for b in range(10)]:
        inside = [p for p in pairs if lo <= p["exact"] < lo + 0.1 or (lo == 0.9 and p["exact"] == 1.0)]
        if inside:
            mid = lo + 0.05
            bins.append({"bin": "%.1f-%.1f" % (lo, lo + 0.1), "pairs": len(inside),
                         "candidate_rate": round(sum(p["candidate"] for p in inside) / len(inside), 3),
                         "theory_at_mid": round(1 - (1 - mid ** 4) ** 32, 3),
                         "mean_abs_error": round(sum(abs(p["estimate"] - p["exact"]) for p in inside)
                                                 / len(inside), 4)})
    digests = {subprocess.run([sys.executable, "-c", DETERMINISM_SNIPPET % ROOT], capture_output=True,
                              text=True, env={**os.environ, "PYTHONHASHSEED": seed}).stdout.strip()
               for seed in ("1", "2", "3")}
    summary = {"pairs": len(pairs), "mean_abs_error": round(sum(map(abs, errors)) / len(errors), 4),
               "max_abs_error": round(max(map(abs, errors)), 4),
               "fraction_within_3_sigma": round(within / len(pairs), 4),
               "ms_per_signature_mean": round(sum(sig_times) / len(sig_times), 3),
               "ms_per_signature_max": round(max(sig_times), 3),
               "deterministic_across_processes": len(digests) == 1, "lsh_bins": bins}
    with open(os.path.join(policy.RESULTS_ROOT, "minhash_check.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    with open(os.path.join(policy.RESULTS_ROOT, "minhash_pairs.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
