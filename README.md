# COMP 480/580 Assignment 2: MinHash reuse for the Spartacus agent

Task-level and content-level reuse, based on MinHash, for the Spartacus agent harness.

## Files

| Path | Contents |
|---|---|
| `minhash.py` | MinHash signatures (3-word shingles, 128 hash functions) and the LSH index |
| `policy.py` | Task-level reuse and the experiment runner (entry point) |
| `content.py` | Content-level reuse (wrappers around Spartacus' `read_file`, `grep` and `bash`) |
| `analysis/` | Scripts that build the tables, plots and offline analyses from saved results |
| `assignment2/datasets/` | Datasets and verifiers |
| `results/` | Saved results: one directory per configuration, plus `tables/` and `plots/` |

## Setup

Requires Python 3.10+ and a Gemini API key.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install "git+https://github.com/sahiljoshi515/Spartacus" matplotlib
```

Create `~/.config/spartacus/env` with your key:

```
GEMINI_API_KEY=<your key>
```

Exporting `GEMINI_API_KEY` in the shell works too.

## Quick test

This runs the first 3 configs tasks with both kinds of reuse enabled:

```bash
.venv/bin/python policy.py --datasets configs --task-reuse on --content-reuse on --limit 3
```

## Running the agent

All runs go through `policy.py`. Each configuration writes to its own directory:

```bash
# Baseline (no reuse)                                  -> results/baseline/
.venv/bin/python policy.py --datasets all8 --workers 8

# Task-level reuse                                     -> results/task/
.venv/bin/python policy.py --datasets all8 --task-reuse on --workers 8

# Content-level reuse                                  -> results/content/
.venv/bin/python policy.py --datasets all8 --content-reuse on --workers 8

# Task-level + content-level reuse                     -> results/both/
.venv/bin/python policy.py --datasets all8 --task-reuse on --content-reuse on --workers 8
```

| Option | Description |
|---|---|
| `--datasets` | `all8` (tickets, bugs, citations, configs, hosts, code, revisions, threads) or one or more dataset names |
| `--task-reuse on\|off` | Enable task-level reuse (default `off`) |
| `--content-reuse on\|off` | Enable content-level reuse (default `off`) |
| `--workers N` | Number of runs in parallel: tasks when task reuse is off, datasets when it is on (default 4) |
| `--limit N` | Run only the first N tasks of each dataset |
| `--threshold T` | Override the automatically calibrated task-level similarity threshold |
| `--results DIR` | Directory the results are written to (default `results`) |
| `--work-root DIR` | Directory for the agent's working directories (default `<system temp dir>/comp580-a2-runs`) |

If a run is interrupted, rerun the same command to resume it. Finished tasks are skipped, and tasks that failed with an API error are retried.

### Running from scratch

The repository already contains our results in `results/`, so the commands above skip every task and finish immediately. To run all tasks again, write to a new directory with `--results`. This leaves `results/` unchanged:

```bash
.venv/bin/python policy.py --datasets all8 --workers 8 --results fresh
.venv/bin/python policy.py --datasets all8 --task-reuse on --workers 8 --results fresh
.venv/bin/python policy.py --datasets all8 --content-reuse on --workers 8 --results fresh
.venv/bin/python policy.py --datasets all8 --task-reuse on --content-reuse on --workers 8 --results fresh
```

Then pass `--results fresh` to every command in [Reproducing the tables, plots and analyses](#reproducing-the-tables-plots-and-analyses), for example `.venv/bin/python analysis/tables.py --results fresh`.

To start over again, delete `fresh/` or use another directory name. The agent samples at temperature 0.4, so a new run gives numbers close to the reported ones but not identical. A full run of the four configurations makes about 17,000 model requests (about 170M input tokens).

### Outputs

Each run writes the following to `results/<config>/`:

- `<dataset>.jsonl`: one row per task (verdict, tool calls, model requests, input/output tokens, time, MinHash overhead, reuse details)
- `run_meta.json`: run settings
- `index_meta.json`: calibrated threshold and index build time per dataset (task-reuse runs only)
- `transcripts/<dataset>/<task>.jsonl`: agent transcripts (git-ignored)

The agent's working directories are created under `<system temp dir>/comp580-a2-runs/`.

## Reproducing the tables, plots and analyses

These scripts only read saved results and make no model calls. Run the baseline before the sweep and replay scripts. By default they use `results/`; add `--results DIR` to use another directory.

```bash
# Per-configuration summary         -> results/<config>/summary.csv
for c in baseline task content both; do .venv/bin/python analysis/summarize.py --config $c; done

# Result tables                     -> results/tables/<config>.csv, .md, .tex
.venv/bin/python analysis/tables.py

# Report plots                      -> results/plots/*.png
.venv/bin/python analysis/plots.py

# Task-level threshold sweep        -> results/threshold_sweep.csv
.venv/bin/python analysis/threshold_sweep.py

# MinHash accuracy and LSH check    -> results/minhash_check.json, results/minhash_pairs.csv
.venv/bin/python analysis/check_minhash.py

# Content-level threshold sweep     -> results/content_replay.csv
.venv/bin/python analysis/content_replay.py

# Content-level tokens avoided      -> results/<config>/content_savings.csv
.venv/bin/python analysis/content_savings.py --config content
.venv/bin/python analysis/content_savings.py --config both
```

`content_replay.py` and `content_savings.py` need the agent transcripts and working directories, which exist only after you run the corresponding configuration locally. The other scripts work from the saved results in the repository.
