"""COMP 480/580 Assignment 2 -- content.py: content-level reuse of tool outputs.

Every tool result is appended to the conversation and re-sent on every later model request, so a
near-copy of something the model has already read is paid for again and again. ContentReuse keeps,
per trajectory, the tool outputs the model has seen in full; for a new output it

  1. finds the most similar earlier output with MinHash/LSH over number-masked 3-shingles
     (masking lets two files of one template match even though their values differ),
  2. computes the exact line diff against it on the *raw* text, so every changed value,
     identifier and key is shown verbatim and unchanged lines are byte-identical to what the
     model already read,
  3. rebuilds the new output from the earlier one plus that diff and checks it is identical,
  4. returns "[reuse] <earlier output> except these lines" only when the rebuild is exact and the
     result is at most half the size; otherwise it returns the original output untouched.

The wrappers keep each Spartacus tool's name, description and parameters, so the model sees the
same tool list in every configuration; only some outputs are shorter.
"""

import difflib
import re
import time

from spartacus import Tool
from spartacus.tools import core_tools

from minhash import LSHIndex, MinHasher

WRAPPED = ("read_file", "grep", "bash")
MIN_CHARS = 400        # smaller outputs are not worth folding
MIN_SIMILARITY = 0.6   # estimated Jaccard (number-masked) to an earlier output
MAX_RATIO = 0.5        # the folded text must be at most half of the original
_LINE_NO = re.compile(r"^(\d+)\t")


def _label(name, args):
    """How the model will recognise the earlier call, e.g. read_file(path=config/dev.yaml)."""
    shown = ", ".join("%s=%s" % (k, " ".join(str(v).split())[:60]) for k, v in args.items())
    return "%s(%s)" % (name, shown)


def _split(output):
    """Lines without read_file's 'N<TAB>' prefixes, and whether every line carried one."""
    lines = output.split("\n")
    numbered = all(_LINE_NO.match(line) for line in lines)
    return ([_LINE_NO.sub("", line, count=1) for line in lines] if numbered else lines), numbered


def _parent(lines, j):
    """'[in database:] ' -- the nearest earlier line with less indentation, for an indented line."""
    indent = len(lines[j]) - len(lines[j].lstrip())
    if not indent:
        return ""
    for k in range(j - 1, -1, -1):
        text = lines[k]
        if text.strip() and len(text) - len(text.lstrip()) < indent:
            return "[in %s] " % text.strip()[:40]
    return ""


class ContentReuse:
    """Per-trajectory memory of full tool outputs, and the folding decision for new ones."""

    def __init__(self, min_similarity=MIN_SIMILARITY):
        self.hasher, self.lsh = MinHasher(), LSHIndex(bands=32, rows=4)
        self.seen = {}  # id -> (label, output, lines, numbered)
        self.min_similarity = min_similarity
        self.stats = {"outputs": 0, "folds_exact": 0, "folds_near": 0, "rejected": 0,
                      "chars_original": 0, "chars_emitted": 0, "seconds": 0.0}

    def process(self, label, output):
        """The text to give the model instead of `output` (often `output` itself)."""
        start = time.perf_counter()
        output = str(output)
        result = self._fold(label, output)
        self.stats["outputs"] += 1
        self.stats["chars_original"] += len(output)
        self.stats["chars_emitted"] += len(result)
        self.stats["seconds"] += time.perf_counter() - start
        return result

    def _fold(self, label, output):
        if len(output) < MIN_CHARS or output.startswith(("ERROR", "BLOCKED")):
            return output
        sig = self.hasher.signature_of(output, mask_numbers=True)
        for rid, _ in self.lsh.search(sig, self.min_similarity):
            ref_label, ref_output, ref_lines, ref_numbered = self.seen[rid]
            if output == ref_output:
                self.stats["folds_exact"] += 1
                return "[reuse] %s: identical to the output of %s shown earlier (%d lines)." % (
                    label, ref_label, output.count("\n") + 1)
            folded = self._diff(label, output, ref_label, ref_lines, ref_numbered)
            if folded is not None:
                self.stats["folds_near"] += 1
                return folded
            self.stats["rejected"] += 1
            break  # only the best match is tried; anything else would save even less
        rid = len(self.seen)  # shown in full: it may serve as a reference later
        self.seen[rid] = (label,) + (output,) + _split(output)
        self.lsh.add(rid, sig)
        return output

    def _diff(self, label, output, ref_label, ref_lines, ref_numbered):
        """'[reuse] ... except:' text, or None when it is not exact or not small enough."""
        lines, numbered = _split(output)
        if numbered != ref_numbered:
            return None
        ops = difflib.SequenceMatcher(None, ref_lines, lines, autojunk=False).get_opcodes()
        body, rebuilt = [], []
        for tag, i1, i2, j1, j2 in ops:
            if tag == "equal":
                rebuilt += ref_lines[i1:i2]
                continue
            if tag in ("replace", "delete"):
                body.append("- removed earlier lines %d-%d:" % (i1 + 1, i2) if tag == "delete" else
                            "~ earlier lines %d-%d are replaced by:" % (i1 + 1, i2))
                # Spell out what disappeared whenever lines are dropped (e.g. a missing key),
                # so the model need not work it out from the earlier output.
                if tag == "delete" or i2 - i1 != j2 - j1:
                    body += ["    was: %s" % ref_lines[i] for i in range(i1, i2)]
            if tag == "insert":
                body.append("+ inserted after earlier line %d:" % i1)
            for j in range(j1, j2):
                body.append("  L%d  %s%s" % (j + 1, _parent(lines, j), lines[j]))
            rebuilt += lines[j1:j2]
        if numbered:  # check the rebuild against the exact text the tool produced
            rebuilt = ["%d\t%s" % (n, line) for n, line in enumerate(rebuilt, 1)]
        if "\n".join(rebuilt) != output:
            return None
        folded = ("[reuse] %s: %d lines, identical to the output of %s shown earlier except the "
                  "lines below (L = line number in this output; every other line is unchanged):\n%s"
                  % (label, len(lines), ref_label, "\n".join(body)))
        return folded if len(folded) <= MAX_RATIO * len(output) else None


def content_tools(workdir, cache):
    """Spartacus' read_file / grep / bash with their outputs passed through `cache`.

    Given to Harness(extra_tools=...), these replace the built-ins of the same name.
    """
    def wrap(tool):
        def run(**args):
            return cache.process(_label(tool.name, args), tool.run(**args))
        return Tool(tool.name, tool.spec, run)
    return [wrap(t) for t in core_tools(workdir) if t.name in WRAPPED]
