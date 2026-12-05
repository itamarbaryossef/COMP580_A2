"""COMP 480/580 Assignment 2 -- minhash.py: MinHash signatures and LSH similarity search.

A text becomes a set of three-word shingles; a MinHash signature keeps, for each of 128 hash
functions, the minimum hash over that set. For two sets A and B and one random hash function,
Pr[min h(A) == min h(B)] = J(A, B), so the fraction of equal signature slots estimates the Jaccard
similarity (standard error sqrt(J(1-J)/128) <= 0.044). LSH splits the 128 slots into 32 bands of
4 rows: two items become candidates when any band matches exactly, which happens with probability
1 - (1 - J^4)^32 -- about 0.5 at J = 0.42 and almost 1 above J = 0.6.

Only `hashlib` is used as a hashing library (one 64-bit base hash per shingle); the 128 hash
functions, signatures, similarity estimate and banding are implemented here.
"""

import hashlib
import random
import re

NUM_PERM = 128
SEED = 580
_PRIME = (1 << 61) - 1  # Mersenne prime, larger than any 60-bit reduced base hash
_TOKEN = re.compile(r"[a-z0-9]+")
_DIGITS = re.compile(r"\d+")
_HEXISH = re.compile(r"^[0-9a-f]+$")


def tokens(text, mask_numbers=False):
    """Lower-cased alphanumeric words (the same tokens as assignment2/datasets/common.py).

    With mask_numbers, every number -- and every hex-like id containing a digit -- becomes "0",
    so two files that differ only in values look like the same template (used for tool output).
    """
    words = _TOKEN.findall(str(text).lower())
    if mask_numbers:
        words = ["0" if _HEXISH.match(w) and any(c.isdigit() for c in w) else _DIGITS.sub("0", w)
                 for w in words]
    return words


def shingles(text, k=3, mask_numbers=False):
    """The set of k-word shingles; a text shorter than k words is one shingle of all its words."""
    words = tokens(text, mask_numbers)
    if 0 < len(words) < k:
        return {" ".join(words)}
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def _base_hash(shingle):
    """A stable 64-bit hash (Python's hash() is salted per process, so not reproducible)."""
    return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big")


class MinHasher:
    """128 universal hash functions h_i(x) = (a_i * x + b_i) mod p, fixed by the seed."""

    def __init__(self, num_perm=NUM_PERM, seed=SEED):
        rng = random.Random(seed)
        self.num_perm = num_perm
        self.params = [(rng.randrange(1, _PRIME), rng.randrange(0, _PRIME)) for _ in range(num_perm)]

    def signature(self, shingle_set):
        """Per hash function, the minimum over the set; an empty set gets an all-sentinel signature."""
        if not shingle_set:
            return (_PRIME,) * self.num_perm
        xs = [_base_hash(s) % _PRIME for s in shingle_set]
        return tuple(min((a * x + b) % _PRIME for x in xs) for a, b in self.params)

    def signature_of(self, text, mask_numbers=False):
        return self.signature(shingles(text, mask_numbers=mask_numbers))

    @staticmethod
    def similarity(sig_a, sig_b):
        """Estimated Jaccard: the fraction of slots where the two signatures agree."""
        return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


class LSHIndex:
    """Banded LSH over MinHash signatures: bands * rows must equal the signature length."""

    def __init__(self, bands=32, rows=4):
        self.bands, self.rows = bands, rows
        self.buckets = [{} for _ in range(bands)]
        self.signatures = {}

    def _bands(self, sig):
        assert len(sig) == self.bands * self.rows, "signature length must be bands * rows"
        for i in range(self.bands):
            yield i, sig[i * self.rows:(i + 1) * self.rows]

    def add(self, key, sig):
        self.signatures[key] = sig
        for i, band in self._bands(sig):
            self.buckets[i].setdefault(band, []).append(key)

    def query(self, sig):
        """Keys sharing at least one identical band with sig."""
        found = set()
        for i, band in self._bands(sig):
            found.update(self.buckets[i].get(band, ()))
        return found

    def search(self, sig, min_sim=0.0):
        """Candidates ranked by estimated Jaccard, keeping those at or above min_sim."""
        scored = [(key, MinHasher.similarity(sig, self.signatures[key])) for key in self.query(sig)]
        return sorted((pair for pair in scored if pair[1] >= min_sim), key=lambda p: -p[1])
