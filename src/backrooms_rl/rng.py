"""Exact Python port of the game's mulberry32 PRNG (src/util/rng.ts).

Bit-for-bit parity with the JS implementation: same seed -> same maze.
All arithmetic masked to 32 bits; JS >>> maps to plain >> on the unsigned
representation.
"""

from collections.abc import Callable

MASK = 0xFFFFFFFF

Rng = Callable[[], float]


def mulberry32(seed: int) -> Rng:
    a = seed & MASK

    def rng() -> float:
        nonlocal a
        a = (a + 0x6D2B79F5) & MASK
        t = ((a ^ (a >> 15)) * (a | 1)) & MASK
        t = ((t + (((t ^ (t >> 7)) * (t | 61)) & MASK)) ^ t) & MASK
        return ((t ^ (t >> 14)) & MASK) / 4294967296

    return rng


def rand_int(rng: Rng, lo: int, hi: int) -> int:
    """Mirror of randInt: inclusive bounds."""
    return lo + int(rng() * (hi - lo + 1))
