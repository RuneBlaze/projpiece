"""Small utility helpers."""

from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import Iterable


_DICE_TERM = re.compile(
    r"""
    ^
    (?P<count>\d*)d(?P<sides>\d+)
    (?P<keepdrop>(?:kh|kl|dh|dl)\d+)?   # keep/drop highest/lowest
    (?P<explode>!)?                     # explode on max
    $
    """,
    re.VERBOSE,
)


@dataclass
class DiceContext:
    rng: random.Random


def _get_rng(ctxt: DiceContext | None) -> random.Random:
    if ctxt and ctxt.rng:
        return ctxt.rng
    return random.Random()


def _roll_die(rng: random.Random, sides: int, explode: bool) -> int:
    if sides <= 0:
        return 0
    roll = rng.randint(1, sides)
    total = roll
    if explode:
        while roll == sides:
            roll = rng.randint(1, sides)
            total += roll
    return total


def _apply_keep_drop(rolls: list[int], keepdrop: str | None) -> Iterable[int]:
    if not keepdrop:
        return rolls
    mode = keepdrop[:2]
    try:
        count = int(keepdrop[2:])
    except ValueError:
        return rolls
    count = max(0, min(count, len(rolls)))
    sorted_rolls = sorted(rolls, reverse=(mode in ("kh", "dh")))
    if mode in ("kh", "kl"):
        return sorted_rolls[:count]
    return sorted_rolls[count:]


def dice(expr_or_n: int | str, sides: int | None = None, *, ctxt: DiceContext | None = None) -> int:
    """Roll dice.

    Supported signatures:
    - dice(n, sides): roll n dice with given sides.
    - dice("2d6+1d4-2"): DnD-style expression with extensions.

    Extensions:
    - khN / klN: keep highest/lowest N dice (e.g., 4d6kh3).
    - dhN / dlN: drop highest/lowest N dice (e.g., 4d6dl1).
    - !: exploding dice on max roll (e.g., 1d6!).
    """
    rng = _get_rng(ctxt)

    if sides is not None:
        n = int(expr_or_n)
        return sum(_roll_die(rng, int(sides), False) for _ in range(max(0, n)))

    expr = str(expr_or_n).replace(" ", "")
    if not expr:
        return 0

    total = 0
    for sign, term in re.findall(r"([+-]?)([^+-]+)", expr):
        if not term:
            continue
        if term.isdigit():
            value = int(term)
        else:
            m = _DICE_TERM.match(term)
            if not m:
                raise ValueError(f"Invalid dice term: {term!r}")
            count = int(m.group("count") or 1)
            sides = int(m.group("sides"))
            keepdrop = m.group("keepdrop")
            explode = bool(m.group("explode"))
            rolls = [_roll_die(rng, sides, explode) for _ in range(max(0, count))]
            kept = _apply_keep_drop(rolls, keepdrop)
            value = sum(kept)
        if sign == "-":
            total -= value
        else:
            total += value
    return total
