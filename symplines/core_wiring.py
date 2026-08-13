"""Minimal wiring support for the standalone core enumerator.

This module intentionally contains no braid groups, fundamental groups, or
arrangement-specific examples.  It provides validation, conversion to a
rank-three chirotope, and Goodman--Pollack wiring recovery from a chirotope.
"""

from functools import cmp_to_key
from itertools import combinations

from .incidence_enum import normalize_blocks
from .oriented_matroids import (
    Chirotope,
    is_chirotope,
    permute_chirotope,
    rank_two_closure,
    triples,
)


def _reorient_chirotope(chi, mask):
    """Reorient elements whose bits are set in ``mask``."""
    values = []
    for (a, b, c), value in zip(triples(chi.n), chi.values):
        bits = ((mask >> a) & 1) + ((mask >> b) & 1) + ((mask >> c) & 1)
        values.append(-value if bits & 1 else value)
    return Chirotope(chi.n, tuple(values))


def _consecutive_block(pos, lines):
    """Return ``(start, block)`` if ``lines`` occupy consecutive positions."""
    try:
        indices = sorted(pos.index(line) for line in lines)
    except ValueError:
        return None
    start = indices[0]
    size = len(lines)
    if indices != list(range(start, start + size)):
        return None
    return start, tuple(pos[start : start + size])


def _crossing_poset(chi, blocks):
    """Return ``(atom_lines, predecessors)`` for identity-left-order recovery."""
    n = chi.n
    blocks = normalize_blocks(blocks)
    pairs = [frozenset(pair) for pair in combinations(range(n), 2)]
    parent = {pair: pair for pair in pairs}

    def find(pair):
        while parent[pair] != pair:
            parent[pair] = parent[parent[pair]]
            pair = parent[pair]
        return pair

    def union(left, right):
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for block in blocks:
        block_pairs = [frozenset(pair) for pair in combinations(block, 2)]
        if block_pairs:
            for pair in block_pairs[1:]:
                union(block_pairs[0], pair)
    for i, j, k in triples(n):
        if chi.value(i, j, k) == 0:
            union(frozenset((i, j)), frozenset((i, k)))
            union(frozenset((i, j)), frozenset((j, k)))

    atoms = {}
    for pair in pairs:
        atoms.setdefault(find(pair), []).append(pair)
    atom_of = {pair: find(pair) for pair in pairs}
    atom_lines = {}
    for atom, atom_pairs in atoms.items():
        lines = {element for pair in atom_pairs for element in pair}
        expected = {frozenset(pair) for pair in combinations(lines, 2)}
        if expected != set(atom_pairs):
            return None
        atom_lines[atom] = frozenset(lines)

    predecessors = {atom: set() for atom in atoms}
    for i, j, k in triples(n):
        value = chi.value(i, j, k)
        if value == 0:
            if not (
                atom_of[frozenset((i, j))]
                == atom_of[frozenset((i, k))]
                == atom_of[frozenset((j, k))]
            ):
                return None
            continue
        atom_ij = atom_of[frozenset((i, j))]
        atom_ik = atom_of[frozenset((i, k))]
        atom_jk = atom_of[frozenset((j, k))]
        first = atom_ij if value < 0 else atom_jk
        if first == atom_ik:
            return None
        for other in (atom_ij, atom_ik, atom_jk):
            if other != first:
                predecessors[other].add(first)
    return atom_lines, predecessors


def _ready_atom_moves(pos, atom_lines, predecessors, done):
    moves = []
    for atom, lines in atom_lines.items():
        if atom in done or not predecessors[atom] <= done:
            continue
        placed = _consecutive_block(pos, lines)
        if placed is None:
            continue
        start, block = placed
        moves.append((start, atom, block))
    moves.sort(key=lambda item: (-len(item[2]), item[0]))
    return moves


def wiring_events_for_chirotope(chi, blocks):
    """Build identity-left-order events realizing an exact chirotope.

    Crossing atoms are the forced simultaneous pair classes from incidence and
    ``χ = 0`` triples.  Nonzero triples only impose a poset on those atoms.
    Returns ``None`` if this chirotope is not realizable with left order
    ``0, 1, ..., n-1``.  The left order must be a term of an allowable
    sequence, as in the Goodman--Pollack extreme-point construction.
    """
    poset = _crossing_poset(chi, blocks)
    if poset is None:
        return None
    atom_lines, predecessors = poset
    n = chi.n
    expected = n * (n - 1) // 2
    pos = list(range(n))
    done = set()
    events = []
    total = 0
    while total < expected:
        moves = _ready_atom_moves(pos, atom_lines, predecessors, done)
        if not moves:
            return None
        start, atom, block = moves[0]
        size = len(block)
        done.add(atom)
        pos[start : start + size] = reversed(block)
        events.append((start + 1, start + size))
        total += size * (size - 1) // 2
    return events if len(done) == len(atom_lines) else None


def _flats_from_chirotope(chi):
    """Multiple-point blocks implied by vanishing triples."""
    blocks = {
        rank_two_closure(chi, left, right)
        for left, right in combinations(range(chi.n), 2)
    }
    return tuple(sorted(block for block in blocks if len(block) >= 3))


def _cocircuit_from_pair(chi, i, j):
    return [
        0 if k in (i, j) else chi.value(i, j, k)
        for k in range(chi.n)
    ]


def _find_tope(chi):
    """Any tope, by composing cocircuits until no zeros remain."""
    n = chi.n
    if n <= 1:
        return [1] * n
    covector = _cocircuit_from_pair(chi, 0, 1)
    for _ in range(n + 2):
        zeros = [i for i, sign in enumerate(covector) if sign == 0]
        if not zeros:
            return covector
        filled = False
        for e in zeros:
            for i, j in combinations(range(n), 2):
                if e in (i, j) or chi.value(i, j, e) == 0:
                    continue
                extra = _cocircuit_from_pair(chi, i, j)
                covector = [
                    old if old else new
                    for old, new in zip(covector, extra)
                ]
                filled = True
                break
            if filled:
                break
        if not filled:
            break
    return [sign if sign else 1 for sign in covector]


def _is_extreme(chi, e):
    """True if ``e`` is a convex-hull vertex of an acyclic rank-three OM."""
    n = chi.n
    if n <= 2:
        return True
    for f in range(n):
        if f == e:
            continue
        off = [
            (k, chi.value(e, f, k))
            for k in range(n)
            if k != e and k != f
        ]
        signs = [value for _, value in off if value]
        if signs and any(value != signs[0] for value in signs):
            continue
        flat = [e, f] + [k for k, value in off if value == 0]
        if _is_endpoint_of_flat(chi, e, flat):
            return True
    return False


def _is_endpoint_of_flat(chi, e, flat):
    if len(flat) <= 2:
        return True
    outside = [i for i in range(chi.n) if i not in flat]
    if not outside:
        return True
    ordered = _order_collinear(chi, flat, outside[0])
    return ordered[0] == e or ordered[-1] == e


def _order_collinear(chi, points, viewer):
    return sorted(
        points,
        key=cmp_to_key(
            lambda a, b: 0 if a == b else chi.value(viewer, a, b)
        ),
    )


def _order_ray(chi, e, bundle):
    """Order ``bundle`` along the line through ``e``, nearest to ``e`` first."""
    if len(bundle) <= 1:
        return list(bundle)
    collinear = [e, *bundle]
    outside = [i for i in range(chi.n) if i not in collinear]
    if not outside:
        return list(bundle)
    ordered = _order_collinear(chi, collinear, outside[0])
    if ordered[0] == e:
        return ordered[1:]
    if ordered[-1] == e:
        return list(reversed(ordered[:-1]))
    raise AssertionError("extreme element is not an endpoint of its ray")


def _ordered_bundles(chi, e):
    """Local unordered switches of extreme ``e``, linearized in convex order."""
    others = [i for i in range(chi.n) if i != e]
    seen = set()
    bundles = []
    for other in others:
        if other in seen:
            continue
        bundle = [x for x in rank_two_closure(chi, e, other) if x != e]
        seen.update(bundle)
        bundles.append(_order_ray(chi, e, bundle))
    if len(bundles) <= 1:
        return bundles
    return sorted(
        bundles,
        key=cmp_to_key(
            lambda left, right: chi.value(e, left[0], right[0])
        ),
    )


def _gp_left_order(chi):
    """A term of an allowable sequence: extreme point followed by its rays.

    Goodman--Pollack, Theorem 1.7 (iv)⇒(vi): after elementary transformations
    the moves ``eS_1, ..., eS_p`` are consecutive, so some term is
    ``e, S_1, ..., S_p``.
    """
    n = chi.n
    if n <= 1:
        return list(range(n))
    extreme = next((e for e in range(n) if _is_extreme(chi, e)), None)
    if extreme is None:
        return None
    bundles = _ordered_bundles(chi, extreme)
    return [extreme] + [item for bundle in bundles for item in bundle]


def wiring_from_chirotope(chi):
    """Return ``(events, phi)`` for a wiring in the class of ``chi``.

    Reorient so the OM is acyclic (any tope), take the Goodman--Pollack
    extreme-point permutation as left order, and greedily reverse ready
    crossing atoms.  ``phi`` maps one-based symbols to one-based wire ids.
    """
    n = chi.n
    if n <= 1:
        return [], {1: 1} if n == 1 else {}
    tope = _find_tope(chi)
    oriented = chi
    mask = 0
    for index, sign in enumerate(tope):
        if sign < 0:
            mask |= 1 << index
    if mask:
        oriented = _reorient_chirotope(chi, mask)
    left = _gp_left_order(oriented)
    if left is None or sorted(left) != list(range(n)):
        return None
    symbol_to_wire = [0] * n
    for wire, symbol in enumerate(left):
        symbol_to_wire[symbol] = wire
    chi_wire = permute_chirotope(oriented, symbol_to_wire)
    blocks_wire = [
        [symbol_to_wire[element] for element in block]
        for block in _flats_from_chirotope(oriented)
    ]
    events = wiring_events_for_chirotope(chi_wire, blocks_wire)
    if events is None:
        return None
    phi = {symbol + 1: symbol_to_wire[symbol] + 1 for symbol in range(n)}
    return events, phi


def check_wiring(events, d):
    """Validate a generalized wiring and return its crossing blocks."""
    pos = list(range(1, d + 1))
    crossed = set()
    event_wires = []
    for a, b in events:
        if not 1 <= a < b <= d:
            raise ValueError(f"bad event {(a, b)} for d={d}")
        block = pos[a - 1:b]
        for u, v in combinations(block, 2):
            pair = frozenset((u, v))
            if pair in crossed:
                raise ValueError(f"wires {u},{v} cross twice")
            crossed.add(pair)
        event_wires.append(frozenset(block))
        pos[a - 1:b] = reversed(pos[a - 1:b])
    expected = d * (d - 1) // 2
    if len(crossed) != expected:
        raise ValueError(f"only {len(crossed)}/{expected} pairs cross")
    return event_wires


def chirotope_from_wiring(events, d, check=True):
    """Return the zero-based rank-three chirotope of a wiring."""
    if check:
        check_wiring(events, d)
    pos = list(range(d))
    pair_event = {}
    for event_index, (a, b) in enumerate(events):
        block = pos[a - 1:b]
        for u, v in combinations(block, 2):
            pair_event[tuple(sorted((u, v)))] = event_index
        pos[a - 1:b] = reversed(block)

    values = []
    for i, j, k in combinations(range(d), 3):
        times = {
            (i, j): pair_event[(i, j)],
            (i, k): pair_event[(i, k)],
            (j, k): pair_event[(j, k)],
        }
        if len(set(times.values())) == 1:
            values.append(0)
            continue
        first = min(times, key=times.get)
        if first == (i, j):
            values.append(-1)
        elif first == (j, k):
            values.append(1)
        else:
            raise ValueError("outer pair crosses first in a 3-wire restriction")
    chi = Chirotope(d, tuple(values))
    if not is_chirotope(chi):
        raise ValueError("wiring produced an invalid chirotope")
    return chi


__all__ = [
    "check_wiring",
    "chirotope_from_wiring",
    "wiring_events_for_chirotope",
    "wiring_from_chirotope",
]
