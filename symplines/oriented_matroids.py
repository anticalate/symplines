"""Rank-three oriented matroids with a prescribed incidence structure.

For a line arrangement, a sorted triple of line labels has chirotope value
zero exactly when the three lines belong to one multiple point.  The signs of
all other triples are constrained by the three-term Grassmann--Pluecker
axiom.  This module encodes those constraints as SAT, removes reorientation
freedom by a GF(2) gauge, and removes relabelling freedom using the
automorphism group of the incidence graph.

Changing one nonzero chirotope value while retaining the axioms is only a
generalized mutation.  Local moves used for isotopy reduction are certified
instead by contracting their entire support to a valid rank-two-flat wall.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from typing import Iterable, Iterator, Sequence

import pycosat

from .incidence_enum import IncidenceRecord, incidence_graph, normalize_blocks


Triple = tuple[int, int, int]


def triples(n: int) -> tuple[Triple, ...]:
    return tuple(combinations(range(n), 3))


def zero_triples(
    blocks: Sequence[Sequence[int]], n: int
) -> frozenset[Triple]:
    """Triples forced to be concurrent by the multiple-point blocks."""
    zeros: set[Triple] = set()
    for block in normalize_blocks(blocks):
        zeros.update(combinations(block, 3))
    return frozenset(zeros)


def _parity(values: Sequence[int]) -> int:
    """Return inversion parity (0 even, 1 odd)."""
    return sum(
        values[i] > values[j]
        for i in range(len(values))
        for j in range(i + 1, len(values))
    ) & 1


def _ordered_value(values: Sequence[int], n: int, a: int, b: int, c: int) -> int:
    if a == b or a == c or b == c:
        return 0
    ordered = (a, b, c)
    key = tuple(sorted(ordered))
    index = _triple_index(n)[key]
    value = values[index]
    return -value if _parity(ordered) else value


_TRIPLE_INDEX_CACHE: dict[int, dict[Triple, int]] = {}


def _triple_index(n: int) -> dict[Triple, int]:
    if n not in _TRIPLE_INDEX_CACHE:
        _TRIPLE_INDEX_CACHE[n] = {t: i for i, t in enumerate(triples(n))}
    return _TRIPLE_INDEX_CACHE[n]


@dataclass(frozen=True)
class Chirotope:
    """A rank-three chirotope stored on lexicographically sorted triples."""

    n: int
    values: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.values) != len(triples(self.n)):
            raise ValueError("wrong number of chirotope values")
        if any(value not in (-1, 0, 1) for value in self.values):
            raise ValueError("chirotope values must lie in {-1,0,1}")

    def value(self, a: int, b: int, c: int) -> int:
        return _ordered_value(self.values, self.n, a, b, c)

    @property
    def word(self) -> str:
        return "".join({-1: "-", 0: "0", 1: "+"}[v] for v in self.values)

    @classmethod
    def from_word(cls, word: str) -> "Chirotope":
        length = len(word)
        n = 0
        while n < 100 and len(triples(n)) < length:
            n += 1
        if len(triples(n)) != length:
            raise ValueError("word length is not a binomial(n,3)")
        decode = {"-": -1, "0": 0, "+": 1}
        try:
            values = tuple(decode[c] for c in word)
        except KeyError as exc:
            raise ValueError(f"bad chirotope character {exc.args[0]!r}") from exc
        return cls(n, values)

    def flipped(self, triple: Triple) -> "Chirotope":
        index = _triple_index(self.n)[tuple(sorted(triple))]
        if self.values[index] == 0:
            raise ValueError("a zero basis cannot be triangle-flipped")
        values = list(self.values)
        values[index] *= -1
        return Chirotope(self.n, tuple(values))

    def changed(
        self, changes: dict[Triple, int]
    ) -> "Chirotope":
        """Return a copy with selected sorted triples replaced."""
        values = list(self.values)
        index = _triple_index(self.n)
        for triple, value in changes.items():
            key = tuple(sorted(triple))
            if len(set(key)) != 3 or key not in index:
                raise ValueError(f"invalid triple {triple}")
            if value not in (-1, 0, 1):
                raise ValueError("chirotope values must lie in {-1,0,1}")
            values[index[key]] = value
        return Chirotope(self.n, tuple(values))


def grassmann_pluecker_terms(
    chi: Chirotope, s: int, rest: Sequence[int]
) -> tuple[int, int, int]:
    """The signed terms in one rank-three three-term GP relation."""
    a, b, c, d = rest
    return (
        chi.value(s, a, b) * chi.value(s, c, d),
        -chi.value(s, a, c) * chi.value(s, b, d),
        chi.value(s, a, d) * chi.value(s, b, c),
    )


def is_chirotope(chi: Chirotope) -> bool:
    """Check a simple rank-three matroid support and all GP sign axioms."""
    if not any(chi.values):
        return False
    # The five-element GP relations alone do not enforce transitivity of
    # newly introduced zero triples.  For a simple rank-three matroid, every
    # pair spans one rank-two flat, so all triples in its closure must vanish.
    for left, right in combinations(range(chi.n), 2):
        closure = rank_two_closure(chi, left, right)
        if any(
            chi.value(*triple) != 0
            for triple in combinations(closure, 3)
        ):
            return False
    for five in combinations(range(chi.n), 5):
        for s in five:
            rest = tuple(i for i in five if i != s)
            terms = grassmann_pluecker_terms(chi, s, rest)
            nonzero = {term for term in terms if term}
            if nonzero and nonzero != {-1, 1}:
                return False
    return True


def _independent_gauge_triples(
    n: int, nonzero: Sequence[Triple]
) -> tuple[Triple, ...]:
    """Choose triples whose incidence vectors span all reorientations."""
    echelon: dict[int, int] = {}
    selected: list[Triple] = []
    for triple in nonzero:
        row = sum(1 << i for i in triple)
        reduced = row
        for pivot in sorted(echelon, reverse=True):
            if reduced & (1 << pivot):
                reduced ^= echelon[pivot]
        if not reduced:
            continue
        pivot = reduced.bit_length() - 1
        for old_pivot, old_row in list(echelon.items()):
            if old_row & (1 << pivot):
                echelon[old_pivot] = old_row ^ reduced
        echelon[pivot] = reduced
        selected.append(triple)
    return tuple(selected)


def _solve_reorientation(
    n: int, equations: Sequence[tuple[int, int]]
) -> int:
    """Solve independent equations ``row dot x = rhs`` over GF(2)."""
    rows = [[int(mask), int(rhs) & 1] for mask, rhs in equations]
    pivot_row = 0
    pivots: list[int] = []
    for column in range(n):
        found = next(
            (r for r in range(pivot_row, len(rows)) if rows[r][0] >> column & 1),
            None,
        )
        if found is None:
            continue
        rows[pivot_row], rows[found] = rows[found], rows[pivot_row]
        for r in range(len(rows)):
            if r != pivot_row and (rows[r][0] >> column & 1):
                rows[r][0] ^= rows[pivot_row][0]
                rows[r][1] ^= rows[pivot_row][1]
        pivots.append(column)
        pivot_row += 1
        if pivot_row == len(rows):
            break
    if pivot_row != len(rows):
        raise ValueError("gauge equations were not independent")
    solution = 0
    for row, column in zip(rows, pivots):
        if row[1]:
            solution |= 1 << column
    return solution


def gauge_normalize(
    chi: Chirotope, gauge: Sequence[Triple] | None = None
) -> Chirotope:
    """Choose the unique representative with all gauge signs positive."""
    ts = triples(chi.n)
    nonzero = [t for t, value in zip(ts, chi.values) if value]
    gauge = tuple(gauge or _independent_gauge_triples(chi.n, nonzero))
    index = _triple_index(chi.n)
    equations = []
    for triple in gauge:
        value = chi.values[index[triple]]
        if value == 0:
            raise ValueError("gauge contains a zero triple")
        mask = sum(1 << i for i in triple)
        equations.append((mask, value < 0))
    reorient = _solve_reorientation(chi.n, equations)
    values = []
    for triple, value in zip(ts, chi.values):
        if value and ((sum(1 << i for i in triple) & reorient).bit_count() & 1):
            value = -value
        values.append(value)
    normalized = Chirotope(chi.n, tuple(values))
    if any(normalized.values[index[t]] != 1 for t in gauge):
        raise AssertionError("failed to normalize reorientation gauge")
    return normalized


def incidence_automorphisms(
    blocks: Sequence[Sequence[int]], n: int
) -> tuple[tuple[int, ...], ...]:
    """Line permutations induced by colour-preserving incidence automorphisms."""
    blocks = normalize_blocks(blocks)
    m = len(blocks)
    graph = incidence_graph(blocks, n)
    group = graph.automorphism_group(
        partition=[list(range(m)), list(range(m, m + n))]
    )
    permutations = {
        tuple(int(g(m + i)) - m for i in range(n))
        for g in group
    }
    return tuple(sorted(permutations))


def permute_chirotope(chi: Chirotope, permutation: Sequence[int]) -> Chirotope:
    """Relabel old element ``i`` as ``permutation[i]``."""
    if sorted(permutation) != list(range(chi.n)):
        raise ValueError("not a permutation")
    index = _triple_index(chi.n)
    values = [0] * len(chi.values)
    for triple, value in zip(triples(chi.n), chi.values):
        image = tuple(permutation[i] for i in triple)
        target = tuple(sorted(image))
        values[index[target]] = -value if _parity(image) else value
    return Chirotope(chi.n, tuple(values))


def canonicalize_chirotope(
    chi: Chirotope,
    automorphisms: Sequence[Sequence[int]],
    gauge: Sequence[Triple] | None = None,
) -> Chirotope:
    """Canonicalize modulo incidence relabelling and line reorientation."""
    candidates = (
        gauge_normalize(permute_chirotope(chi, permutation), gauge)
        for permutation in automorphisms
    )
    return min(candidates, key=lambda candidate: candidate.word)


def _gp_relation_cnf(
    expressions: Sequence[tuple[int, int, int]],
) -> list[tuple[int, ...]]:
    """Encode that the nonzero GP product terms contain both signs.

    Expanding over at most six sign variables avoids thousands of one-use
    Tseitin variables in the rank-three SAT instances.
    """
    if not expressions:
        return []
    if len(expressions) == 1:
        return [tuple()]
    variables = tuple(
        sorted(
            {
                variable
                for left, right, _ in expressions
                for variable in (left, right)
            }
        )
    )
    clauses = []
    for assignment in product((0, 1), repeat=len(variables)):
        values = dict(zip(variables, assignment))
        terms = {
            values[left] ^ values[right] ^ constant
            for left, right, constant in expressions
        }
        if len(terms) > 1:
            continue
        clauses.append(
            tuple(
                -variable if bit else variable
                for variable, bit in zip(variables, assignment)
            )
        )
    return clauses


@dataclass
class ChirotopeSAT:
    """CNF encoding and symmetry data for one incidence."""

    n: int
    blocks: tuple[tuple[int, ...], ...]
    base_variables: dict[Triple, int]
    gauge: tuple[Triple, ...]
    clauses: list[tuple[int, ...]]
    nvars: int

    @classmethod
    def build(
        cls, blocks: Sequence[Sequence[int]], n: int
    ) -> "ChirotopeSAT":
        blocks = normalize_blocks(blocks)
        zeros = zero_triples(blocks, n)
        nonzero = tuple(t for t in triples(n) if t not in zeros)
        base_variables = {triple: i + 1 for i, triple in enumerate(nonzero)}
        gauge = _independent_gauge_triples(n, nonzero)
        clauses: list[tuple[int, ...]] = [
            (-base_variables[triple],) for triple in gauge
        ]
        nvars = len(base_variables)

        def expression(ordered_a: Triple, ordered_b: Triple, negate: bool):
            key_a = tuple(sorted(ordered_a))
            key_b = tuple(sorted(ordered_b))
            if key_a in zeros or key_b in zeros:
                return None
            constant = _parity(ordered_a) ^ _parity(ordered_b) ^ int(negate)
            return (base_variables[key_a], base_variables[key_b], constant)

        for five in combinations(range(n), 5):
            for s in five:
                a, b, c, d = (i for i in five if i != s)
                expressions = [
                    expression((s, a, b), (s, c, d), False),
                    expression((s, a, c), (s, b, d), True),
                    expression((s, a, d), (s, b, c), False),
                ]
                clauses.extend(
                    _gp_relation_cnf(
                        [item for item in expressions if item is not None]
                    )
                )

        return cls(n, blocks, base_variables, gauge, clauses, nvars)

    def solve(
        self,
        *,
        split: tuple[int, int] | None = None,
        max_solutions: int | None = None,
    ) -> Iterator[Chirotope]:
        """Yield labelled solutions, one per reorientation class.

        ``split=(part, bits)`` fixes the first ``bits`` non-gauge base
        variables to the bit pattern ``part``.  The ``2**bits`` parts are
        independent cluster jobs.
        """
        clauses = list(self.clauses)
        if split is not None:
            part, bits = split
            free = [
                variable
                for triple, variable in self.base_variables.items()
                if triple not in set(self.gauge)
            ]
            if bits < 0 or bits > len(free) or not 0 <= part < 1 << bits:
                raise ValueError("invalid SAT split")
            for j, variable in enumerate(free[:bits]):
                clauses.append((variable if part >> j & 1 else -variable,))

        zeros = zero_triples(self.blocks, self.n)
        count = 0
        for model in pycosat.itersolve(clauses, vars=self.nvars):
            assignment = {abs(literal): literal > 0 for literal in model}
            values = []
            for triple in triples(self.n):
                if triple in zeros:
                    values.append(0)
                else:
                    values.append(
                        -1 if assignment[self.base_variables[triple]] else 1
                    )
            chi = Chirotope(self.n, tuple(values))
            if not is_chirotope(chi):
                raise AssertionError("SAT encoding produced an invalid chirotope")
            yield chi
            count += 1
            if max_solutions is not None and count >= max_solutions:
                return


@dataclass(frozen=True)
class OMEnumerationResult:
    incidence_id: str
    labelled_reorientation_classes: int
    automorphism_count: int
    representatives: dict[str, Chirotope]
    complete: bool


def enumerate_oriented_matroids(
    incidence: IncidenceRecord,
    *,
    split: tuple[int, int] | None = None,
    max_solutions: int | None = None,
) -> OMEnumerationResult:
    """Enumerate compatible OMs modulo reorientation and incidence isomorphism."""
    encoding = ChirotopeSAT.build(incidence.blocks, incidence.n)
    automorphisms = incidence_automorphisms(incidence.blocks, incidence.n)
    representatives: dict[str, Chirotope] = {}
    labelled = 0
    for chi in encoding.solve(split=split, max_solutions=max_solutions):
        labelled += 1
        canonical = canonicalize_chirotope(
            chi, automorphisms=automorphisms, gauge=encoding.gauge
        )
        representatives.setdefault(canonical.word, canonical)
    return OMEnumerationResult(
        incidence_id=incidence.incidence_id,
        labelled_reorientation_classes=labelled,
        automorphism_count=len(automorphisms),
        representatives=representatives,
        complete=split is None and max_solutions is None,
    )


@dataclass(frozen=True)
class MutationComponent:
    component_id: int
    members: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class PassageMove:
    """Two local refinements of one certified rank-two-flat wall."""

    source: str
    target: str
    kind: str
    flat: tuple[int, ...]
    moving_element: int | None
    wall: str
    wall_support: tuple[int, ...] = ()
    support: tuple[int, ...] = ()
    target_support: tuple[int, ...] = ()
    affected: tuple[Triple, ...] = ()
    target_affected: tuple[Triple, ...] = ()


@dataclass(frozen=True)
class LocalWallRefinement:
    """One endpoint together with its contraction to a local wall."""

    endpoint: str
    wall: str
    wall_support: tuple[int, ...]
    raw_wall: str
    support: tuple[int, ...]
    affected: tuple[Triple, ...]
    kind: str
    flat: tuple[int, ...]
    moving_element: int | None


@dataclass(frozen=True)
class PassageComponent:
    """A component under ordinary and multiple-point passages."""

    component_id: int
    members: tuple[str, ...]
    edges: tuple[PassageMove, ...]


def rank_two_flats(
    blocks: Sequence[Sequence[int]], n: int
) -> tuple[tuple[int, ...], ...]:
    """Return every rank-two flat, including implicit ordinary pairs."""
    explicit = normalize_blocks(blocks)
    covered_pairs = {
        pair
        for block in explicit
        for pair in combinations(block, 2)
    }
    ordinary = [
        pair for pair in combinations(range(n), 2) if pair not in covered_pairs
    ]
    return tuple(sorted((*explicit, *ordinary), key=lambda flat: (len(flat), flat)))


def rank_two_closure(
    chi: Chirotope, left: int, right: int
) -> tuple[int, ...]:
    """Return the rank-two flat spanned by two distinct elements."""
    if left == right or not (
        0 <= left < chi.n and 0 <= right < chi.n
    ):
        raise ValueError("rank-two closure needs two distinct elements")
    return tuple(
        element
        for element in range(chi.n)
        if element in (left, right)
        or chi.value(left, right, element) == 0
    )


def verify_local_wall_refinement(
    endpoint: Chirotope,
    wall: Chirotope,
    support: Sequence[int],
    *,
    check_chirotopes: bool = True,
) -> bool:
    """Verify contraction of exactly ``support`` to one isolated flat.

    The endpoint and wall agree outside triples contained in ``support``.
    Inside the support the wall is the total rank-two specialization, and
    its maximal rank-two flat is exactly the declared support.  By the
    rank-three topological representation theorem, the endpoint is obtained
    by inserting its local sign pattern into a disk around that wall point.
    """
    support = tuple(sorted(map(int, support)))
    if (
        endpoint.n != wall.n
        or len(support) < 3
        or len(set(support)) != len(support)
        or any(element < 0 or element >= endpoint.n for element in support)
        or (
            check_chirotopes
            and (not is_chirotope(endpoint) or not is_chirotope(wall))
        )
    ):
        return False
    support_set = set(support)
    changed = set()
    for triple, endpoint_value, wall_value in zip(
        triples(endpoint.n), endpoint.values, wall.values
    ):
        if set(triple) <= support_set:
            if wall_value != 0:
                return False
            if endpoint_value != wall_value:
                changed.add(triple)
        elif endpoint_value != wall_value:
            return False
    if not changed:
        return False
    return rank_two_closure(wall, support[0], support[1]) == support


def contract_local_support(
    chi: Chirotope,
    support: Sequence[int],
) -> tuple[Chirotope, tuple[Triple, ...]] | None:
    """Contract a local set of lines to one valid isolated wall point."""
    support = tuple(sorted(map(int, support)))
    if len(support) < 3 or len(set(support)) != len(support):
        raise ValueError("local support needs at least three distinct elements")
    if any(element < 0 or element >= chi.n for element in support):
        raise ValueError("local support element is outside the ground set")
    index = _triple_index(chi.n)
    affected = tuple(
        triple
        for triple in combinations(support, 3)
        if chi.values[index[triple]] != 0
    )
    if not affected:
        return None
    wall = chi.changed({triple: 0 for triple in affected})
    if not is_chirotope(wall) or not verify_local_wall_refinement(
        chi, wall, support, check_chirotopes=False
    ):
        return None
    return wall, affected


def _local_refinement_type(
    chi: Chirotope,
    support: tuple[int, ...],
    affected: tuple[Triple, ...],
) -> tuple[str, tuple[int, ...], int | None]:
    """Recognize triangle and one-element/flat passages when possible."""
    affected_set = set(affected)
    if len(support) == 3 and len(affected) == 1:
        return "triangle", support[:2], support[2]
    index = _triple_index(chi.n)
    for moving_element in support:
        flat = tuple(
            element for element in support if element != moving_element
        )
        expected = {
            tuple(sorted((moving_element, left, right)))
            for left, right in combinations(flat, 2)
        }
        flat_is_concurrent = all(
            chi.values[index[triple]] == 0
            for triple in combinations(flat, 3)
        )
        if flat_is_concurrent and affected_set == expected:
            return "multiple_point", flat, moving_element
    return "local_refinement", (), None


def _canonicalize_marked_wall(
    wall: Chirotope,
    support: tuple[int, ...],
    automorphisms: Sequence[Sequence[int]],
) -> tuple[Chirotope, tuple[int, ...]]:
    """Canonicalize a wall together with its distinguished local flat."""
    candidates = []
    for permutation in automorphisms:
        candidate = gauge_normalize(
            permute_chirotope(wall, permutation), None
        )
        marked_support = tuple(sorted(permutation[i] for i in support))
        candidates.append((candidate.word, marked_support, candidate))
    _, marked_support, candidate = min(
        candidates, key=lambda item: (item[0], item[1])
    )
    return candidate, marked_support


def local_wall_refinements(
    chi: Chirotope,
    automorphisms: Sequence[Sequence[int]],
    *,
    max_support_size: int | None = None,
) -> tuple[LocalWallRefinement, ...]:
    """Enumerate all certified single-point contractions of one endpoint."""
    upper = chi.n - 1
    if max_support_size is not None:
        if max_support_size < 3:
            raise ValueError("max local support must be at least three")
        upper = min(upper, max_support_size)
    output = []
    seen = set()
    for size in range(3, upper + 1):
        for support in combinations(range(chi.n), size):
            result = contract_local_support(chi, support)
            if result is None:
                continue
            raw_wall, affected = result
            wall, wall_support = _canonicalize_marked_wall(
                raw_wall, support, automorphisms
            )
            kind, flat, moving_element = _local_refinement_type(
                chi, support, affected
            )
            key = (wall.word, wall_support, support, affected)
            if key in seen:
                continue
            seen.add(key)
            output.append(
                LocalWallRefinement(
                    endpoint=chi.word,
                    wall=wall.word,
                    wall_support=wall_support,
                    raw_wall=raw_wall.word,
                    support=support,
                    affected=affected,
                    kind=kind,
                    flat=flat,
                    moving_element=moving_element,
                )
            )
    return tuple(
        sorted(
            output,
            key=lambda item: (
                item.wall,
                item.wall_support,
                item.support,
                item.affected,
            ),
        )
    )


def flat_passage(
    chi: Chirotope,
    flat: Sequence[int],
    moving_element: int,
) -> tuple[Chirotope, Chirotope] | None:
    """Return ``(wall, opposite chamber)`` for one valid flat passage.

    At the wall, ``moving_element`` joins the rank-two flat.  The opposite
    chamber reverses every basis containing that element and two members of
    the flat.  Requiring both sign maps to be chirotopes is an exact
    combinatorial certificate for this controlled weak-map adjacency.
    """
    flat = tuple(sorted(map(int, flat)))
    if len(flat) < 2 or len(set(flat)) != len(flat):
        raise ValueError("a rank-two flat needs at least two distinct elements")
    if moving_element in flat or not 0 <= moving_element < chi.n:
        raise ValueError("moving element must lie outside the flat")

    support = tuple(sorted((*flat, moving_element)))
    result = contract_local_support(chi, support)
    if result is None:
        return None
    wall, contracted = result
    index = _triple_index(chi.n)
    affected = {
        tuple(sorted((moving_element, left, right)))
        for left, right in combinations(flat, 2)
    }
    if set(contracted) != affected:
        return None
    opposite = chi.changed(
        {
            triple: -chi.values[index[triple]]
            for triple in affected
        }
    )
    if not is_chirotope(opposite):
        return None
    if {
        triple
        for triple, value in zip(triples(chi.n), opposite.values)
        if value == 0
    } != {
        triple
        for triple, value in zip(triples(chi.n), chi.values)
        if value == 0
    }:
        raise AssertionError("flat passage changed the endpoint zero support")
    return wall, opposite


def passage_neighbors(
    chi: Chirotope,
    incidence: IncidenceRecord,
    automorphisms: Sequence[Sequence[int]],
    gauge: Sequence[Triple],
) -> tuple[PassageMove, ...]:
    """Canonical neighbors through certified rank-two-flat walls."""
    moves: dict[
        tuple[str, str, tuple[int, ...], int, str],
        PassageMove,
    ] = {}
    for flat in rank_two_flats(incidence.blocks, incidence.n):
        kind = "triangle" if len(flat) == 2 else "multiple_point"
        for moving_element in range(incidence.n):
            if moving_element in flat:
                continue
            result = flat_passage(chi, flat, moving_element)
            if result is None:
                continue
            wall, opposite = result
            target = canonicalize_chirotope(
                opposite, automorphisms=automorphisms, gauge=gauge
            )
            canonical_wall = canonicalize_chirotope(
                wall, automorphisms=automorphisms, gauge=None
            )
            move = PassageMove(
                source=chi.word,
                target=target.word,
                kind=kind,
                flat=flat,
                moving_element=moving_element,
                wall=canonical_wall.word,
                wall_support=tuple(sorted((*flat, moving_element))),
                support=tuple(sorted((*flat, moving_element))),
                affected=tuple(
                    sorted(
                        tuple(sorted((moving_element, left, right)))
                        for left, right in combinations(flat, 2)
                    )
                ),
            )
            key = (
                move.target,
                move.kind,
                move.flat,
                move.moving_element,
                move.wall,
            )
            moves.setdefault(key, move)
    return tuple(
        sorted(
            moves.values(),
            key=lambda move: (
                move.target,
                move.kind,
                move.flat,
                move.moving_element,
                move.wall,
            ),
        )
    )


def _undirected_components(
    adjacency: dict[str, set[str]],
) -> list[set[str]]:
    """Connected components, always seeded from the least remaining key."""
    components = []
    unseen = set(adjacency)
    while unseen:
        seed = min(unseen)
        stack = [seed]
        members: set[str] = set()
        while stack:
            current = stack.pop()
            if current in members:
                continue
            members.add(current)
            stack.extend(adjacency[current] - members)
        unseen -= members
        components.append(members)
    return components


def mutation_neighbors(
    chi: Chirotope,
    automorphisms: Sequence[Sequence[int]],
    gauge: Sequence[Triple],
) -> tuple[str, ...]:
    """Canonical neighbors obtained by one generalized mutation."""
    neighbors = set()
    for triple, value in zip(triples(chi.n), chi.values):
        if value == 0:
            continue
        candidate = chi.flipped(triple)
        if is_chirotope(candidate):
            canonical = canonicalize_chirotope(
                candidate, automorphisms=automorphisms, gauge=gauge
            )
            neighbors.add(canonical.word)
    return tuple(sorted(neighbors))


def mutation_components(
    incidence: IncidenceRecord,
    representatives: dict[str, Chirotope],
    *,
    require_complete: bool = True,
) -> tuple[MutationComponent, ...]:
    """Compute legacy fixed-incidence generalized-mutation components."""
    encoding = ChirotopeSAT.build(incidence.blocks, incidence.n)
    automorphisms = incidence_automorphisms(incidence.blocks, incidence.n)
    adjacency: dict[str, set[str]] = {key: set() for key in representatives}
    for key, chi in representatives.items():
        for neighbor in mutation_neighbors(chi, automorphisms, encoding.gauge):
            if neighbor not in representatives:
                if require_complete:
                    raise ValueError(
                        "mutation neighbor missing from an incomplete enumeration"
                    )
                continue
            if neighbor != key:
                adjacency[key].add(neighbor)
                adjacency[neighbor].add(key)

    output = []
    for members in _undirected_components(adjacency):
        edges = {
            tuple(sorted((left, right)))
            for left in members
            for right in adjacency[left]
            if right in members and left != right
        }
        output.append(
            MutationComponent(
                component_id=len(output),
                members=tuple(sorted(members)),
                edges=tuple(sorted(edges)),
            )
        )
    return tuple(output)


def passage_components(
    incidence: IncidenceRecord,
    representatives: dict[str, Chirotope],
    *,
    max_support_size: int | None = None,
) -> tuple[PassageComponent, ...]:
    """Compute components whose endpoints refine a shared valid local wall.

    Each edge contracts one isolated support to a single rank-two flat.  The
    two endpoint refinements are grouped only after their wall chirotopes are
    canonically identified modulo incidence automorphisms and reorientation.
    """
    automorphisms = incidence_automorphisms(incidence.blocks, incidence.n)
    adjacency: dict[str, set[str]] = {key: set() for key in representatives}
    edge_witnesses: dict[tuple[str, str, str], PassageMove] = {}
    walls: dict[
        tuple[str, tuple[int, ...]], dict[str, LocalWallRefinement]
    ] = {}
    if len(representatives) > 1:
        for key, chi in representatives.items():
            for refinement in local_wall_refinements(
                chi,
                automorphisms,
                max_support_size=max_support_size,
            ):
                wall_key = (refinement.wall, refinement.wall_support)
                endpoint_refinements = walls.setdefault(wall_key, {})
                old = endpoint_refinements.get(key)
                if old is None or (
                    refinement.support,
                    refinement.affected,
                    refinement.raw_wall,
                ) < (
                    old.support,
                    old.affected,
                    old.raw_wall,
                ):
                    endpoint_refinements[key] = refinement

    for (wall, wall_support), endpoint_refinements in walls.items():
        endpoint_words = sorted(endpoint_refinements)
        for source, target in combinations(endpoint_words, 2):
            source_refinement = endpoint_refinements[source]
            target_refinement = endpoint_refinements[target]
            kind = (
                source_refinement.kind
                if source_refinement.kind == target_refinement.kind
                else "local_refinement"
            )
            move = PassageMove(
                source=source,
                target=target,
                kind=kind,
                flat=(
                    source_refinement.flat
                    if kind != "local_refinement"
                    else ()
                ),
                moving_element=(
                    source_refinement.moving_element
                    if kind != "local_refinement"
                    else None
                ),
                wall=wall,
                wall_support=wall_support,
                support=source_refinement.support,
                target_support=target_refinement.support,
                affected=source_refinement.affected,
                target_affected=target_refinement.affected,
            )
            adjacency[source].add(target)
            adjacency[target].add(source)
            edge = (source, target, kind)
            old = edge_witnesses.get(edge)
            if old is None or (
                move.kind,
                move.support,
                move.target_support,
                move.affected,
                move.target_affected,
                move.wall,
            ) < (
                old.kind,
                old.support,
                old.target_support,
                old.affected,
                old.target_affected,
                old.wall,
            ):
                edge_witnesses[edge] = move

    output = []
    for members in _undirected_components(adjacency):
        edges = tuple(
            edge_witnesses[edge]
            for edge in sorted(edge_witnesses)
            if edge[0] in members and edge[1] in members
        )
        output.append(
            PassageComponent(
                component_id=len(output),
                members=tuple(sorted(members)),
                edges=edges,
            )
        )
    return tuple(output)


def find_wiring_representatives(
    incidence: IncidenceRecord,
    target_words: Iterable[str],
) -> dict[str, list[tuple[int, int]]]:
    """Find one wiring event list for each requested chirotope word."""
    from .core_wiring import chirotope_from_wiring, wiring_from_chirotope

    found: dict[str, list[tuple[int, int]]] = {}
    for word in target_words:
        chi = Chirotope.from_word(word)
        if chi.n != incidence.n:
            raise ValueError(
                f"chirotope n={chi.n} does not match incidence n={incidence.n}"
            )
        got = wiring_from_chirotope(chi)
        if got is None:
            continue
        events, phi = got
        wire_chi = chirotope_from_wiring(events, chi.n, check=False)
        wire_to_symbol = [0] * chi.n
        for symbol, wire in phi.items():
            wire_to_symbol[wire - 1] = symbol - 1
        recovered = permute_chirotope(wire_chi, wire_to_symbol)
        if gauge_normalize(recovered).word != gauge_normalize(chi).word:
            continue
        found[word] = list(events)
    return found


__all__ = [
    "Chirotope",
    "ChirotopeSAT",
    "MutationComponent",
    "OMEnumerationResult",
    "LocalWallRefinement",
    "PassageComponent",
    "PassageMove",
    "canonicalize_chirotope",
    "contract_local_support",
    "enumerate_oriented_matroids",
    "flat_passage",
    "find_wiring_representatives",
    "grassmann_pluecker_terms",
    "incidence_automorphisms",
    "is_chirotope",
    "local_wall_refinements",
    "mutation_components",
    "mutation_neighbors",
    "passage_components",
    "passage_neighbors",
    "permute_chirotope",
    "rank_two_flats",
    "rank_two_closure",
    "triples",
    "zero_triples",
    "verify_local_wall_refinement",
]
