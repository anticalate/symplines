"""Certified, tri-state realizability tests for rank-three chirotopes.

Positive answers are accepted only after exact determinant verification.
Numerical optimization is therefore a search heuristic for rational
coordinates, not a certificate by itself.  Negative answers use an exact
biquadratic-final-polynomial (BFP) certificate: logarithms of the strict
Grassmann--Pluecker inequalities yield a positive linear dependence modulo
the equality relations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from itertools import combinations
import math
import random
from typing import Iterable, Sequence

import numpy as np
import pycosat
from scipy.optimize import least_squares, linprog

from sage.all import (
    AA,
    Polyhedron,
    PolynomialRing,
    QQ,
    QQbar,
    RealField,
    matrix,
    pari,
    vector,
)

from .oriented_matroids import (
    Chirotope,
    ChirotopeSAT,
    grassmann_pluecker_terms,
    rank_two_closure,
    triples,
)


def _sign(value) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def chirotope_from_vectors(vectors: Sequence[Sequence]) -> Chirotope:
    """Compute the chirotope of homogeneous line/point vectors."""
    n = len(vectors)
    values = []
    for triple in triples(n):
        determinant = matrix([vectors[i] for i in triple]).det()
        values.append(_sign(determinant))
    return Chirotope(n, tuple(values))


def verify_realization(
    chi: Chirotope, vectors: Sequence[Sequence], *, allow_global_sign: bool = True
) -> bool:
    """Verify a coordinate realization using exact ordered arithmetic."""
    if len(vectors) != chi.n or any(len(vector) != 3 for vector in vectors):
        return False
    actual = chirotope_from_vectors(vectors)
    if actual.values == chi.values:
        return True
    return allow_global_sign and actual.values == tuple(-v for v in chi.values)


def _monomial_vector(
    left: tuple[int, int, int],
    right: tuple[int, int, int],
    bracket_index: dict[tuple[int, int, int], int],
) -> tuple[int, ...]:
    vector = [0] * len(bracket_index)
    vector[bracket_index[tuple(sorted(left))]] += 1
    vector[bracket_index[tuple(sorted(right))]] += 1
    return tuple(vector)


def _subtract(left: Sequence[int], right: Sequence[int]) -> tuple[int, ...]:
    return tuple(a - b for a, b in zip(left, right))


@dataclass(frozen=True)
class BFPRelation:
    """One logarithmic equality or strict inequality of bracket monomials."""

    kind: str
    vector: tuple[int, ...]
    source: tuple[int, int, int, int, int]
    distinguished: int
    term_pair: tuple[int, int]


@dataclass(frozen=True)
class BFPCertificate:
    inequalities: tuple[tuple[int, tuple[int, int]], ...]
    equalities: tuple[tuple[int, tuple[int, int]], ...]

    def to_jsonable(self) -> dict[str, object]:
        return {
            "inequalities": [
                {"index": index, "weight": list(weight)}
                for index, weight in self.inequalities
            ],
            "equalities": [
                {"index": index, "weight": list(weight)}
                for index, weight in self.equalities
            ],
        }


@dataclass(frozen=True)
class BFPAbsenceCertificate:
    """A strict rational separator proving that no BFP dependence exists."""

    separator: tuple[tuple[int, int], ...]

    def to_jsonable(self) -> dict[str, object]:
        return {"separator": [list(entry) for entry in self.separator]}


def bfp_relations(
    chi: Chirotope,
) -> tuple[tuple[BFPRelation, ...], tuple[BFPRelation, ...]]:
    """Return strict GP inequalities and GP monomial equalities."""
    nonzero = [triple for triple, value in zip(triples(chi.n), chi.values) if value]
    bracket_index = {triple: i for i, triple in enumerate(nonzero)}
    inequalities: list[BFPRelation] = []
    equalities: list[BFPRelation] = []
    seen_inequalities: set[tuple[int, ...]] = set()
    seen_equalities: set[tuple[int, ...]] = set()

    for five in combinations(range(chi.n), 5):
        for s in five:
            a, b, c, d = tuple(i for i in five if i != s)
            factors = (
                ((s, a, b), (s, c, d)),
                ((s, a, c), (s, b, d)),
                ((s, a, d), (s, b, c)),
            )
            signs = grassmann_pluecker_terms(chi, s, (a, b, c, d))
            active = [i for i, sign in enumerate(signs) if sign]
            monomials = {
                i: _monomial_vector(*factors[i], bracket_index) for i in active
            }
            if len(active) == 2:
                vector = _subtract(monomials[active[0]], monomials[active[1]])
                # Equality orientation is irrelevant; normalize its first
                # nonzero coefficient to be positive for deduplication.
                first = next((x for x in vector if x), 0)
                if first < 0:
                    vector = tuple(-x for x in vector)
                if vector not in seen_equalities:
                    seen_equalities.add(vector)
                    equalities.append(
                        BFPRelation(
                            "equality", vector, five, s, tuple(active)
                        )
                    )
            elif len(active) == 3:
                positive = [i for i in active if signs[i] > 0]
                negative = [i for i in active if signs[i] < 0]
                unique = positive[0] if len(positive) == 1 else negative[0]
                for other in active:
                    if other == unique:
                        continue
                    vector = _subtract(monomials[unique], monomials[other])
                    if vector not in seen_inequalities:
                        seen_inequalities.add(vector)
                        inequalities.append(
                            BFPRelation(
                                "inequality",
                                vector,
                                five,
                                s,
                                (unique, other),
                            )
                        )
    return tuple(inequalities), tuple(equalities)


def find_bfp_certificate(chi: Chirotope) -> BFPCertificate | None:
    """Find an exact positive GP dependence, if one exists."""
    inequalities, equalities = bfp_relations(chi)
    if not inequalities:
        return None
    k, ell = len(inequalities), len(equalities)
    bracket_dimension = len(inequalities[0].vector)
    q_matrix = matrix(QQ, [relation.vector for relation in inequalities])
    if ell:
        equality_matrix = matrix(QQ, [relation.vector for relation in equalities])
        quotient_kernel = equality_matrix.right_kernel_matrix()
    else:
        equality_matrix = matrix(QQ, 0, bracket_dimension)
        quotient_kernel = matrix.identity(QQ, bracket_dimension)
    projected = q_matrix * quotient_kernel.transpose()

    # HiGHS quickly locates a sparse support.  The support is then solved
    # again over QQ, so floating-point output is never itself a certificate.
    a_eq = np.asarray(
        [[float(value) for value in row] for row in projected.transpose().rows()]
    )
    a_eq = np.vstack([a_eq, np.ones((1, k))])
    b_eq = np.zeros(a_eq.shape[0])
    b_eq[-1] = 1.0
    numerical = linprog(
        np.zeros(k),
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=[(0, None)] * k,
        method="highs",
    )
    if not numerical.success:
        return None

    def polyhedron_for(threshold):
        active = [
            i for i, weight in enumerate(numerical.x) if weight > threshold
        ]
        if not active:
            return None, active
        exact_eqns = [
            [0] + [projected[index, coordinate] for index in active]
            for coordinate in range(projected.ncols())
        ]
        exact_eqns.append([-1] + [1] * len(active))
        exact_ieqs = []
        for variable_index in range(len(active)):
            row = [0] * (len(active) + 1)
            row[variable_index + 1] = 1
            exact_ieqs.append(row)
        polyhedron = Polyhedron(
            eqns=exact_eqns, ieqs=exact_ieqs, base_ring=QQ
        )
        if polyhedron.is_empty():
            return None, active
        return polyhedron, active

    exact_polyhedron, active = polyhedron_for(1e-9)
    if exact_polyhedron is None:
        if not active:
            return None
        # Numerical tolerances occasionally omit a tiny basic variable.
        exact_polyhedron, active = polyhedron_for(1e-12)
        if exact_polyhedron is None:
            return None
    active_weights = tuple(QQ(x) for x in exact_polyhedron.an_element())
    lambdas = [QQ(0)] * k
    for index, weight in zip(active, active_weights):
        lambdas[index] = weight

    total = [QQ(0)] * bracket_dimension
    for weight, relation in zip(lambdas, inequalities):
        for i, coefficient in enumerate(relation.vector):
            total[i] += weight * coefficient
    strict_total = vector(QQ, total)
    if ell:
        try:
            mus = tuple(
                equality_matrix.transpose().solve_right(-strict_total)
            )
        except ValueError:
            return None
    else:
        mus = tuple()
    for weight, relation in zip(mus, equalities):
        for i, coefficient in enumerate(relation.vector):
            total[i] += weight * coefficient
    if any(total) or sum(lambdas) != 1 or any(weight < 0 for weight in lambdas):
        raise AssertionError("invalid exact BFP dependence")

    def pair(value) -> tuple[int, int]:
        return int(value.numerator()), int(value.denominator())

    return BFPCertificate(
        inequalities=tuple(
            (i, pair(weight))
            for i, weight in enumerate(lambdas)
            if weight
        ),
        equalities=tuple(
            (i, pair(weight))
            for i, weight in enumerate(mus)
            if weight
        ),
    )


def verify_bfp_certificate(chi: Chirotope, certificate: BFPCertificate) -> bool:
    """Verify a BFP certificate without running an LP solver."""
    inequalities, equalities = bfp_relations(chi)
    if not inequalities:
        return False
    dimension = len(inequalities[0].vector)
    total = [Fraction(0)] * dimension
    strict_weight = Fraction(0)
    try:
        for index, pair in certificate.inequalities:
            weight = Fraction(*pair)
            if weight < 0:
                return False
            strict_weight += weight
            for i, coefficient in enumerate(inequalities[index].vector):
                total[i] += weight * coefficient
        for index, pair in certificate.equalities:
            weight = Fraction(*pair)
            for i, coefficient in enumerate(equalities[index].vector):
                total[i] += weight * coefficient
    except (IndexError, ZeroDivisionError):
        return False
    return strict_weight > 0 and not any(total)


def _bfp_projected_matrix(chi: Chirotope):
    inequalities, equalities = bfp_relations(chi)
    if not inequalities:
        return inequalities, equalities, matrix(QQ, 0, 0)
    bracket_dimension = len(inequalities[0].vector)
    q_matrix = matrix(QQ, [relation.vector for relation in inequalities])
    if equalities:
        equality_matrix = matrix(QQ, [relation.vector for relation in equalities])
        quotient_kernel = equality_matrix.right_kernel_matrix()
    else:
        quotient_kernel = matrix.identity(QQ, bracket_dimension)
    return inequalities, equalities, q_matrix * quotient_kernel.transpose()


def find_bfp_absence_certificate(
    chi: Chirotope,
) -> BFPAbsenceCertificate | None:
    """Find an exact strict separator proving no BFP can exist."""
    inequalities, _, projected = _bfp_projected_matrix(chi)
    if not inequalities:
        return BFPAbsenceCertificate(tuple())
    numeric_matrix = np.asarray(
        [[float(value) for value in row] for row in projected.rows()]
    )
    result = linprog(
        np.zeros(projected.ncols()),
        A_ub=-numeric_matrix,
        b_ub=-np.ones(projected.nrows()),
        bounds=[(None, None)] * projected.ncols(),
        method="highs",
    )
    if not result.success:
        return None
    for denominator in (1000, 100000, 10000000, 1000000000):
        candidate = tuple(
            Fraction(float(value)).limit_denominator(denominator)
            for value in result.x
        )
        sage_vector = vector(
            QQ, [QQ(value.numerator) / value.denominator for value in candidate]
        )
        products = projected * sage_vector
        if all(value > 0 for value in products):
            return BFPAbsenceCertificate(
                tuple((value.numerator, value.denominator) for value in candidate)
            )
    return None


def verify_bfp_absence_certificate(
    chi: Chirotope, certificate: BFPAbsenceCertificate
) -> bool:
    """Verify a strict BFP-separation certificate exactly."""
    inequalities, _, projected = _bfp_projected_matrix(chi)
    if not inequalities:
        return not certificate.separator
    if len(certificate.separator) != projected.ncols():
        return False
    try:
        separator = vector(
            QQ,
            [
                QQ(numerator) / denominator
                for numerator, denominator in certificate.separator
            ],
        )
    except (TypeError, ZeroDivisionError):
        return False
    return all(value > 0 for value in projected * separator)


def _coordinate_model_for_basis(
    chi: Chirotope,
    basis: tuple[int, int, int],
    anchor: int | None,
):
    a, b, c = basis
    rows: list[list[tuple[str, float | int]]] = [
        [("const", 0), ("const", 0), ("const", 0)] for _ in range(chi.n)
    ]
    rows[a] = [("const", 1), ("const", 0), ("const", 0)]
    rows[b] = [("const", 0), ("const", 1), ("const", 0)]
    rows[c] = [("const", 0), ("const", 0), ("const", 1)]
    coordinate_signs_by_element = {
        i: [
            chi.value(i, b, c),
            chi.value(a, i, c),
            chi.value(a, b, i),
        ]
        for i in range(chi.n)
        if i not in basis
    }
    variable = 0
    for i in range(chi.n):
        if i in basis:
            continue
        coordinate_signs = coordinate_signs_by_element[i]
        fixed = next(j for j, sign in enumerate(coordinate_signs) if sign)
        for j, sign in enumerate(coordinate_signs):
            if sign == 0:
                rows[i][j] = ("const", 0)
            elif j == fixed or i == anchor:
                rows[i][j] = ("const", sign)
            else:
                rows[i][j] = ("variable", sign * (variable + 1))
                variable += 1
    return basis, rows, variable


def _symbolic_rows(model, ring):
    """Interpret a coordinate model over ``ring``."""
    generators = ring.gens()
    rows = []
    for row in model:
        symbolic_row = []
        for kind, payload in row:
            if kind == "const":
                symbolic_row.append(ring(payload))
            else:
                encoded = int(payload)
                sign = 1 if encoded > 0 else -1
                symbolic_row.append(sign * generators[abs(encoded) - 1])
        rows.append(symbolic_row)
    return rows


def _model_score(chi: Chirotope, model_data) -> tuple[int, int, int]:
    _, model, variable_count = model_data
    if variable_count == 0:
        return 0, 0, 0
    ring = PolynomialRing(
        QQ, tuple(f"x{i}" for i in range(variable_count))
    )
    symbolic_rows = _symbolic_rows(model, ring)
    equality_degrees = []
    for triple, target in zip(triples(chi.n), chi.values):
        if target:
            continue
        determinant = matrix([symbolic_rows[i] for i in triple]).det()
        if determinant:
            equality_degrees.append(determinant.total_degree())
    return (
        variable_count,
        len(equality_degrees),
        sum(equality_degrees),
    )


def _normalized_coordinate_model(chi: Chirotope):
    candidates = []
    for basis, value in zip(triples(chi.n), chi.values):
        if value <= 0:
            continue
        a, b, c = basis
        full_support = [
            i
            for i in range(chi.n)
            if i not in basis
            and chi.value(i, b, c)
            and chi.value(a, i, c)
            and chi.value(a, b, i)
        ]
        anchors = full_support or [None]
        for anchor in anchors:
            candidate = _coordinate_model_for_basis(chi, basis, anchor)
            candidates.append((_model_score(chi, candidate), candidate))
    if not candidates:
        raise ValueError("chirotope has no positively oriented basis")
    return min(candidates, key=lambda item: item[0])[1]


def _incidence_blocks_from_chirotope(
    chi: Chirotope,
) -> tuple[tuple[int, ...], ...]:
    blocks = {
        rank_two_closure(chi, left, right)
        for left, right in combinations(range(chi.n), 2)
    }
    return tuple(sorted(block for block in blocks if len(block) >= 3))


def reduced_sign_triples(chi: Chirotope) -> tuple[tuple[int, int, int], ...]:
    """Greedily retain signs that force ``chi`` on its fixed zero support."""
    encoding = ChirotopeSAT.build(
        _incidence_blocks_from_chirotope(chi), chi.n
    )
    clauses = list(encoding.clauses[len(encoding.gauge) :])
    required = [
        triple
        for triple, value in zip(triples(chi.n), chi.values)
        if value
    ]

    def literal(triple):
        variable = encoding.base_variables[triple]
        return variable if chi.value(*triple) < 0 else -variable

    for triple in reversed(required.copy()):
        trial = [item for item in required if item != triple]
        opposite = -literal(triple)
        model = pycosat.solve(
            clauses
            + [(literal(item),) for item in trial]
            + [(opposite,)],
            vars=encoding.nvars,
        )
        if model == "UNSAT":
            required.remove(triple)
    return tuple(required)


@dataclass(frozen=True)
class FMMPolynomialSystem:
    """A normalized exact determinant system over ``QQ``."""

    basis: tuple[int, int, int]
    model: tuple[tuple[tuple[str, int], ...], ...]
    ring: object
    rows: tuple[tuple[object, object, object], ...]
    equalities: tuple[object, ...]
    inequalities: tuple[object, ...]
    reduced_triples: tuple[tuple[int, int, int], ...]


def build_fmm_polynomial_system(chi: Chirotope) -> FMMPolynomialSystem:
    """Build the normalized FMM system with support-fixed sign reduction."""
    basis, model, variable_count = _normalized_coordinate_model(chi)
    ring = PolynomialRing(
        QQ, tuple(f"x{i}" for i in range(variable_count))
    )
    rows = [tuple(row) for row in _symbolic_rows(model, ring)]

    determinant_by_triple = {
        triple: matrix([rows[i] for i in triple]).det()
        for triple in triples(chi.n)
    }
    equalities = tuple(
        determinant_by_triple[triple]
        for triple, target in zip(triples(chi.n), chi.values)
        if target == 0 and determinant_by_triple[triple]
    )
    reduced = reduced_sign_triples(chi)
    inequalities = [generator for generator in ring.gens()]
    inequalities.extend(
        chi.value(*triple) * determinant_by_triple[triple]
        for triple in reduced
    )
    return FMMPolynomialSystem(
        basis=basis,
        model=tuple(tuple(item for item in row) for row in model),
        ring=ring,
        rows=tuple(rows),
        equalities=tuple(equalities),
        inequalities=tuple(inequalities),
        reduced_triples=reduced,
    )


def _known_polynomial_sign(polynomial) -> int | None:
    if polynomial == 0:
        return 0
    coefficients = tuple(polynomial.dict().values())
    if all(coefficient >= 0 for coefficient in coefficients):
        return 1
    if all(coefficient <= 0 for coefficient in coefficients):
        return -1
    return None


def _substitute_constraint(polynomial, variable, expression, *, equality):
    ring = polynomial.parent()
    field = ring.fraction_field()
    substituted = field(polynomial).subs({variable: field(expression)})
    numerator = ring(substituted.numerator())
    denominator = ring(substituted.denominator())
    if equality:
        return numerator
    # num / den > 0 iff num * den > 0 when den is nonzero.
    return numerator * denominator


def _clean_fmm_constraints(equalities, inequalities, ring):
    clean_equalities = []
    clean_inequalities = []
    for polynomial in map(ring, equalities):
        if polynomial == 0:
            continue
        if polynomial.is_constant():
            return None
        clean_equalities.append(polynomial)
    for polynomial in map(ring, inequalities):
        if polynomial.is_constant():
            if polynomial <= 0:
                return None
            continue
        clean_inequalities.append(polynomial)
    return tuple(clean_equalities), tuple(clean_inequalities)


def _evaluate_fraction(expression, assignment):
    value = expression.subs(assignment)
    return QQ(value)


def _fmm_random_leaf(
    variables,
    equalities,
    inequalities,
    *,
    samples: int,
    rng: random.Random,
):
    if equalities:
        return None
    if variables and samples <= 0:
        return None
    choices = [
        QQ(1) / 10,
        QQ(1) / 4,
        QQ(1) / 2,
        QQ(1),
        QQ(2),
        QQ(4),
        QQ(10),
    ]
    for _ in range(max(1, samples)):
        assignment = {
            variable: rng.choice(choices) for variable in variables
        }
        if all(polynomial.subs(assignment) > 0 for polynomial in inequalities):
            return assignment
    return None


def _fmm_solve_recursive(
    variables,
    equalities,
    inequalities,
    *,
    ring,
    cost: int,
    cost_limit: int,
    random_samples: int,
    rng: random.Random,
    diagnostics: dict[str, int],
    depth: int = 0,
):
    if depth > 4 * (len(variables) + len(equalities) + 1):
        return None
    cleaned = _clean_fmm_constraints(equalities, inequalities, ring)
    if cleaned is None:
        return None
    equalities, inequalities = cleaned
    active = tuple(
        variable
        for variable in variables
        if any(
            polynomial.degree(variable) > 0
            for polynomial in (*equalities, *inequalities)
        )
    )
    inactive = tuple(variable for variable in variables if variable not in active)
    if not active:
        if equalities:
            return None
        if all(polynomial > 0 for polynomial in inequalities):
            return {variable: QQ(1) for variable in inactive}
        return None

    equality_choice = next(
        (
            (index, variable, polynomial)
            for index, polynomial in enumerate(equalities)
            for variable in active
            if polynomial.degree(variable) == 1
        ),
        None,
    )
    if equality_choice is not None:
        index, variable, polynomial = equality_choice
        coefficient = polynomial.derivative(variable)
        constant = polynomial.subs({variable: 0})
        expression = -constant / coefficient
        remaining_equalities = (
            equalities[:index] + equalities[index + 1 :]
        )
        transformed_equalities = tuple(
            _substitute_constraint(
                item, variable, expression, equality=True
            )
            for item in remaining_equalities
        )
        transformed_inequalities = tuple(
            _substitute_constraint(
                item, variable, expression, equality=False
            )
            for item in inequalities
        )
        branch_signs = (
            (_known_polynomial_sign(coefficient),)
            if _known_polynomial_sign(coefficient) in (-1, 1)
            else (1, -1)
        )
        branch_cost = cost if len(branch_signs) == 1 else cost + 1
        if branch_cost <= cost_limit:
            for sign in branch_signs:
                diagnostics["branches"] += 1
                branch_inequalities = transformed_inequalities + (
                    sign * coefficient,
                )
                result = _fmm_solve_recursive(
                    tuple(item for item in variables if item != variable),
                    transformed_equalities,
                    branch_inequalities,
                    ring=ring,
                    cost=branch_cost,
                    cost_limit=cost_limit,
                    random_samples=random_samples,
                    rng=rng,
                    diagnostics=diagnostics,
                    depth=depth + 1,
                )
                if result is None:
                    continue
                denominator = coefficient.subs(result)
                if denominator == 0:
                    continue
                result[variable] = QQ((-constant).subs(result)) / QQ(
                    denominator
                )
                diagnostics["equality_eliminations"] += 1
                for item in inactive:
                    result.setdefault(item, QQ(1))
                return result

        # The coefficient-zero branch is retained conservatively.  It does
        # not eliminate the variable, but may expose new linear equations.
        if cost + 2 <= cost_limit:
            zero_equalities = remaining_equalities + (
                coefficient,
                constant,
            )
            result = _fmm_solve_recursive(
                variables,
                zero_equalities,
                inequalities,
                ring=ring,
                cost=cost + 2,
                cost_limit=cost_limit,
                random_samples=random_samples,
                rng=rng,
                diagnostics=diagnostics,
                depth=depth + 1,
            )
            if result is not None:
                return result
        return None

    if equalities and cost < cost_limit and random_samples > 0:
        variable = min(
            active,
            key=lambda item: (
                sum(
                    polynomial.degree(item)
                    for polynomial in equalities
                ),
                str(item),
            ),
        )
        choices = [
            QQ(1) / 10,
            QQ(1) / 4,
            QQ(1) / 2,
            QQ(1),
            QQ(2),
            QQ(4),
            QQ(10),
        ]
        for _ in range(min(random_samples, 16)):
            value = rng.choice(choices)
            diagnostics["random_specializations"] += 1
            result = _fmm_solve_recursive(
                tuple(item for item in variables if item != variable),
                tuple(
                    polynomial.subs({variable: value})
                    for polynomial in equalities
                ),
                tuple(
                    polynomial.subs({variable: value})
                    for polynomial in inequalities
                ),
                ring=ring,
                cost=cost + 1,
                cost_limit=cost_limit,
                random_samples=random_samples,
                rng=rng,
                diagnostics=diagnostics,
                depth=depth + 1,
            )
            if result is not None:
                result[variable] = value
                return result

    # Fourier--Motzkin-style elimination when every occurrence of a
    # variable is affine-linear with a coefficient of known sign.
    for variable in active:
        if any(polynomial.degree(variable) > 1 for polynomial in inequalities):
            continue
        lowers = []
        uppers = []
        independent = []
        possible = True
        for polynomial in inequalities:
            coefficient = polynomial.derivative(variable)
            constant = polynomial.subs({variable: 0})
            sign = _known_polynomial_sign(coefficient)
            if sign == 0:
                independent.append(constant)
            elif sign == 1:
                lowers.append(-constant / coefficient)
            elif sign == -1:
                uppers.append(constant / (-coefficient))
            else:
                possible = False
                break
        if not possible:
            continue
        new_inequalities = list(independent)
        for lower in lowers:
            for upper in uppers:
                difference = upper - lower
                new_inequalities.append(
                    difference.numerator() * difference.denominator()
                )
        result = _fmm_solve_recursive(
            tuple(item for item in variables if item != variable),
            equalities,
            tuple(new_inequalities),
            ring=ring,
            cost=cost,
            cost_limit=cost_limit,
            random_samples=random_samples,
            rng=rng,
            diagnostics=diagnostics,
            depth=depth + 1,
        )
        if result is None:
            continue
        lower_values = [_evaluate_fraction(bound, result) for bound in lowers]
        upper_values = [_evaluate_fraction(bound, result) for bound in uppers]
        lower_value = max(lower_values, default=QQ(0))
        if upper_values:
            upper_value = min(upper_values)
            if not lower_value < upper_value:
                continue
            value = (lower_value + upper_value) / 2
        else:
            value = lower_value + 1
        result[variable] = value
        diagnostics["bound_eliminations"] += 1
        for item in inactive:
            result.setdefault(item, QQ(1))
        return result

    result = _fmm_random_leaf(
        active,
        equalities,
        inequalities,
        samples=random_samples,
        rng=rng,
    )
    if result is not None:
        for item in inactive:
            result.setdefault(item, QQ(1))
    return result


def search_fmm_rational_realization(
    chi: Chirotope,
    *,
    max_branch_cost: int = 4,
    random_samples: int = 1000,
    seed: int = 0,
):
    """Apply FMM square-free elimination and return an exact rational witness."""
    system = build_fmm_polynomial_system(chi)
    diagnostics = {
        "branches": 0,
        "equality_eliminations": 0,
        "bound_eliminations": 0,
        "random_specializations": 0,
        "variables": len(system.ring.gens()),
        "equalities": len(system.equalities),
        "inequalities": len(system.inequalities),
        "reduced_signs": len(system.reduced_triples),
    }
    rng = random.Random(seed)
    assignment = None
    for cost_limit in range(max(0, max_branch_cost) + 1):
        assignment = _fmm_solve_recursive(
            system.ring.gens(),
            system.equalities,
            system.inequalities,
            ring=system.ring,
            cost=0,
            cost_limit=cost_limit,
            random_samples=random_samples,
            rng=rng,
            diagnostics=diagnostics,
        )
        if assignment is not None:
            diagnostics["branch_cost"] = cost_limit
            break
    if assignment is None:
        return None, diagnostics
    vectors = tuple(
        tuple(QQ(value.subs(assignment)) for value in row)
        for row in system.rows
    )
    if not verify_realization(chi, vectors):
        return None, diagnostics
    return vectors, diagnostics


def _triangular_real_solutions(
    polynomials,
    variables,
    *,
    max_solutions: int,
):
    univariate_ring = PolynomialRing(AA, "t")
    solutions = []

    def visit(assignment):
        if len(solutions) >= max_solutions:
            return
        remaining = []
        for polynomial in polynomials:
            specialized = {}
            for exponents, coefficient in polynomial.dict().items():
                value = AA(coefficient)
                remaining_exponents = list(exponents)
                for index, variable in enumerate(variables):
                    if variable in assignment:
                        value *= assignment[variable] ** exponents[index]
                        remaining_exponents[index] = 0
                key = tuple(remaining_exponents)
                specialized[key] = specialized.get(key, AA(0)) + value
            specialized = {
                exponents: coefficient
                for exponents, coefficient in specialized.items()
                if coefficient
            }
            involved = [
                variable
                for index, variable in enumerate(variables)
                if variable not in assignment
                and any(
                    exponents[index] > 0 for exponents in specialized
                )
            ]
            if not involved:
                if specialized:
                    return
                continue
            remaining.append((specialized, involved))
        if len(assignment) == len(variables):
            solutions.append(dict(assignment))
            return
        choice = next(
            (
                (specialized, involved[0])
                for specialized, involved in remaining
                if len(involved) == 1
            ),
            None,
        )
        if choice is None:
            return
        specialized, variable = choice
        variable_index = variables.index(variable)
        degree = max(
            exponents[variable_index] for exponents in specialized
        )
        coefficients = [AA(0)] * (degree + 1)
        for exponents, coefficient in specialized.items():
            coefficients[exponents[variable_index]] += coefficient
        univariate = univariate_ring(coefficients)
        for root in univariate.roots(AA, multiplicities=False):
            assignment[variable] = root
            visit(assignment)
            del assignment[variable]

    visit({})
    return solutions


def search_groebner_realization(
    chi: Chirotope,
    *,
    max_solutions: int = 64,
):
    """Solve a zero-dimensional normalized equality ideal over the reals."""
    system = build_fmm_polynomial_system(chi)
    diagnostics = {
        "variables": len(system.ring.gens()),
        "equalities": len(system.equalities),
        "dimension": None,
        "groebner_polynomials": 0,
        "real_solutions_checked": 0,
    }
    if not system.equalities:
        return None, diagnostics
    ideal = system.ring.ideal(system.equalities)
    dimension = int(ideal.dimension())
    diagnostics["dimension"] = dimension
    if dimension != 0:
        return None, diagnostics

    names = tuple(str(variable) for variable in system.ring.gens())
    lex_ring = PolynomialRing(QQ, names, order="lex")
    change_ring = system.ring.hom(lex_ring.gens(), lex_ring)
    lex_ideal = lex_ring.ideal(
        tuple(change_ring(polynomial) for polynomial in system.equalities)
    )
    basis = tuple(
        lex_ideal.groebner_basis(algorithm="libsingular:groebner")
    )
    diagnostics["groebner_polynomials"] = len(basis)
    solutions = _triangular_real_solutions(
        basis, lex_ring.gens(), max_solutions=max_solutions
    )
    for solution in solutions:
        diagnostics["real_solutions_checked"] += 1
        if not all(
            polynomial.subs(solution) > 0
            for polynomial in (
                change_ring(item) for item in system.inequalities
            )
        ):
            continue
        original_assignment = {
            original: solution[lexical]
            for original, lexical in zip(
                system.ring.gens(), lex_ring.gens()
            )
        }
        vectors = tuple(
            tuple(AA(value.subs(original_assignment)) for value in row)
            for row in system.rows
        )
        if verify_realization(chi, vectors):
            return vectors, diagnostics
    return None, diagnostics


def _evaluate_rows(model, parameters: Sequence[float]) -> list[list[float]]:
    output = []
    for row in model:
        values = []
        for kind, payload in row:
            if kind == "const":
                values.append(float(payload))
            else:
                encoded = int(payload)
                sign = 1 if encoded > 0 else -1
                exponent = max(
                    -50.0,
                    min(50.0, float(parameters[abs(encoded) - 1])),
                )
                values.append(sign * math.exp(exponent))
        output.append(values)
    return output


def _det3(rows: Sequence[Sequence[float]], triple: tuple[int, int, int]) -> float:
    i, j, k = triple
    return float(np.linalg.det(np.asarray([rows[i], rows[j], rows[k]])))


def _numerical_realization_candidates(
    chi: Chirotope,
    *,
    attempts: int,
    seed: int,
    tolerance: float,
):
    """Yield floating candidates satisfying all signs and near-zero equations."""
    _, model, variable_count = _normalized_coordinate_model(chi)
    rng = random.Random(seed)
    ts = triples(chi.n)

    def residual(parameters):
        rows = _evaluate_rows(model, parameters)
        values = []
        for triple, target in zip(ts, chi.values):
            determinant = _det3(rows, triple)
            if target == 0:
                values.append(10.0 * determinant)
            else:
                values.append(max(0.0, 0.02 - target * determinant))
        return np.asarray(values)

    for attempt in range(max(0, attempts)):
        start = np.asarray(
            [rng.uniform(-1.5, 1.5) for _ in range(variable_count)]
        )
        result = least_squares(
            residual,
            start,
            max_nfev=5000,
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
        )
        rows = _evaluate_rows(model, result.x)
        determinants = [_det3(rows, triple) for triple in ts]
        if any(
            abs(value) > tolerance
            for value, target in zip(determinants, chi.values)
            if target == 0
        ):
            continue
        if any(
            target * value <= tolerance
            for value, target in zip(determinants, chi.values)
            if target
        ):
            continue
        yield rows


def _rationalize_rows(
    chi: Chirotope,
    rows: Sequence[Sequence[float]],
    max_denominator: int,
) -> tuple[tuple[Fraction, Fraction, Fraction], ...] | None:
    for denominator in (100, 1000, 10000, max_denominator):
        rational = tuple(
            tuple(Fraction(value).limit_denominator(denominator) for value in row)
            for row in rows
        )
        if verify_realization(chi, rational):
            return rational
    return None


def search_rational_realization(
    chi: Chirotope,
    *,
    attempts: int = 80,
    seed: int = 0,
    max_denominator: int = 100000,
    tolerance: float = 1e-8,
) -> tuple[tuple[Fraction, Fraction, Fraction], ...] | None:
    """Search numerically, accepting only an exactly verified rational lift."""
    for rows in _numerical_realization_candidates(
        chi, attempts=attempts, seed=seed, tolerance=tolerance
    ):
        rational = _rationalize_rows(chi, rows, max_denominator)
        if rational is not None:
            return rational
    return None


@dataclass(frozen=True)
class AlgebraicRealizationCertificate:
    """Coordinates in ``QQ(alpha)`` with a specified real root ``alpha``."""

    minimal_polynomial: tuple[int, ...]
    real_root_index: int
    vectors: tuple[
        tuple[tuple[tuple[int, int], ...], ...],
        ...,
    ]

    def to_jsonable(self) -> dict[str, object]:
        return {
            "minimal_polynomial": list(self.minimal_polynomial),
            "real_root_index": self.real_root_index,
            "vectors": [
                [
                    [list(coefficient) for coefficient in coordinate]
                    for coordinate in row
                ]
                for row in self.vectors
            ],
        }


def _algebraic_vectors_from_certificate(
    certificate: AlgebraicRealizationCertificate,
):
    ring = PolynomialRing(QQ, "x")
    polynomial = ring(certificate.minimal_polynomial)
    roots = sorted(
        (root for root, multiplicity in polynomial.roots(AA)),
        key=lambda root: root,
    )
    if not 0 <= certificate.real_root_index < len(roots):
        raise ValueError("real root index outside the minimal polynomial roots")
    alpha = roots[certificate.real_root_index]
    vectors = []
    for row in certificate.vectors:
        output_row = []
        for coordinate in row:
            value = AA(0)
            for power, (numerator, denominator) in enumerate(coordinate):
                if denominator == 0:
                    raise ValueError("zero coefficient denominator")
                value += (QQ(numerator) / denominator) * alpha**power
            output_row.append(value)
        vectors.append(tuple(output_row))
    return tuple(vectors)


def verify_algebraic_realization_certificate(
    chi: Chirotope,
    certificate: AlgebraicRealizationCertificate,
) -> bool:
    """Reconstruct an algebraic field embedding and verify every determinant."""
    try:
        vectors = _algebraic_vectors_from_certificate(certificate)
    except (ArithmeticError, TypeError, ValueError):
        return False
    return verify_realization(chi, vectors)


def _recognize_coordinate_in_power_basis(
    value: float,
    alpha_approx,
    alpha_exact,
    degree: int,
    *,
    relation_digits: int,
    max_coefficient: int,
):
    rational = Fraction(value).limit_denominator(10000)
    if abs(float(rational) - value) < 1e-12:
        coefficients = (rational,)
        return coefficients, AA(QQ(rational.numerator) / rational.denominator)

    numerical_value = alpha_approx.parent()(value)
    relation_input = [alpha_approx**power for power in range(degree)]
    relation_input.append(numerical_value)
    relation = tuple(
        int(entry) for entry in pari(relation_input).lindep(relation_digits)
    )
    if (
        len(relation) != degree + 1
        or relation[-1] == 0
        or max(map(abs, relation), default=0) > max_coefficient
    ):
        return None
    coefficients = tuple(
        Fraction(-relation[power], relation[-1]) for power in range(degree)
    )
    exact = AA(0)
    for power, coefficient in enumerate(coefficients):
        exact += (
            AA(QQ(coefficient.numerator) / coefficient.denominator)
            * alpha_exact**power
        )
    if abs(float(exact) - value) > 1e-7:
        return None
    return coefficients, exact


def _primitive_integer_polynomial(polynomial, max_coefficient: int):
    """Return primitive Z-coefficients with positive leading term, or None."""
    common_denominator = math.lcm(
        *(int(coefficient.denominator()) for coefficient in polynomial)
    )
    coefficients = [
        int(coefficient * common_denominator) for coefficient in polynomial
    ]
    common_divisor = math.gcd(*map(abs, coefficients)) or 1
    coefficients = [c // common_divisor for c in coefficients]
    if coefficients[-1] < 0:
        coefficients = [-c for c in coefficients]
    if max(map(abs, coefficients)) > max_coefficient:
        return None
    return tuple(coefficients)


def _sorted_real_roots(polynomial):
    return sorted(
        (root for root, _ in polynomial.roots(AA)),
        key=lambda root: root,
    )


def reconstruct_algebraic_realization(
    chi: Chirotope,
    rows: Sequence[Sequence[float]],
    *,
    max_degree: int = 6,
    precision: int = 128,
    relation_digits: int = 12,
    max_coefficient: int = 1000000,
) -> AlgebraicRealizationCertificate | None:
    """Recognize one common real number field and verify coordinates exactly.

    ``algdep`` and ``lindep`` only propose a field and power-basis
    expressions.  A result is returned solely after exact verification in
    Sage's real algebraic field.
    """
    real_field = RealField(precision)
    candidates = [
        float(value)
        for row in rows
        for value in row
        if abs(value) > 1e-12
        and abs(float(Fraction(value).limit_denominator(10000)) - value)
        >= 1e-12
    ]
    primitive_candidates = list(candidates)
    for left_index, left in enumerate(candidates[:12]):
        for right in candidates[left_index + 1 : 12]:
            for coefficient in (-2, -1, 1, 2):
                primitive_candidates.append(left + coefficient * right)
    candidates = list(dict.fromkeys(primitive_candidates))
    polynomial_ring = PolynomialRing(QQ, "x")
    for generator_value in candidates:
        approximation = real_field(generator_value)
        for degree_bound in range(2, max_degree + 1):
            polynomial = polynomial_ring(
                approximation.algebraic_dependency(degree_bound)
            )
            for factor, _ in polynomial.factor():
                if factor.degree() < 2:
                    continue
                integer_coefficients = _primitive_integer_polynomial(
                    factor, max_coefficient
                )
                if integer_coefficients is None:
                    continue
                factor = polynomial_ring(integer_coefficients)
                real_roots = _sorted_real_roots(factor)
                if not real_roots:
                    continue
                root_index = min(
                    range(len(real_roots)),
                    key=lambda index: abs(
                        float(real_roots[index]) - generator_value
                    ),
                )
                alpha = real_roots[root_index]
                if abs(float(alpha) - generator_value) > 1e-7:
                    continue
                alpha_approx = real_field(alpha)
                coefficient_rows = []
                exact_rows = []
                failed = False
                for row in rows:
                    coefficient_row = []
                    exact_row = []
                    for value in row:
                        recognized = _recognize_coordinate_in_power_basis(
                            float(value),
                            alpha_approx,
                            alpha,
                            factor.degree(),
                            relation_digits=relation_digits,
                            max_coefficient=max_coefficient,
                        )
                        if recognized is None:
                            failed = True
                            break
                        coefficients, exact = recognized
                        coefficient_row.append(
                            tuple(
                                (entry.numerator, entry.denominator)
                                for entry in coefficients
                            )
                        )
                        exact_row.append(exact)
                    if failed:
                        break
                    coefficient_rows.append(tuple(coefficient_row))
                    exact_rows.append(tuple(exact_row))
                if failed or not verify_realization(chi, exact_rows):
                    continue
                certificate = AlgebraicRealizationCertificate(
                    minimal_polynomial=tuple(integer_coefficients),
                    real_root_index=root_index,
                    vectors=tuple(coefficient_rows),
                )
                if verify_algebraic_realization_certificate(chi, certificate):
                    return certificate
    return None


def algebraic_certificate_from_exact_vectors(
    chi: Chirotope,
    rows: Sequence[Sequence],
    *,
    max_degree: int = 12,
    precision: int = 192,
    relation_digits: int = 18,
    max_coefficient: int = 10000000,
) -> AlgebraicRealizationCertificate | None:
    """Encode exact ``AA`` coordinates in one verified primitive field."""
    exact_rows = tuple(
        tuple(AA(value) for value in row) for row in rows
    )
    nonrational = []
    for row in exact_rows:
        for value in row:
            try:
                QQ(value)
            except (TypeError, ValueError):
                nonrational.append(value)
    if not nonrational:
        return None

    candidates = list(nonrational)
    for left_index, left in enumerate(nonrational[:12]):
        for right in nonrational[left_index + 1 : 12]:
            for coefficient in (-2, -1, 1, 2):
                candidates.append(left + coefficient * right)

    polynomial_ring = PolynomialRing(QQ, "x")
    real_field = RealField(precision)
    seen = set()
    for alpha in candidates:
        polynomial = polynomial_ring(alpha.minpoly())
        if polynomial.degree() < 2 or polynomial.degree() > max_degree:
            continue
        coefficients = _primitive_integer_polynomial(
            polynomial, max_coefficient
        )
        if coefficients is None:
            continue
        key = coefficients
        if key in seen:
            continue
        seen.add(key)
        polynomial = polynomial_ring(coefficients)
        real_roots = _sorted_real_roots(polynomial)
        root_index = next(
            (
                index
                for index, root in enumerate(real_roots)
                if root == alpha
            ),
            None,
        )
        if root_index is None:
            continue
        alpha_approx = real_field(alpha)
        coefficient_rows = []
        failed = False
        for row in exact_rows:
            coefficient_row = []
            for value in row:
                recognized = _recognize_coordinate_in_power_basis(
                    float(value),
                    alpha_approx,
                    alpha,
                    polynomial.degree(),
                    relation_digits=relation_digits,
                    max_coefficient=max_coefficient,
                )
                if recognized is None or recognized[1] != value:
                    failed = True
                    break
                entries, _ = recognized
                coefficient_row.append(
                    tuple(
                        (entry.numerator, entry.denominator)
                        for entry in entries
                    )
                )
            if failed:
                break
            coefficient_rows.append(tuple(coefficient_row))
        if failed:
            continue
        certificate = AlgebraicRealizationCertificate(
            minimal_polynomial=tuple(coefficients),
            real_root_index=root_index,
            vectors=tuple(coefficient_rows),
        )
        if verify_algebraic_realization_certificate(chi, certificate):
            return certificate
    return None


def search_numerical_lift(
    chi: Chirotope,
    *,
    attempts: int = 80,
    seed: int = 0,
    max_denominator: int = 100000,
    max_algebraic_degree: int = 6,
    tolerance: float = 1e-8,
):
    """Use each numerical candidate once for rational and algebraic lifting."""
    for rows in _numerical_realization_candidates(
        chi, attempts=attempts, seed=seed, tolerance=tolerance
    ):
        rational = _rationalize_rows(chi, rows, max_denominator)
        if rational is not None:
            return "rational", rational
        algebraic = reconstruct_algebraic_realization(
            chi, rows, max_degree=max_algebraic_degree
        )
        if algebraic is not None:
            return "algebraic", algebraic
    return None


def search_algebraic_realization(
    chi: Chirotope,
    *,
    attempts: int = 80,
    seed: int = 0,
    max_degree: int = 6,
    tolerance: float = 1e-8,
) -> AlgebraicRealizationCertificate | None:
    """Search for and exactly certify a possibly irrational realization."""
    for rows in _numerical_realization_candidates(
        chi, attempts=attempts, seed=seed, tolerance=tolerance
    ):
        certificate = reconstruct_algebraic_realization(
            chi, rows, max_degree=max_degree
        )
        if certificate is not None:
            return certificate
    return None


@dataclass(frozen=True)
class RealizabilityResult:
    status: str
    method: str
    certificate: dict[str, object] | None = None

    def to_jsonable(self) -> dict[str, object]:
        return asdict(self)


def _rational_vectors_json(vectors) -> list[list[list[int]]]:
    return [
        [
            [int(QQ(entry).numerator()), int(QQ(entry).denominator())]
            for entry in row
        ]
        for row in vectors
    ]


def classify_realizability(
    chi: Chirotope,
    *,
    attempts: int = 80,
    seed: int = 0,
    max_algebraic_degree: int = 6,
    max_fmm_branch_cost: int = 4,
    fmm_random_specializations: int = 1000,
    use_groebner: bool = True,
    groebner_max_solutions: int = 64,
) -> RealizabilityResult:
    """Return a certified ``realizable``, ``nonrealizable``, or ``unknown``."""
    bfp = find_bfp_certificate(chi)
    if bfp is not None:
        if not verify_bfp_certificate(chi, bfp):
            raise AssertionError("internally generated BFP certificate failed")
        return RealizabilityResult(
            "nonrealizable",
            "biquadratic_final_polynomial",
            bfp.to_jsonable(),
        )
    coordinates, fmm_diagnostics = search_fmm_rational_realization(
        chi,
        max_branch_cost=max_fmm_branch_cost,
        random_samples=fmm_random_specializations,
        seed=seed,
    )
    if coordinates is not None:
        return RealizabilityResult(
            "realizable",
            "fmm_exact_rational_coordinates",
            {
                "vectors": _rational_vectors_json(coordinates),
                "reduction": fmm_diagnostics,
            },
        )
    groebner_diagnostics = None
    if use_groebner:
        exact_vectors, groebner_diagnostics = search_groebner_realization(
            chi, max_solutions=groebner_max_solutions
        )
        if exact_vectors is not None:
            try:
                rational_vectors = tuple(
                    tuple(QQ(entry) for entry in row)
                    for row in exact_vectors
                )
            except (ArithmeticError, TypeError, ValueError):
                rational_vectors = None
            if rational_vectors is not None:
                return RealizabilityResult(
                    "realizable",
                    "groebner_exact_rational_coordinates",
                    {
                        "vectors": _rational_vectors_json(rational_vectors),
                        "reduction": groebner_diagnostics,
                    },
                )
            algebraic = algebraic_certificate_from_exact_vectors(
                chi,
                exact_vectors,
                max_degree=max_algebraic_degree,
            )
            if algebraic is not None:
                certificate = algebraic.to_jsonable()
                certificate["reduction"] = groebner_diagnostics
                return RealizabilityResult(
                    "realizable",
                    "groebner_exact_real_algebraic_coordinates",
                    certificate,
                )

    lifted = search_numerical_lift(
        chi,
        attempts=attempts,
        seed=seed,
        max_algebraic_degree=max_algebraic_degree,
    )
    if lifted is not None:
        kind, certificate = lifted
        if kind == "rational":
            return RealizabilityResult(
                "realizable",
                "exact_rational_coordinates",
                {"vectors": _rational_vectors_json(certificate)},
            )
        if not verify_algebraic_realization_certificate(chi, certificate):
            raise AssertionError(
                "internally generated algebraic certificate failed"
            )
        return RealizabilityResult(
            "realizable",
            "exact_real_algebraic_coordinates",
            certificate.to_jsonable(),
        )
    if chi.n <= 8:
        return RealizabilityResult(
            "realizable",
            "goodman_pollack_rank3_upto_8",
            {"reference": "Goodman--Pollack (1980)"},
        )
    if chi.n == 9:
        absence = find_bfp_absence_certificate(chi)
        if absence is not None and verify_bfp_absence_certificate(chi, absence):
            return RealizabilityResult(
                "realizable",
                "complete_OM_3_9_classification",
                {
                    "reference": (
                        "Fukuda--Miyata--Moriyama, Discrete Comput. Geom. "
                        "49 (2013), 359--381"
                    ),
                    "reason": (
                        "all 274 nonrealizable OM(3,9) classes admit a BFP; "
                        "the attached exact separator proves none exists"
                    ),
                    "no_bfp": absence.to_jsonable(),
                },
            )
    return RealizabilityResult(
        "unknown",
        "no_certificate_found",
        {
            "fmm_reduction": fmm_diagnostics,
            "groebner": groebner_diagnostics,
        },
    )


__all__ = [
    "AlgebraicRealizationCertificate",
    "BFPCertificate",
    "BFPAbsenceCertificate",
    "FMMPolynomialSystem",
    "RealizabilityResult",
    "algebraic_certificate_from_exact_vectors",
    "bfp_relations",
    "build_fmm_polynomial_system",
    "chirotope_from_vectors",
    "classify_realizability",
    "find_bfp_certificate",
    "find_bfp_absence_certificate",
    "reconstruct_algebraic_realization",
    "reduced_sign_triples",
    "search_algebraic_realization",
    "search_fmm_rational_realization",
    "search_groebner_realization",
    "search_numerical_lift",
    "search_rational_realization",
    "verify_bfp_certificate",
    "verify_bfp_absence_certificate",
    "verify_algebraic_realization_certificate",
    "verify_realization",
]
