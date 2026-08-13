from dataclasses import replace
from itertools import combinations

from sage.all import AA, PolynomialRing, QQ

from symplines.core_wiring import check_wiring
from symplines.incidence_enum import (
    IncidenceRecord,
    generate_incidence_cores,
    make_incidence_record,
)
from symplines.invariants import (
    alexander_polynomial_from_invariants,
    lcs_quotients,
)
from symplines.oriented_matroids import (
    contract_local_support,
    enumerate_oriented_matroids,
    flat_passage,
    find_wiring_representatives,
    is_chirotope,
    mutation_components,
    passage_components,
    verify_local_wall_refinement,
)
from symplines.pipeline_io import census_record
from symplines.realizability import (
    algebraic_certificate_from_exact_vectors,
    chirotope_from_vectors,
    classify_realizability,
    find_bfp_absence_certificate,
    reconstruct_algebraic_realization,
    search_fmm_rational_realization,
    search_groebner_realization,
    verify_algebraic_realization_certificate,
    verify_bfp_absence_certificate,
    verify_realization,
)
PAPPUS_BLOCKS = [
    (3, 6, 7),
    (0, 2, 5),
    (0, 4, 7),
    (2, 4, 6),
    (1, 5, 7),
    (0, 3, 8),
    (1, 4, 8),
    (5, 6, 8),
    (1, 2, 3),
]

def test_core_counts_and_pappus_enumeration():
    assert len(list(generate_incidence_cores(9, require_melchior=False))) == 10
    assert len(list(generate_incidence_cores(9))) == 8

    incidence = make_incidence_record(PAPPUS_BLOCKS, 9)
    result = enumerate_oriented_matroids(incidence)
    assert result.labelled_reorientation_classes == 18
    assert len(result.representatives) == 1
    components = mutation_components(incidence, result.representatives)
    assert len(components) == 1
    assert len(components[0].members) == 1
    wirings = find_wiring_representatives(incidence, result.representatives)
    assert set(wirings) == set(result.representatives)
    for events in wirings.values():
        check_wiring(events, 9)


def test_exact_realization_and_no_bfp_separator():
    # A small rational configuration is enough to exercise both exact
    # determinant verification and the no-BFP separator machinery.
    vectors = [
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 1),
        (1, 2, 4),
        (2, 3, 7),
    ]
    chi = chirotope_from_vectors(vectors)
    assert verify_realization(chi, vectors)
    certificate = find_bfp_absence_certificate(chi)
    assert certificate is not None
    assert verify_bfp_absence_certificate(chi, certificate)


def test_exact_quadratic_coordinate_certificate():
    alpha = (AA(5).sqrt() + 1) / 2
    vectors = [
        (AA(1), 0, 0),
        (0, AA(1), 0),
        (0, 0, AA(1)),
        (1, alpha, 1),
        (alpha, 1, 2),
        (1, 2, alpha),
    ]
    chi = chirotope_from_vectors(vectors)
    certificate = reconstruct_algebraic_realization(
        chi,
        [[float(value) for value in row] for row in vectors],
        max_degree=4,
    )
    assert certificate is not None
    assert certificate.minimal_polynomial == (-1, -1, 1)
    assert verify_algebraic_realization_certificate(chi, certificate)


def test_portable_certified_passage_components():
    incidence = IncidenceRecord(
        n=7,
        blocks=((1, 4, 5), (3, 5, 6)),
        canonical_code="test",
        incidence_id="test",
        statistics={},
    )
    enumeration = enumerate_oriented_matroids(incidence)
    components = passage_components(incidence, enumeration.representatives)
    moves = [
        edge
        for component in components
        for edge in component.edges
        if edge.kind == "multiple_point"
    ]
    assert moves
    chi_type = type(next(iter(enumeration.representatives.values())))
    assert is_chirotope(chi_type.from_word(moves[0].wall))

    source = next(iter(enumeration.representatives.values()))
    pair, moving, result = next(
        (
            pair,
            moving,
            result,
        )
        for pair in combinations(range(source.n), 2)
        if not any(set(pair) <= set(block) for block in incidence.blocks)
        for moving in range(source.n)
        if moving not in pair
        for result in [flat_passage(source, pair, moving)]
        if result is not None
    )
    assert result[1] == source.flipped((*pair, moving))


def test_portable_exact_local_wall_contraction():
    vectors = [
        (0, 0, 1),
        (1, 0, 1),
        (2, 0, 1),
        (1, 1, 1),
        (3, 2, 1),
    ]
    chi = chirotope_from_vectors(vectors)
    result = contract_local_support(chi, (0, 1, 2, 3))
    assert result is not None
    wall, affected = result
    assert affected == ((0, 1, 3), (0, 2, 3), (1, 2, 3))
    assert verify_local_wall_refinement(chi, wall, (0, 1, 2, 3))
    assert [
        triple
        for triple in combinations(range(chi.n), 3)
        if chi.value(*triple) != wall.value(*triple)
    ] == list(affected)
    bad_chi = chirotope_from_vectors(
        [
            (0, 0, 1),
            (1, 0, 1),
            (2, 0, 1),
            (1, 1, 1),
            (0, 1, 0),
        ]
    )
    false_wall = bad_chi.changed(
        {(0, 1, 3): 0, (0, 2, 3): 0, (1, 2, 3): 0}
    )
    assert not is_chirotope(false_wall)
    assert contract_local_support(bad_chi, (0, 1, 2, 3)) is None


def test_portable_fmm_and_perles_groebner_certificates():
    pappus_vectors = [
        (0, 1, 0),
        (0, 1, -1),
        (-1, QQ(3) / 2, 0),
        (-1, 5, 0),
        (1, 1, -1),
        (-1, 4, 1),
        (-1, -3, 3),
        (-1, QQ(-3) / 2, 3),
        (QQ(1) / 40, QQ(51) / 40, QQ(-21) / 40),
    ]
    pappus_chi = chirotope_from_vectors(pappus_vectors)
    rational, diagnostics = search_fmm_rational_realization(
        pappus_chi, max_branch_cost=4, random_samples=100, seed=0
    )
    assert rational is not None
    assert diagnostics["equality_eliminations"] > 0
    assert verify_realization(pappus_chi, rational)

    perles = make_incidence_record(
        [
            (0, 1, 2, 3),
            (0, 4, 8),
            (0, 6, 7),
            (1, 4, 5),
            (1, 7, 8),
            (2, 4, 6),
            (2, 5, 8),
            (3, 5, 7),
            (3, 6, 8),
        ],
        9,
    )
    perles_chi = next(
        iter(enumerate_oriented_matroids(perles).representatives.values())
    )
    exact, diagnostics = search_groebner_realization(perles_chi)
    assert exact is not None
    assert diagnostics["dimension"] == 0
    certificate = algebraic_certificate_from_exact_vectors(
        perles_chi, exact, max_degree=4
    )
    assert certificate is not None
    assert verify_algebraic_realization_certificate(perles_chi, certificate)

    rows = [list(row) for row in certificate.vectors]
    rows[2][1] = ((0, 1),)
    tampered = replace(
        certificate, vectors=tuple(tuple(row) for row in rows)
    )
    assert not verify_algebraic_realization_certificate(
        perles_chi, tampered
    )


def test_portable_alexander_structural_zero_normalization():
    ring = PolynomialRing(QQ, "t")
    t = ring.gen()
    assert alexander_polynomial_from_invariants([t - 1, ring.zero()]) == t - 1


def test_lcs_quotients_free_abelian():
    """GAP NQ LCS of Z^2: free rank 2 in degree 1, trivial thereafter."""
    from sage.all import FreeGroup

    F = FreeGroup(2)
    G = F.quotient([F([1, 2, -1, -2])])  # [a,b]=1 => Z^2
    data = lcs_quotients(G, nilpotency_class=3)
    assert data["free_ranks"][0] == 2
    assert data["has_torsion"] is False


def test_census_record_is_thin():
    incidence = make_incidence_record(PAPPUS_BLOCKS, 9)
    result = enumerate_oriented_matroids(incidence)
    components = passage_components(incidence, result.representatives)
    rec = census_record(
        n=9,
        incidence_id=incidence.incidence_id,
        blocks=incidence.blocks,
        oriented_matroids=result.representatives,
        passage_components=components,
        labelled_reorientation_classes=result.labelled_reorientation_classes,
        complete=True,
    )
    assert "schema" not in rec
    assert "edges" not in rec["passage_components"][0]
    assert "realizability" not in rec
    assert "wiring_representatives" not in rec


def test_exact_classify_never_fp_realizable():
    incidence = make_incidence_record(PAPPUS_BLOCKS, 9)
    result = enumerate_oriented_matroids(incidence)
    word = next(iter(result.representatives))
    classified = classify_realizability(
        result.representatives[word],
        attempts=20,
        seed=0,
        max_fmm_branch_cost=2,
        fmm_random_specializations=50,
    )
    assert classified.status in {"realizable", "nonrealizable", "unknown"}
    assert classified.status != "fp_realizable"
