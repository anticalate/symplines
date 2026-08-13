r"""
Group-theoretic invariants for fundamental groups of curve complements.

Main tools:

* ``nonabelian_quotients(G, ...)`` -- certificates of non-abelianness via
  epimorphisms onto small non-abelian groups (GAP GQuotients).  For groups
  with torsion-free abelianization this is decisive when it succeeds: an
  abelian group has no non-abelian quotient.

* ``lcs_quotients(G, ...)`` -- abelian invariants of lower-central-series
  sections ``gamma_k/gamma_{k+1}`` via GAP NQ (free ranks and torsion).

* ``fingerprint(G)`` -- a cheap isomorphism-invariant summary used to compare
  two finitely presented groups (abelian invariants + finite quotient counts).

* ``alexander_polynomial(G, ...)`` -- the one-variable (Libgober) Alexander
  polynomial obtained by composing the abelianization with the total map
  Z^r -> Z (all meridians -> t), i.e. gcd of the (n-1)-minors of the Alexander
  matrix evaluated at t_i = t.

* ``braid_monodromy_images(events, d)`` -- image of the braid-monodromy
  subgroup under the Artin map ``B_d -> S_d`` (and optional small finite
  quotients).
"""

from sage.all import libgap, LaurentPolynomialRing, PolynomialRing, QQ, ZZ, gcd, prod


SMALL_NONABELIAN = [
    ("S3", lambda: libgap.SymmetricGroup(3)),
    ("D4", lambda: libgap.DihedralGroup(8)),
    ("Q8", lambda: libgap.QuaternionGroup(8)),
    ("D5", lambda: libgap.DihedralGroup(10)),
    ("A4", lambda: libgap.AlternatingGroup(4)),
    ("D6", lambda: libgap.DihedralGroup(12)),
    ("D7", lambda: libgap.DihedralGroup(14)),
    ("Heis3", lambda: libgap.ExtraspecialGroup(27, 3)),
    ("S4", lambda: libgap.SymmetricGroup(4)),
    ("A5", lambda: libgap.AlternatingGroup(5)),
]


def nonabelian_quotients(G, names=("S3", "D4", "Q8", "A4"), counts=False):
    """Search for epimorphisms of G onto small non-abelian groups.

    Returns dict name -> number of epimorphisms (up to Aut) if counts else
    bool.  Any positive count certifies that G is non-abelian.
    """
    gG = G.gap()
    table = dict(SMALL_NONABELIAN)
    out = {}
    for name in names:
        Q = table[name]()
        qs = libgap.GQuotients(gG, Q)
        n = len(qs)
        out[name] = n if counts else (n > 0)
    return out


def is_provably_nonabelian(G, names=("S3", "D4", "Q8", "A4")):
    return any(nonabelian_quotients(G, names).values())


def fingerprint(G, quotient_names=("S3", "D4", "Q8", "A4", "S4"),
                low_index=0):
    """Cheap isomorphism-invariant summary of a finitely presented group."""
    fp = {}
    fp["abelian_invariants"] = tuple(sorted(G.abelian_invariants()))
    fp["quotients"] = tuple(sorted(
        nonabelian_quotients(G, quotient_names, counts=True).items()))
    if low_index:
        gG = G.gap()
        subs = libgap.LowIndexSubgroupsFpGroup(gG, low_index)
        idx = sorted(int(libgap.Index(gG, H)) for H in subs)
        fp[f"subgroups_leq_{low_index}"] = tuple(idx)
    return fp


def _normalized_alexander_factors(A):
    """Invariant factors of a Fox Jacobian over ``Q[t, 1/t]``.

    Clears ``t``-power units row by row, then returns nontrivial monic
    elementary divisors over ``Q[t]``.
    """
    from sage.all import matrix

    t = A.base_ring().gen()
    P = PolynomialRing(QQ, "t")
    tp = P.gen()
    rows = []
    for i in range(A.nrows()):
        row = list(A.row(i))
        mins = [min(e.exponents()) for e in row if e != 0]
        shift = -min(mins) if mins else 0
        rows.append([P(e * t ** shift) for e in row])
    divisors = matrix(P, rows).elementary_divisors()
    out = []
    for divisor in divisors:
        if divisor == 0:
            out.append(P.zero())
            continue
        while divisor != 0 and divisor % tp == 0:
            divisor = divisor // tp
        divisor = divisor / divisor.leading_coefficient()
        if divisor != 1:
            out.append(divisor)
    return out


def alexander_invariants_meridian(G, normalize=True):
    """Invariant factors of the (total, one-variable) Alexander module of a
    group presented with MERIDIAN generators (every generator maps to t under
    the total linking homomorphism G -> Z).

    Use with an *unsimplified* ZVK presentation of the affine complement,
    where all generators are meridians of the curve.

    Returns the list of nontrivial invariant factors d_1 | d_2 | ... of the
    Fox Jacobian module over Q[t, 1/t] (normalized monic, t-power units
    removed).  The classical Alexander polynomial of the curve is the product
    of those (up to the standard (t-1)-normalization discussions).
    """
    del normalize
    n = G.ngens()
    R = LaurentPolynomialRing(QQ, "t")
    return _normalized_alexander_factors(G.alexander_matrix(im_gens=[R.gen()] * n))


def alexander_invariants_direction(G, v, meridian_map=None):
    """Invariant factors of the Alexander module of G along the direction
    v: the homomorphism G -> Z sending generator j to v[line(j)] (line(j)
    given by meridian_map as in resonance.py; default identity).

    By Budur-Wang, if G is the fundamental group of (the complement of) any
    smooth quasi-projective variety -- e.g. any plane curve complement --
    then all roots of these invariant factors are ROOTS OF UNITY (V_1 is a
    finite union of torsion-translated subtori, whose intersection with the
    1-parameter subgroup t = s^v consists of torsion points or is the whole
    line).  A non-cyclotomic irreducible factor (other than t) is therefore
    an obstruction to G being ANY plane curve complement group.

    Returns list of nontrivial invariant factors over QQ[t] (monic, t-power
    units stripped).
    """
    n = G.ngens()
    if meridian_map is None:
        w = list(v)
        assert len(w) == n
    else:
        w = [sum(int(mi) * int(vi) for mi, vi in zip(m, v))
             for m in meridian_map]
    R = LaurentPolynomialRing(QQ, "t")
    t = R.gen()
    return _normalized_alexander_factors(
        G.alexander_matrix(im_gens=[t ** int(wj) for wj in w])
    )


def noncyclotomic_factors(polys):
    """Irreducible factors (over QQ) of the given polynomials that are not
    cyclotomic and not t (units/trivial part t-1 IS cyclotomic: excluded
    too, i.e. only genuinely non-root-of-unity factors are returned)."""
    from sage.all import PolynomialRing
    out = []
    for f in polys:
        if f == 0:
            continue
        for g, m in f.factor():
            if g.degree() == 0 or g == g.parent().gen():
                continue
            if not g.is_cyclotomic():
                out.append((g, m))
    return out


def cyclotomic_test_directions(G, d, meridian_map=None, directions=None,
                               verbose=True):
    """Run the Budur-Wang cyclotomicity test along several directions.
    Returns list of (v, invariant_factors, noncyclotomic).  Any nonempty
    noncyclotomic entry obstructs G from being an algebraic curve
    complement group."""
    import random
    rng = random.Random(0)
    if directions is None:
        directions = [[1] * d]
        for k in range(1, 4):
            directions.append([1 + (i % (k + 1)) for i in range(d)])
        for _ in range(4):
            directions.append([rng.randint(1, 3) for _ in range(d)])
    results = []
    for v in directions:
        inv = alexander_invariants_direction(G, v, meridian_map=meridian_map)
        bad = noncyclotomic_factors(inv)
        results.append((v, inv, bad))
        if verbose:
            nz = [f for f in inv if f != 0]
            print(f"  v={v}: inv={nz}"
                  + (f"  *** NON-CYCLOTOMIC {bad} ***" if bad else ""))
    return results


def alexander_polynomial(G, normalize=True):
    """Classical total-linking Alexander polynomial.

    The Fox matrix always has one structural zero invariant factor from the
    diagonal ``G -> Z`` specialization.  The gcd of its ``(n-1)``-minors is
    therefore the product after discarding exactly that one zero.  Any
    additional zero factor correctly makes the Alexander polynomial zero.
    """
    inv = alexander_invariants_meridian(G, normalize=normalize)
    return alexander_polynomial_from_invariants(inv)


def alexander_polynomial_from_invariants(invariants):
    """Form the classical polynomial without recomputing the Fox matrix."""
    P = PolynomialRing(QQ, 't')
    factors = list(invariants)
    for index in range(len(factors) - 1, -1, -1):
        if factors[index] == 0:
            del factors[index]
            break
    return prod(factors, P.one())


def abelianized_alexander_data(G):
    """Multivariable Alexander matrix over the group ring of H_1 (torsion-free
    part), via Sage's abelian_alexander_matrix. Returns (matrix, units)."""
    A, ideal = G.abelian_alexander_matrix(simplified=True)
    return A, ideal


def lcs_quotients(G, nilpotency_class=4):
    """Abelian invariants of the lower-central-series factors of G.

    Uses GAP's NQ package to compute a polycyclic presentation of the
    nilpotent quotient ``G / gamma_{c+1}(G)`` and then returns the abelian
    invariants of each section ``gamma_k / gamma_{k+1}`` for ``k = 1..c``.
    Entries ``0`` are free ``Z`` summands; positive entries are torsion
    orders.  Rational LCS ranks alone discard this torsion, which is often
    the part that distinguishes Zariski pairs.

    Requires the GAP package ``nq`` (``LoadPackage("nq")``).
    """
    loaded = libgap.LoadPackage("nq")
    if loaded is False or str(loaded) == "fail":
        raise RuntimeError(
            "GAP package 'nq' is required for lcs_quotients; "
            "install it into a GAP pkg directory"
        )
    nq = libgap.NilpotentQuotient(G.gap(), int(nilpotency_class))
    series = libgap.LowerCentralSeriesOfGroup(nq)
    factors = []
    for index in range(len(series) - 1):
        section = series[index] / series[index + 1]
        invariants = tuple(
            sorted(int(x) for x in libgap.AbelianInvariants(section))
        )
        factors.append(invariants)
    torsion = [
        tuple(x for x in invariants if x)
        for invariants in factors
    ]
    free_ranks = [
        sum(1 for x in invariants if x == 0) for invariants in factors
    ]
    return {
        "nilpotency_class": int(nilpotency_class),
        "factors": factors,
        "free_ranks": free_ranks,
        "torsion": torsion,
        "has_torsion": any(bool(t) for t in torsion[1:]),
    }


def summarize_group(G, name="G", quotient_names=("S3", "D4", "Q8", "A4"),
                    verbose=True):
    """Print and return a summary dict."""
    info = {}
    Gs = G.simplified()
    info["ngens"] = Gs.ngens()
    info["nrels"] = len(Gs.relations())
    info["abelian_invariants"] = Gs.abelian_invariants()
    quo = nonabelian_quotients(Gs, quotient_names, counts=True)
    info["quotients"] = quo
    info["nonabelian"] = any(v > 0 for v in quo.values())
    if verbose:
        print(f"--- {name} ---")
        print(f"  simplified: {info['ngens']} generators, "
              f"{info['nrels']} relators")
        print(f"  H_1 = {info['abelian_invariants']}")
        print(f"  epis onto small nonabelian groups: {quo}")
        if info["nonabelian"]:
            print("  => NON-ABELIAN (certified by finite quotient)")
    return info


def _gap_group_summary(group) -> dict:
    """Compact GAP summary: order, IdGroup when available, structure string."""
    order = int(libgap.Order(group))
    summary = {"order": order}
    try:
        if order <= 2000:
            gap_id = libgap.IdGroup(group)
            summary["id_group"] = [int(gap_id[1]), int(gap_id[2])]
    except Exception:
        pass
    try:
        summary["structure"] = str(libgap.StructureDescription(group))
    except Exception:
        summary["structure"] = None
    return summary


def _burau_matrix_mod(braid, field, t_value, *, reduced=False):
    """Specialize the Burau matrix of ``braid`` at ``t_value`` in ``field``."""
    from sage.all import matrix

    M = braid.burau_matrix(reduced=reduced)
    entries = []
    for i in range(M.nrows()):
        row = []
        for j in range(M.ncols()):
            entry = M[i, j]
            value = field(0)
            for exp, coeff in entry.dict().items():
                value += field(int(coeff)) * (t_value ** int(exp))
            row.append(value)
        entries.append(row)
    return matrix(field, entries)


def _matrix_key(mat) -> tuple:
    return tuple(tuple(mat[i, j] for j in range(mat.ncols())) for i in range(mat.nrows()))


def _vector_key(vec) -> tuple:
    return tuple(vec)


def _bounded_matrix_group_profile(generators, limit: int) -> dict:
    """BFS closure under multiplication, truncated at ``limit``.

    Returns order / truncation together with cheap conjugacy-invariant
    fingerprints of the elements encountered (trace histogram, element-order
    histogram).  Generator order is fixed by the caller, so the truncated
    ball is deterministic for a given generating tuple.
    """
    from collections import Counter

    identity = generators[0].parent().one()
    seen = {_matrix_key(identity): identity}
    frontier = [identity]
    truncated = False
    while frontier:
        current = frontier.pop()
        for gen in generators:
            for candidate in (current * gen, current * (~gen)):
                key = _matrix_key(candidate)
                if key in seen:
                    continue
                if len(seen) >= limit:
                    truncated = True
                    frontier = []
                    break
                seen[key] = candidate
                frontier.append(candidate)
            if truncated:
                break

    traces = Counter(int(mat.trace()) for mat in seen.values())
    # multiplicative_order is cheap on the matrices already in hand, but can
    # stall for unlucky elements; skip orders when truncated and large.
    element_orders = None
    if not truncated or len(seen) <= 512:
        element_orders = Counter(
            int(mat.multiplicative_order()) for mat in seen.values()
        )
    return {
        "order": len(seen),
        "truncated": bool(truncated),
        "trace_histogram": dict(sorted((int(k), int(v)) for k, v in traces.items())),
        "element_order_histogram": (
            None
            if element_orders is None
            else dict(sorted((int(k), int(v)) for k, v in element_orders.items()))
        ),
    }


def _bounded_matrix_group_size(generators, limit: int) -> tuple[int, bool]:
    """BFS closure size under multiplication, truncated at ``limit``.

    Returns ``(size, truncated)``.
    """
    profile = _bounded_matrix_group_profile(generators, limit)
    return profile["order"], profile["truncated"]


def _matrix_algebra_dim(generators, limit: int = 200) -> tuple[int, bool]:
    """Dimension of the associative algebra generated by ``generators``.

    Flattens matrices to vectors and closes the F-span under left-multiplication
    by the generators (and the identity).  Truncates if the spanning set would
    exceed ``limit`` (``n^2 + 1`` decides fullness).
    """
    from sage.all import matrix, vector

    sample = generators[0]
    n = sample.nrows()
    field = sample.base_ring()
    flat_dim = n * n

    def flatten(mat):
        return vector(field, [mat[i, j] for i in range(n) for j in range(n)])

    def unflatten(vec):
        return matrix(field, n, n, list(vec))

    identity = sample.parent().one()
    # Row-echelon basis of the span, stored as flattened vectors.
    echelon = []
    pivots = []

    def insert(vec) -> bool:
        """Insert ``vec`` into the echelon span.  Return True if it was new."""
        nonlocal echelon, pivots
        v = vec
        for row, pivot in zip(echelon, pivots):
            if v[pivot] != 0:
                v = v - (v[pivot] / row[pivot]) * row
        if v.is_zero():
            return False
        pivot = next(i for i in range(flat_dim) if v[i] != 0)
        # Clear this pivot in existing rows.
        for idx, row in enumerate(echelon):
            if row[pivot] != 0:
                echelon[idx] = row - (row[pivot] / v[pivot]) * v
        echelon.append(v)
        pivots.append(pivot)
        return True

    insert(flatten(identity))
    for gen in generators:
        insert(flatten(gen))

    truncated = False
    changed = True
    while changed and not truncated:
        changed = False
        current = [unflatten(v) for v in echelon]
        for mat in current:
            for gen in generators:
                for candidate in (mat * gen, gen * mat):
                    if insert(flatten(candidate)):
                        changed = True
                        if len(echelon) >= limit:
                            truncated = True
                            break
                if truncated:
                    break
            if truncated:
                break
    return len(echelon), truncated


def _vector_orbit_size(generators, vector, limit: int) -> tuple[int, bool]:
    """Size of the orbit of ``vector`` under the group generated, truncated."""
    seen = {_vector_key(vector)}
    frontier = [vector]
    truncated = False
    gens = list(generators) + [~g for g in generators]
    while frontier:
        current = frontier.pop()
        for gen in gens:
            candidate = gen * current
            key = _vector_key(candidate)
            if key in seen:
                continue
            if len(seen) >= limit:
                truncated = True
                return len(seen), truncated
            seen.add(key)
            frontier.append(candidate)
    return len(seen), truncated


def braid_monodromy_images(
    events,
    d,
    *,
    check=True,
    burau_specs=None,
    matrix_group_limit=5000,
    reduced=False,
    profile=True,
    algebra_limit=None,
    orbit_limit=2000,
    skip_group_bfs=False,
):
    """Images of the braid-monodromy subgroup ``M = <beta_i> <= B_d``.

    Complexified-real monodromy braids are conjugates of squared half-twists,
    hence pure: the Artin image in ``S_d`` is trivial and is reported only as
    a sanity check.  Useful finite images come from Burau specializations
    ``t |-> t0`` in ``GF(p)``.

    For each specialization we record:

    * multiplicative orders of the specialized monodromy matrices;
    * the size of the subgroup they generate, via a bounded BFS (so n=11
      jobs cannot hang on ``|GL_n(F_p)|``-scale order computations);
    * when ``profile`` is true: trace histogram of the truncated ball,
      dimension of the matrix algebra generated, orbit sizes of the first
      standard basis vector and the all-ones vector.

    Set ``skip_group_bfs=True`` to compute only Hurwitz-stable cheap
    invariants (generator orders, det-image, algebra dimension).

    ``burau_specs`` is a list of ``(p, t0)``.
    """
    from sage.all import GF, vector

    from .braidmon import braid_monodromy_wiring

    if burau_specs is None:
        burau_specs = [
            (5, 2),
            (5, 3),
            (7, 3),
            (11, 2),
            (11, 3),
        ]

    braids = braid_monodromy_wiring(events, d, check=check)
    result = {
        "num_braids": len(braids),
        "artin_symmetric": None,
        "burau": [],
        "reduced": bool(reduced),
    }

    Sd = libgap.SymmetricGroup(int(d))
    gap_perms = []
    for braid in braids:
        perm = braid.permutation()
        images = [int(perm(i)) for i in range(1, d + 1)]
        gap_perms.append(libgap.PermList(images))
    artin_image = libgap.Subgroup(Sd, gap_perms)
    result["artin_symmetric"] = _gap_group_summary(artin_image)

    for prime, t0 in burau_specs:
        prime = int(prime)
        field = GF(prime)
        t_value = field(int(t0) % prime)
        if t_value == 0:
            result["burau"].append(
                {"p": prime, "t": int(t0), "status": "skipped_t_zero"}
            )
            continue
        try:
            mats = [
                _burau_matrix_mod(
                    braid, field, t_value, reduced=reduced
                )
                for braid in braids
            ]
            mats = [mat for mat in mats if mat.is_invertible()]
            if not mats:
                result["burau"].append(
                    {
                        "p": prime,
                        "t": int(t_value),
                        "status": "no_invertible_matrices",
                    }
                )
                continue
            generator_orders = sorted(
                int(mat.multiplicative_order()) for mat in mats
            )
            entry = {
                "p": prime,
                "t": int(t_value),
                "status": "computed",
                "generator_orders": generator_orders,
                "num_generators_used": len(mats),
            }

            det_units = {mat.det() for mat in mats}
            det_units |= {(~mat).det() for mat in mats}
            det_group = {field(1)}
            det_frontier = [field(1)]
            while det_frontier:
                cur = det_frontier.pop()
                for unit in det_units:
                    nxt = cur * unit
                    if nxt not in det_group:
                        det_group.add(nxt)
                        det_frontier.append(nxt)
            entry["det_image_order"] = len(det_group)
            entry["det_generators"] = sorted(int(u) for u in det_units)

            dim_cap = algebra_limit
            if dim_cap is None:
                dim_cap = mats[0].nrows() ** 2 + 1
            alg_dim, alg_trunc = _matrix_algebra_dim(mats, int(dim_cap))
            entry["algebra_dim"] = alg_dim
            entry["algebra_truncated"] = bool(alg_trunc)

            if not skip_group_bfs:
                if profile:
                    profile_data = _bounded_matrix_group_profile(
                        mats, int(matrix_group_limit)
                    )
                    entry["order"] = profile_data["order"]
                    entry["truncated"] = profile_data["truncated"]
                    entry["status"] = (
                        "truncated" if profile_data["truncated"] else "computed"
                    )
                    entry["trace_histogram"] = profile_data["trace_histogram"]
                    entry["element_order_histogram"] = profile_data[
                        "element_order_histogram"
                    ]
                else:
                    order, truncated = _bounded_matrix_group_size(
                        mats, int(matrix_group_limit)
                    )
                    entry["order"] = order
                    entry["truncated"] = bool(truncated)
                    entry["status"] = "truncated" if truncated else "computed"
                if profile:
                    n = mats[0].nrows()
                    e0 = vector(field, [field(1)] + [field(0)] * (n - 1))
                    ones = vector(field, [field(1)] * n)
                    orb0, orb0_trunc = _vector_orbit_size(
                        mats, e0, int(orbit_limit)
                    )
                    orb1, orb1_trunc = _vector_orbit_size(
                        mats, ones, int(orbit_limit)
                    )
                    entry["orbit_e0"] = orb0
                    entry["orbit_e0_truncated"] = bool(orb0_trunc)
                    entry["orbit_ones"] = orb1
                    entry["orbit_ones_truncated"] = bool(orb1_trunc)
            result["burau"].append(entry)
        except Exception as error:
            result["burau"].append(
                {
                    "p": prime,
                    "t": int(t_value),
                    "status": "error",
                    "message": f"{type(error).__name__}: {error}",
                }
            )
    return result
