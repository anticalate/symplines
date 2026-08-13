r"""
Braid monodromy and fundamental groups of complexified pseudoline arrangements.

A pseudoline arrangement in RP^2 is encoded by a *wiring diagram*: d wires
(numbered 1..d from bottom to top on the left side), and a left-to-right
sequence of *events*.  Each event is an interval of consecutive positions
(a, b) with 1 <= a < b <= d, meaning the wires currently occupying positions
a..b all cross at a single point (a point of multiplicity b - a + 1), which
reverses their order.  For a pseudoline arrangement every pair of wires must
cross exactly once, so the total multiplicity satisfies
sum C(b-a+1, 2) = C(d, 2), and the final order of wires is reversed.

By Ruberman-Starkston, any such arrangement extends to an arrangement of
symplectic spheres in CP^2 ("symplectic lines"); the extension is fibered over
the pencil of vertical complex lines and its braid monodromy is given by the
classical complexified-real formula (Cogolludo, "Braid monodromy of algebraic
curves", Sec. 3.1; Cordovil; Salvetti):

    beta_i = (Delta_1 * ... * Delta_{i-1}) * Delta_i^2 * (...)^{-1}

where Delta_j is the positive half twist on the interval of event j and events
are consumed in sweep order.  Feeding these braids to Sage's
``fundamental_group_from_braid_mon`` computes pi_1 of the complement in C^2
(affine) or CP^2 (projective).
"""

from sage.all import BraidGroup, prod
from sage.schemes.curves.zariski_vankampen import fundamental_group_from_braid_mon

from .core_wiring import check_wiring


def halftwist(B, a, b):
    """Positive half twist Delta on strand positions a..b (inclusive, 1-based)."""
    word = []
    for r in range(b - 1, a - 1, -1):
        word.extend(range(a, r + 1))
    return B(word) if word else B.one()


def braid_monodromy_wiring(events, d, check=True):
    """Braid monodromy of the complexified arrangement, as list of braids in B_d.

    Events are consumed in the given (sweep) order.  The product
    beta_n * ... * beta_1 equals the full twist Delta^2 in B_d.
    """
    if check:
        check_wiring(events, d)
    B = BraidGroup(d)
    bm = []
    prefix = B.one()
    for (a, b) in events:
        ht = halftwist(B, a, b)
        bm.append(prefix * ht * ht * prefix ** (-1))
        prefix = prefix * ht
    return bm


def full_twist_check(events, d):
    """Sanity check: product of monodromy braids equals the full twist."""
    B = BraidGroup(d)
    bm = braid_monodromy_wiring(events, d, check=False)
    lhs = prod(reversed(bm), B.one())
    delta = halftwist(B, 1, d)
    return lhs == delta * delta


def fundamental_group_wiring(events, d, projective=True, simplified=True,
                             puiseux=True, check=True):
    """pi_1 of the complement of the complexified pseudoline arrangement.

    projective=True: complement in CP^2 of the d spheres.
    projective=False: complement in C^2 (line at infinity is generic since
    all pairs cross affinely).
    """
    bm = braid_monodromy_wiring(events, d, check=check)
    return fundamental_group_from_braid_mon(
        bm, degree=d, simplified=simplified, projective=projective,
        puiseux=puiseux)
