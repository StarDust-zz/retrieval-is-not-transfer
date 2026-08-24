#!/usr/bin/env python3
"""Retrieval is not transfer.

Wu, Nie, et al. "VERDI: Retrieval Is Not Transfer for Continual World
Model Optimization." arXiv:2608.09537, 16 Aug 2026.
https://arxiv.org/abs/2608.09537

Stdlib + fractions only. Run: python3 experiment.py
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

F = Fraction


# ---------------------------------------------------------------------------
# Discrete IRG
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Fingerprint:
    """Optimization fingerprint: shared probe responses, not an arch label."""

    j: Tuple[F, ...]  # one coordinate per typed probe
    arch: str = ""
    hooks: Tuple[str, ...] = ()
    support: Tuple[str, ...] = ()


def dist_irg(a: Fingerprint, b: Fingerprint) -> F:
    """Eq. 14 reduced to Euclidean on the shared probe chart (no cap term)."""
    if len(a.j) != len(b.j):
        raise ValueError("charts must share probe coordinates")
    return sum((x - y) ** 2 for x, y in zip(a.j, b.j))  # squared, exact


def overlap(a: Fingerprint, b: Fingerprint) -> F:
    if not a.support and not b.support:
        return F(1)
    sa, sb = set(a.support), set(b.support)
    if not sa or not sb:
        return F(0)
    return F(len(sa & sb), len(sa | sb))


@dataclass(frozen=True)
class Effect:
    """Paired change vector. First coord is ΔU; rest are protected violations.

    v_j <= 0 passes (paper eq. 2, 7). A gain cannot cancel a violation.
    """

    delta_u: F
    violations: Tuple[F, ...] = ()

    def accepted(self, tau: F = F(0)) -> bool:
        return self.delta_u > tau and all(v <= 0 for v in self.violations)

    def scalar_average(self) -> F:
        """Illegal lowering: fold protected coords into a single score."""
        return self.delta_u - sum(self.violations)


@dataclass(frozen=True)
class Record:
    """Settled IEM row: a skill on a source campaign, or None if only a hypothesis."""

    skill: str
    source: Fingerprint
    effect: Effect
    settled: bool  # True only after held-out confirmation under frozen V


# ---------------------------------------------------------------------------
# Certificate (paper eq. 7): licenses a trial, never a claim
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Certificate:
    compile: bool
    overlap_ok: bool
    n_eff_ok: bool
    align_ok: bool
    sign_agree: bool
    lcb_ok: bool
    protected_ok: bool

    def pass_(self) -> bool:
        return (
            self.compile
            and self.overlap_ok
            and self.n_eff_ok
            and self.align_ok
            and self.sign_agree
            and self.lcb_ok
            and self.protected_ok
        )


def neighbors(
    target: Fingerprint,
    archive: Sequence[Record],
    skill: str,
    eps: F,
) -> List[Record]:
    return [
        r
        for r in archive
        if r.skill == skill and r.settled and dist_irg(target, r.source) <= eps
    ]


def sign_agreement(rows: Sequence[Record]) -> bool:
    if not rows:
        return False
    signs = [1 if r.effect.delta_u > 0 else -1 if r.effect.delta_u < 0 else 0 for r in rows]
    nonzero = [s for s in signs if s != 0]
    return bool(nonzero) and all(s == nonzero[0] for s in nonzero)


def predicted_effect(rows: Sequence[Record]) -> Optional[Effect]:
    """Eq. 6 reduced: equal-weight mean of neighbor ΔU and violations."""
    if not rows:
        return None
    n = F(len(rows))
    du = sum((r.effect.delta_u for r in rows), F(0)) / n
    k = max(len(r.effect.violations) for r in rows)
    viol = []
    for j in range(k):
        s = F(0)
        for r in rows:
            v = r.effect.violations[j] if j < len(r.effect.violations) else F(0)
            s += v
        viol.append(s / n)
    return Effect(du, tuple(viol))


def certify(
    target: Fingerprint,
    skill: str,
    archive: Sequence[Record],
    *,
    eps: F,
    rho_min: F = F(1, 2),
    n_min: int = 1,
    tau: F = F(0),
) -> Certificate:
    compile_ok = skill in target.hooks
    rows = neighbors(target, archive, skill, eps)
    ov = max((overlap(target, r.source) for r in rows), default=F(0))
    pred = predicted_effect(rows)
    return Certificate(
        compile=compile_ok,
        overlap_ok=ov >= rho_min,
        n_eff_ok=len(rows) >= n_min,
        align_ok=True,  # same chart in this pack; misalignment is a missing probe
        sign_agree=sign_agreement(rows),
        lcb_ok=pred is not None and pred.delta_u > tau,
        protected_ok=pred is not None and all(v <= 0 for v in pred.violations),
    )


def retrieve_unconditional(
    target: Fingerprint, archive: Sequence[Record]
) -> Optional[Record]:
    """Nearest settled record, any skill. No certificate."""
    settled = [r for r in archive if r.settled]
    if not settled:
        return None
    return min(settled, key=lambda r: (dist_irg(target, r.source), r.skill))


# ---------------------------------------------------------------------------
# Toy backbones (not world models: just probe J, hooks, true effects)
# ---------------------------------------------------------------------------

# 1-D chart aliases rigid and cloth (both respond +2 to action-scale).
RIGID_1D = Fingerprint(j=(F(2),), arch="acwm", hooks=("cfg", "self_force"), support=("contact",))
CLOTH_1D = Fingerprint(j=(F(2),), arch="acwm", hooks=("cfg", "next_force"), support=("deform",))

# 2-D chart after collision-driven probe (action-time mix).
RIGID_2D = Fingerprint(j=(F(2), F(0)), arch="acwm", hooks=("cfg", "self_force"), support=("contact",))
CLOTH_2D = Fingerprint(j=(F(2), F(3)), arch="acwm", hooks=("cfg", "next_force"), support=("deform",))

# Architecture-label decoys.
TX_A = Fingerprint(j=(F(2), F(0)), arch="transformer", hooks=("cfg",), support=("contact",))
TX_B = Fingerprint(j=(F(0), F(2)), arch="transformer", hooks=("cfg",), support=("deform",))
CNN = Fingerprint(j=(F(2), F(0)), arch="cnn", hooks=("cfg",), support=("contact",))

# Source IEM
SRC_RIGID_CFG = Record("cfg", RIGID_1D, Effect(F(3), (F(-1),)), settled=True)
SRC_CLOTH_CFG = Record("cfg", CLOTH_1D, Effect(F(-4), (F(-1),)), settled=True)
SRC_RIGID_CFG_2D = Record("cfg", RIGID_2D, Effect(F(3), (F(-1),)), settled=True)
SRC_CLOTH_CFG_2D = Record("cfg", CLOTH_2D, Effect(F(-4), (F(-1),)), settled=True)
SRC_CLOTH_NF = Record("next_force", CLOTH_2D, Effect(F(5), (F(0),)), settled=True)

# Protected-sacrifice source: looks great as a scalar.
SRC_SACRIFICE = Record(
    "rep",
    Fingerprint(j=(F(1), F(1)), arch="cosmos", hooks=("rep",), support=("struct",)),
    Effect(F(10), (F(3),)),  # ΔU huge, protected violation
    settled=True,
)

# Screen-only (not settled).
SRC_SCREEN = Record(
    "self_force",
    Fingerprint(j=(F(4),), arch="arm", hooks=("self_force",), support=("artic",)),
    Effect(F(2), (F(0),)),
    settled=False,
)


# True target-side effects (oracle of the frozen verifier). Not in the archive.
TRUE: Dict[Tuple[str, str], Effect] = {
    ("cloth", "cfg"): Effect(F(-4), (F(-1),)),
    ("cloth", "next_force"): Effect(F(5), (F(0),)),
    ("rigid", "cfg"): Effect(F(3), (F(-1),)),
    ("cosmos", "rep"): Effect(F(10), (F(3),)),
    ("arm", "self_force"): Effect(F(-1), (F(0),)),  # confirmation flips the screen
}


def apply_true(kind: str, skill: str) -> Effect:
    return TRUE[(kind, skill)]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_1_irg_is_not_architecture() -> None:
    """Same arch label, different J → far. Different labels, same J → dist 0."""
    assert TX_A.arch == TX_B.arch == "transformer"
    assert dist_irg(TX_A, TX_B) == F(8)
    assert CNN.arch != TX_A.arch
    assert dist_irg(CNN, TX_A) == F(0)
    print("1. IRG ≠ architecture. transformer pair dist²=8; cnn↔transformer dist²=0.")


def test_2_retrieval_is_a_hypothesis() -> None:
    """Nearest source skill is queued as a hypothesis, not written as target evidence."""
    target = CLOTH_1D
    archive = [SRC_RIGID_CFG]
    hyp = retrieve_unconditional(target, archive)
    assert hyp is not None and hyp.skill == "cfg"
    target_iem: List[Record] = []  # target campaign has no settled cfg yet
    assert not any(r.skill == "cfg" and r.settled for r in target_iem)
    print("2. Retrieved cfg is a hypothesis. Target IEM has no settled cfg row.")


def test_3_unconditional_negative_transfer() -> None:
    """1-D alias: cloth target sits on rigid's fingerprint. Blind reuse of cfg hurts."""
    target = CLOTH_1D
    # Recency / insertion order: rigid was archived first; same dist, min() picks it
    archive = [SRC_RIGID_CFG]
    hyp = retrieve_unconditional(target, archive)
    assert hyp is not None and hyp.skill == "cfg"
    got = apply_true("cloth", hyp.skill)
    assert got.delta_u < 0
    assert dist_irg(target, hyp.source) == F(0)
    print("3. Unconditional reuse: cloth←rigid cfg, dist²=0, true ΔU=-4.")


def test_4_certificate_abstains_on_sign_disagreement() -> None:
    """Two 1-D neighbors, opposite signs. Certificate fails. No transfer claim."""
    target = CLOTH_1D
    archive = [SRC_RIGID_CFG, SRC_CLOTH_CFG]
    # both at dist 0, opposite ΔU
    rows = neighbors(target, archive, "cfg", eps=F(0))
    assert len(rows) == 2
    assert not sign_agreement(rows)
    cert = certify(target, "cfg", archive, eps=F(0))
    assert not cert.sign_agree
    assert not cert.pass_()
    print("4. Certificate abstains: 1-D neighbors disagree on sign of cfg.")


def test_5_protected_cannot_average_away() -> None:
    """ΔU=10 with v=3 is a scalar win and a vector fail. Gate keeps the vector."""
    e = SRC_SACRIFICE.effect
    tau = F(1)
    assert e.delta_u > tau
    assert e.scalar_average() == F(7)  # 10 - 3, would pass a scalar gate
    assert not e.accepted(tau)
    target = Fingerprint(j=(F(1), F(1)), arch="cosmos", hooks=("rep",), support=("struct",))
    cert = certify(target, "rep", [SRC_SACRIFICE], eps=F(0), tau=tau)
    assert cert.lcb_ok and not cert.protected_ok
    assert not cert.pass_()
    true = apply_true("cosmos", "rep")
    assert not true.accepted(tau)
    print("5. Protected gate: scalar 7 would pass; vector (10, v=3) is rejected.")


def test_6_collision_splits_after_new_probe() -> None:
    """Same 1-D J, opposite settled cfg → collision. Time-mix probe splits the chart."""
    eps = F(0)
    d1 = dist_irg(RIGID_1D, CLOTH_1D)
    assert d1 <= eps
    r_rigid = SRC_RIGID_CFG.effect.delta_u
    r_cloth = SRC_CLOTH_CFG.effect.delta_u
    collision_1d = d1 <= eps and r_rigid * r_cloth < 0
    assert collision_1d

    d2 = dist_irg(RIGID_2D, CLOTH_2D)
    assert d2 == F(9)  # (0-3)²
    collision_2d = d2 <= eps and r_rigid * r_cloth < 0
    assert not collision_2d

    target = CLOTH_2D
    archive = [SRC_RIGID_CFG_2D, SRC_CLOTH_CFG_2D, SRC_CLOTH_NF]
    rows_cfg = neighbors(target, archive, "cfg", eps=F(0))
    assert len(rows_cfg) == 1 and rows_cfg[0].source is CLOTH_2D
    cert_cfg = certify(target, "cfg", archive, eps=F(0))
    # cloth's own cfg is negative; LCB fails, sign is consistent (one neighbor)
    assert cert_cfg.sign_agree and not cert_cfg.lcb_ok

    cert_nf = certify(target, "next_force", archive, eps=F(0))
    assert cert_nf.pass_()
    got = apply_true("cloth", "next_force")
    assert got.accepted()
    print("6. Collision on 1-D (dist²=0, opposite cfg). 2-D dist²=9; next_force certifies.")


def test_7_screen_is_not_confirmation() -> None:
    """Certificate of a screen-only row cannot mint a settled claim.

    The arm screen looked positive (ΔU=+2). Frozen held-out V says ΔU=-1.
    Unconditional would still pick it if we treated screens as knowledge;
    settled-only archive correctly has nothing to retrieve.
    """
    screen_archive = [SRC_SCREEN]
    target = Fingerprint(j=(F(4),), arch="arm", hooks=("self_force",), support=("artic",))
    hyp_if_naive = SRC_SCREEN  # what unconditional reuse of *unsettled* would do
    assert hyp_if_naive.effect.delta_u > 0
    true = apply_true("arm", "self_force")
    assert true.delta_u < 0
    assert not SRC_SCREEN.settled
    settled_only = [r for r in screen_archive if r.settled]
    assert retrieve_unconditional(target, settled_only) is None
    cert = certify(target, "self_force", screen_archive, eps=F(0))
    assert not cert.n_eff_ok  # no settled neighbor
    assert not cert.pass_()
    print("7. Screen ΔU=+2 is not a claim. Held-out ΔU=-1. Settled archive retrieves nothing.")


def main() -> None:
    tests = [
        test_1_irg_is_not_architecture,
        test_2_retrieval_is_a_hypothesis,
        test_3_unconditional_negative_transfer,
        test_4_certificate_abstains_on_sign_disagreement,
        test_5_protected_cannot_average_away,
        test_6_collision_splits_after_new_probe,
        test_7_screen_is_not_confirmation,
    ]
    for t in tests:
        t()
    print(f"\n{len(tests)}/{len(tests)} passed.")


if __name__ == "__main__":
    main()
