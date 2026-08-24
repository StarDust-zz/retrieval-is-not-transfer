# Retrieval is not transfer

A strategy that worked on one model is an optimization hypothesis on
the next. It becomes transferable knowledge only after target-side
validation under a frozen verifier. A certificate licenses a trial,
never a claim.

**Falsifier:** two models with the same architecture label are always
IRG-close; a retrieved source skill is written as target evidence
before a target-side trial; unconditional nearest-neighbor reuse of
`cfg` on a 1-D cloth/rigid alias has nonnegative true ΔU; a 1-D
archive with opposite settled signs still certifies `cfg`; a paired
effect with ΔU=10 and protected violation v=3 is accepted; adding a
second probe fails to split that collision; or a screen-only ΔU=+2
row is treated as settled and retrieved.

## Source

Wu, Nie, Kou, Yin, Yao, Chen, Ma, Zhou, Song, Zhuge, Cui, Zhang.
*VERDI: Retrieval Is Not Transfer for Continual World Model
Optimization.* arXiv:2608.09537, August 2026.
https://arxiv.org/abs/2608.09537
Project: https://verdiwm-anno.github.io/

## Object (paper eqs. 2–8, Table 4)

Discrete IRG on shared probe coordinates, not architecture labels.

    φ = J                 (probe responses; paper also keeps G, Σ)
    dist_IRG²(φ, ψ) = ‖J_φ − J_ψ‖²     (eq. 14, cap term dropped)
    Δy = (ΔU, v_1, …)     (eq. 2; v_j ≤ 0 passes)
    accept iff ΔU > τ and every v_j ≤ 0
    C(a) = compile ∧ overlap ∧ N_eff ∧ align ∧ sign_agree ∧ LCB ∧ protected
                            (eq. 7; licenses a trial, not a claim)
    collision: dist ≤ ε and r_x(a) r_y(a) < 0     (eq. 8)

1-D action-scale chart aliases rigid (true cfg ΔU = +3) and cloth
(true cfg ΔU = −4). A time-mix probe splits them. `next_force` is
the cloth skill. A Cosmos-style `rep` has ΔU = 10 with v = 3. An
arm `self_force` screen is +2; held-out confirmation is −1.

## What ran (7/7)

1. **IRG ≠ architecture.** Two transformers, J = (2,0) vs (0,2),
   dist² = 8. A CNN with J = (2,0) has dist² = 0 to the first.
2. **Retrieval is a hypothesis.** Nearest source `cfg` is queued.
   Target IEM has no settled `cfg` row.
3. **Unconditional negative transfer.** Cloth target sits on rigid's
   1-D fingerprint. Blind reuse of `cfg` has true ΔU = −4.
4. **Certificate abstains on sign disagreement.** Rigid and cloth
   are both 1-D neighbors with opposite settled `cfg`. C = 0.
5. **Protected cannot average away.** Scalar 10 − 3 = 7 would pass.
   Vector (10, v=3) fails the gate. Certificate `protected_ok` is
   false.
6. **Collision splits after a new probe.** 1-D dist² = 0 with
   opposite `cfg`. 2-D dist² = 9. Cloth now neighbors only itself;
   `next_force` certifies and the frozen verifier accepts it.
7. **Screen is not confirmation.** Screen ΔU = +2, held-out ΔU = −1.
   Unsettled rows are not retrieved. C fails on N_eff.

## Keepers

If 7/7 pass, the object that is now a fact is: **a retrieved repair
is a hypothesis; a certificate is a trial license; settled evidence
is a paired vector under a frozen verifier.** Architecture labels
do not name IRG neighbors. A 1-D alias is a collision, not a
recipe. Averaging a protected violation into ΔU is a different
(illegal) lowering. A screen is not a claim.

Nothing here is Ctrl-World, Cosmos, RoboCoin, a GPU-hour ledger, or
the paper's 0.34 → 0.06 number. Those are their measurements. This
pack is the discrete contract of eqs. 2–8.
