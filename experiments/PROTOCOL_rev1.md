# Protocol: first revision (reviewer round 1)

Written and committed on 17 Nov 2026, before any run of this revision. Code: `experiments/rev1.py`,
`experiments/linear_baselines.py`, `train.py` (flags `--fb`, `--no_pfac`, `--no_mag`, `--no_bias`, `--dump`, `--batch`),
queue `experiments/queue_rev1.sh`. Results: `results_rev1/`. The data, sampling, early stopping and metrics are those
of `experiments/es.py` (`PROTOCOL_text.md`) unless stated otherwise. TUNE: seed 1, up to 20 epochs, patience 5.
FINAL: up to 60 epochs, patience 10, test metrics at the best validation macro F1 epoch.

The main tables of the paper keep the pre-registered protocols. The runs below are additional analyses.

## A. Ablations of GG-TL (reviewer M1)

At the anchors 200 and 1000, on all six datasets, seeds 1 to 3, FINAL. Compared with the GG-TL FINAL runs (60-epoch
cap) of the same cells by Welch's t-test.

* `fb_cotm`: the GG-TL readout (ternary, Adam, STE, offsets) with the clause feedback of the CoTM rule applied to the
  ternary votes (`GGReadout.cotm_feedback`): one random negative class per sample, selection probabilities
  (T - v_y)/2T and (T + v_q)/2T, Type I or II by the sign of the ternary weight (zero counts as positive, as in our
  CoTM), Type II suppressed where Type I is selected. This isolates the clause-feedback rule from the readout learner.
  Learning rate of the selected GG-TL setting, T = Tm n with Tm of the selected CoTM setting, s tuned over
  {1.5, 2, 5, 10, 20} (TUNE, seed 1, selection on validation macro F1).
* `no_pfac`: GG-TL without the factor (1 - p_y). `no_mag`: GG-TL with min(1, |g|/mean|g|) replaced by 1.
  `no_bias`: GG-TL with the class offsets fixed at 0. All at the selected GG-TL setting, not retuned.

The opposite cell of the 2 x 2 design (GG clause feedback with the integer CoTM readout) is not run: GG feedback
needs a differentiable readout, and the CoTM readout has no probabilistic output without an additional, arbitrary
logit scale.

## Addendum A2 (17 Nov 2026, written after the part-A results and before the runs below)

In part A, `fb_cotm` used T = Tm n with the Tm selected for the CoTM. The CoTM selects Tm for integer weights whose
magnitude grows during training, whereas the ternary votes of the GG-TL readout satisfy |v| <= n. With Tm >= 1, the
selection probabilities (T - v_y)/2T and (T + v_q)/2T then stay close to 1/2, so the part-A margin is not calibrated
for the ternary readout. Tm of `fb_cotm` is therefore retuned over the CoTM grid {0.03, 0.1, 0.3, 1, 2.5, 5, 10, 20}
at the s and learning rate selected in part A (TUNE, seed 1). The setting with the best validation macro F1 over the
part-A and part-A2 settings is run with seeds 1 to 3 (FINAL). The paper reports this setting and states the part-A
result. Code: `rev1.py` phases `abl2_tune` and `abl2_final`.

## Addendum A3 (19 Nov 2026, written after all part A to G results and before the runs below; round-2 referee, R1)

The round-2 referee noted two properties of `fb_cotm` that may favour GG feedback. (i) The CoTM rule takes the
feedback type from the sign of the weight and treats a zero weight as positive. About half of the GG-TL ternary votes
are zero, whereas the CoTM weights are almost never zero, so for these clause and class pairs the feedback type of
`fb_cotm` carries no sign information. (ii) The selected s of `fb_cotm` lies at the lower grid edge (1.5) in most
cells, and the grid was not extended to s = 1.

* `fb_cotm0` (`--fb cotm0`, `GGReadout.cotm_feedback(skip_zero=True)`): the CoTM rule as in `fb_cotm`, except that a
  clause and class pair with a zero ternary weight receives no feedback (Type I for a positive weight of the target
  class or a negative weight of the sampled negative class, Type II for the opposite signs, nothing for a zero weight).
  lr and Tm are those of the `fb_cotm` setting selected over parts A and A2. s is tuned over {1, 1.5, 2, 5, 10, 20}
  (TUNE, seed 1, validation macro F1). The selected setting is run with seeds 1 to 3 (FINAL).
* `fb_cotm` at s = 1, with the lr and Tm of its setting selected over parts A and A2 (TUNE, seed 1). The setting with
  the best validation macro F1 over parts A, A2 and this run is run with seeds 1 to 3 (FINAL). Where the selection does
  not change, the existing final runs are reused.
* Both anchors (200, 1000), all six datasets. Code: `rev1.py` phases `abl3_tune` and `abl3_final`.
* The paper reports both variants against GG-TL and against our CoTM, with the share of the GG-TL to CoTM difference
  that each variant removes, whichever way the results go. If `fb_cotm0` or the updated `fb_cotm` removes clearly less
  of the difference than the part-A2 variant, the claim that the feedback rule accounts for most of the difference is
  revised accordingly.

## B. Clause dumps (reviewer M6)

GG-TL, GG-TH and CoTM at the anchors 200 and 1000, six datasets, seed 1, FINAL, with the include masks and readout
weights saved at the best validation epoch. These runs repeat the seed-1 FINAL runs of `results_es` (deterministic
seeds); their logs are checked against the originals. Reported: literals per clause split into plain and negated
literals, and the number of nonzero ternary votes per clause (GG-TL).

## C. CoTM mini-batch size (reviewer M2)

Our CoTM computes the votes once per mini-batch of 64 samples. CoTM with mini-batch size 1 (per-sample updates) at
n = 200 on ALeRCE, R52 and WOS, seeds 1 to 3, FINAL, at the selected CoTM setting. Compared with the B = 64 runs by
Welch's t-test.

## D. One grid step beyond boundary optima (reviewer M2, M4)

For GG-TL, CoTM and the TMU multi-class TM, at every anchor where the selected setting lies on the lower or upper edge
of a grid axis with at least three values, one setting one step beyond the edge is tuned (TUNE, seed 1), the other axes
held at the optimum. Steps: s 1.5 -> 1.0, s upper -> 2x; learning rate /3 or x3; Tm /3 or x2. If the extension changes
the selected setting, FINAL runs (seeds 1 to 3) are made at the budgets mapped to that anchor and reported as a
sensitivity analysis next to the pre-registered results.

## E. Additional seeds (reviewer M3)

GG-TL and CoTM, all 36 cells, seeds 4 to 8 at the selected settings. Settings that were rerun with 120 epochs in the
early-stopping study (all three seeds in `ext_*` files) use the 120-epoch protocol for the new seeds too, the others
FINAL. Analysis: seeds 2 to 8 (seven seeds, disjoint from the tuning seed 1). Per cell: mean difference, 95%
confidence interval (Welch), Welch's p, Holm correction over the 36 cells. Across cells: Wilcoxon signed-rank test
on the 36 cell means and on the six dataset means. Macro F1, balanced accuracy and accuracy are all reported.

## F. Linear reference baselines (reviewer M7)

Multinomial logistic regression and a linear SVM on the same binarized features (`experiments/linear_baselines.py`):
C in {0.01, 0.1, 1, 10, 100} x class_weight in {None, balanced}, selected on validation macro F1, refit with seeds 1 to 3.

## G. TMU coalesced classifier, tuned (reviewer M2)

The TMU coalesced classifier tuned at n = 200 (TUNE, seed 1) over the CoTM grid of `es.py` (s in {1.5, 2, 5, 10, 20} x
Tm in {0.03, 0.1, 0.3, 1, 2.5, 5, 10, 20}) on ALeRCE, R52, Sector, RCV1 and 20NG, and over s in {1.5, 2, 5} x
Tm in {2.5, 5, 10, 20} on WOS (one epoch on WOS takes about 110 s at n = 200). FINAL runs at the selected setting,
seeds 1 to 3, compared with our CoTM at n = 200.

## Reporting

All results are reported, including those that weaken the paper's claims.

## Addendum A4 (29 Nov 2026, written before the runs below; reported by a co-author during code review)

Bug in the `no_mag` ablation of part A. In `GGReadout.train_step` (ggth/tm.py), the feedback selection drew
`rng.random(prob.shape)`. With `no_mag`, `prob = (1 - p_y)` has shape (B, 1), so one random number was drawn per
sample, and either all clauses of a sample received feedback or none did. The intended rule selects each clause
independently with the same probability 1 - p_y. Fix: draw `rng.random(g.shape)`, i.e., one number per sample and
clause. For all other variants, `prob` already has shape (B, n), so their random streams and results are unchanged
(checked: the no_pfac run r52, n = 200, seed 1 reproduces its stored validation macro F1 bit for bit).

Rerun: the 36 FINAL runs of `no_mag` (six datasets, n = 200 and 1000, seeds 1 to 3) at the selected GG-TL setting, as
in part A. The superseded results are kept in `results_rev1/abl/no_mag_superseded/` and are not reported. The paper
reports the rerun, whichever way it goes.

## Addendum A5 (29 Nov 2026, exploratory, written before the runs below; suggested by a co-author)

Question: does an SGD-like feedback probability, pi_j = min(1, lam |g_j|), work as well as Eq. (3)? With it, the
expected TA change is proportional to the gradient, the factor 1 - p_y is implicit (for GG-TL, |g_j| <= 2 alpha (1 - p_y)),
and lam sets the amount of feedback, so that the distribution of the feedback can be compared at a matched amount.

Design (GG-TL only, n = 200, all six datasets, selected GG-TL setting s and lr unchanged):
- Tuning: seed 1, TUNE protocol, lam in {0.3, 1, 3, 10, 30, 100}. The grid brackets the effective scale of Eq. (3)
  (probe: mean feedback rate / mean |g| of about 3 on R52 and 20NG). Two reference runs with seed 1 and the TUNE
  protocol log the mean feedback rate of Eq. (3) (gg_ref) and of no_mag (nomag_ref).
- Final: seeds 1 to 3, FINAL protocol, at (a) the lam with the best validation macro F1 and (b) the lam whose mean
  feedback rate during tuning is closest (in log) to that of no_mag. (b) compares feedback proportional to |g| with
  uniform feedback at a matched amount.
- Comparison: Welch's t-test against the GG-TL finals (Eq. (3)) and the no_mag finals (A4) at n = 200.
- This is exploratory. Whether it enters the paper is decided after the results, and the paper will say so if it does.
- Logging: every GG run now records per epoch the mean feedback probability and the mean |g| over clauses with
  g != 0 (fb_rate, mean_absg). The statistics consume no random numbers, so earlier runs remain bit-identical
  (checked on the stored no_pfac run, r52, n = 200, seed 1).

## Addendum A6 (29 Nov 2026, written after the A5 results and before the runs below; requested by the authors)

A5 found the SGD-like probability pi_j = min(1, lam |g_j|) more accurate than Eq. (3) at n = 200, with the best lam at
the upper grid edge (100) on four of six datasets. A6 (1) extends the lam grid and (2) runs the rule at all budgets.

- Model gg_sgd: GG-TL with pi_j = min(1, lam |g_j|), all other parts unchanged.
- Tuning: seed 1, TUNE protocol, at both anchors (200 and 1000), lam in {0.3, 1, 3, 10, 30, 100, 300, 1000}, at the
  (s, lr) selected for GG-TL at that anchor. If the best lam is 1000, lam = 3000 is added. The A5 runs at n = 200 are
  reused. (s, lr) are not retuned for the new rule, so the tuning budget of gg_sgd (8 or 9 settings) is smaller than
  that of GG-TL (30 settings), which can only favor Eq. (3).
- Final: seeds 1 to 3, FINAL protocol, all six budgets, budgets mapped to anchors as for GG-TL.
- Analysis: per cell, Welch's t-test of gg_sgd against GG-TL and against the CoTM; counts of significant cells and
  mean differences, as in Table 3. Whether gg_sgd replaces Eq. (3) in the paper is decided after the results; if it
  does, the paper states that the rule was adopted after this comparison.
