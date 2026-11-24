# Plan 2026-11-16: does the flow carry anything? (flow-off ablation)

## Why

An external critique (received 2026-11-12/16) points out that SO3C's defining component, the
covariant flow (each round rotates every state by `exp(-T[a]x)`, `so3c_models.py:1315`), has never
been switched off. Checked: all 157 `so3c_message_set` result files ran with the flow on (T = 1).
Every resolved gain so far came from other components: beams, the scalar channel, the pair features,
width and the pair latent. For an invariant output, a Lorentz-invariant function of the momenta is a
function of their Minkowski products, plus Levi-Civita terms for the proper group. So the flow can add
inductive bias, not expressivity. The thesis and the preprint need a measured answer, not an inferred one.

## Goals, non-goals, anti-goals

- **Goal:** measure the flow's contribution to AUC, at K=64 over 60 epochs and on the probe protocol,
  with the reading fixed before either run.
- **Non-goals:** no change to the frozen architecture, no new features, no work on the A100 phase or
  on the library idea this week.
- **Anti-goals:** reading the result selectively (one metric where it helps, another where it hurts);
  moving a rule after seeing data; calling a within-noise difference a finding either way.

## Approaches considered (the user picked a + c on 2026-11-16)

| | run | cost | answers |
|---|---|---|---|
| **a** | K=64, `--pair-lab` model with `--flow-T 0`, seeds 0 and 1, one two-card kernel, 60 epochs | ~9.5 GPU-h | the flow's contribution on top of beams + pair features; 95% half-width ±0.0005 |
| b | the frozen combined model with `--flow-T 0`, seeds 0 and 1, two sessions | ~22.5 GPU-h | the same in the final model; same precision, 3/4 of the week |
| **c** | probe protocol (K=32, 400k jets, 20 epochs), `--pair-lab` with and without `--flow-T 0`, seeds 0-3, one two-card kernel | ~2.2 GPU-h | a tight bound (~±0.0002-0.0003), on the short protocol only |

b runs next week only if a and c disagree.

## Why `--flow-T 0` is the flow-off

With t = 0 the Rodrigues coefficients take the series branch (`so3c/algebra.py:202`) and
`exp(0) = I` exactly, with finite gradients. Everything else is unchanged and still trains:
- the rounds, the scalar channel, its messages and the readout;
- the pair features (float32, as pairlab60);
- the complex channel mixing between rounds.

The states then stay the bivector lift plus linear channel mixing. Only the flow head `w_head` goes
unused: it keeps its initial weights and still counts in the parameter total. The runner records
`T: 0.0` in each result's `so3c_kwargs`.

## Runs

- **a.** `K64_DUAL_RUNS` entry `pairlab60flowoff`: the committed pairlab60 command
  (`--keep-best --pair-lab`) plus `--flow-T 0`, seeds 0 and 1 in parallel, pinned T4 / torch
  2.11.0+cu128, max-seconds 39000. pairlab60 ran 517-541 s per epoch (9.22 h for both), so it fits
  one session. Results go to `results_k64/pairlab60flowoff/`.
- **c.** `PROBE_QUEUES` entry `flowoff-pairlab`: the committed 10-05 probe control command plus
  `--pair-lab` (flow on) or `--pair-lab --flow-T 0` (flow off), seeds 0-3. Each seed's pair starts
  together on the two cards. Budget cap 2.6 h, ~2.2 h expected (probe runs take 0.42-0.50 h). Results
  go to `results_message/repr_screen/flowoff/`.
- Both kernels are pushed at once: two GPU sessions, the account's limit. Total ~12 of the week's ~30 GPU-h.

## Readings, fixed before the push

In both, Δ = (flow on) − (flow off), the flow's contribution, on test AUC, final weights.

**a, K=64.** Δ = mean of pairlab60's two runs (0.98417, 0.98467) − mean of the two flow-off runs.
- **the flow pays** if Δ ≥ +0.0003 and both pairlab60 runs lie above both flow-off runs (the form of
  `K64_CONFIRM_RULE`, mirrored);
- **the flow adds nothing** if Δ ≤ 0;
- otherwise **unresolved**.

Printed with the 95% interval of Δ. It uses the pooled within-configuration sd of all five two-seed
K=64 arms: base60, pairlab60, the pair latent's three seeds, width and the combined model. That is
0.00019 on 6 df, so the interval is about ±0.00048. At that sd a true flow effect of 0.0005 clears the
+0.0003 line with probability 0.85, and one of 0.0007 with 0.98. Context, without a verdict: the
flow-off runs against base60, the flow-on beams-only model.

**c, probe.** Δ = mean of the four flow-on runs − mean of the four flow-off runs, same kernel, Welch.
- **the flow pays** if Δ ≥ +0.00015 and p < 0.05;
- **the flow costs** if Δ ≤ −0.00015 and p < 0.05;
- otherwise **no resolved difference**.

+0.00015 is the probe promotion line, as in `FP64_RULE`. Printed with the 95% interval of Δ. Context,
without a verdict:
- this kernel's flow-on runs against the 8 earlier float32 `--pair-lab` probe runs (the kernel offset);
- the flow-off runs against the 8 probe controls, which are beams-only with the flow on.

## What the outcomes decide

| a | c | conclusion |
|---|---|---|
| adds nothing or unresolved | no resolved difference, or costs | The flow adds nothing measurable to invariant top tagging, within the printed intervals. The paper is repositioned as a construction plus a negative result on the flow (rewrite below). The library idea waits on an equivariant-output task. |
| pays | pays | The flow carries part of the gain. The current framing gets a measured basis; b runs next week to check the final model. |
| pays / not | not / pays | The protocols disagree: run b next week before rewriting. |

## After the result (separate step, needs its own go-ahead)

The rewrite covers README, STATUS "Current best", CITATION.cff and the preprint (version 1.1, a new
Zenodo version):
- **Genre and abstract** around the measured outcome.
- **Wording:** "no ODE solver is involved" (README line 18, preprint lines 51 and 533) becomes "each
  round applies one exponential step with the generator frozen at the round's input, evaluated exactly".
- **Expressivity statement:** O(1,3) invariants are functions of the dot products; SO⁺(1,3) adds
  pseudoscalars. The reflection test-time augmentation (+0.00002) suggests the trained model does not
  use them.
- **The "current best" label:** highest AUC, with its gain over width unresolved. Width is the best
  confirmed configuration and has the best rejection.

## Left to the builder

Tag and notebook names, the summary cells, tests (`--flow-T 0` leaves the output independent of
`w_head`; commands are the committed ones plus the flags), CPU replays of both notebooks, and a short
pre-push check. Any subagents run on Sonnet 5.5.
