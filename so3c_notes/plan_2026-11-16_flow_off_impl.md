# Flow-off ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, verify and push the two pre-registered flow-off kernels: (a) K=64 and (c) probe.

**Architecture:** Two registry entries in `benchmarks/build_notebooks.py` reuse the existing builders.
- `build_k64_dual` gains an optional reading cell, `reading_ref`.
- `build_probe_queue` gains a `"flowoff"` summary.

Notebooks are generated with `--only`, replayed on the CPU, pre-registered in STATUS, then pushed.

**Tech Stack:** Python 3.10, torch 2.11 (CPU locally; T4 with 2.11.0+cu128 on Kaggle), pytest, `benchmarks.kaggle_client`.

**Spec:** `so3c_notes/plan_2026-11-16_flow_off.md`

## Global Constraints

- Flow off means `--flow-T 0` and nothing else differs from the reference command.
- K=64 tag `pairlab60flowoff`: the committed pairlab60 BASE + `["--flow-T", "0"]`, seeds (0, 1), 60 epochs, max-seconds 39000.
- Probe tag `flowoff-pairlab`: the committed probe control BASE plus:
  - `["--pair-lab"]` for arm `pairlab_flowon`;
  - `["--pair-lab", "--flow-T", "0"]` for arm `pairlab_flowoff`.

  Seeds 0-3, each seed's off/on pair consecutive in the job list, budget 2.6 h.
- K=64 reading: Δ = mean(pairlab60) − mean(flow-off), with `FLOW_OFF_RULE = (0.0003, 0.0)`.
  - "the flow pays" if Δ ≥ 0.0003 and min(pairlab60) > max(flow-off);
  - "adds nothing" if Δ ≤ 0;
  - else unresolved.

  95% interval: Δ ± t(0.975, df) · sd · sqrt(1/2 + 1/2), with (sd, df) from the five-arm pool (≈ 0.00019, 6).
- Probe reading: Δ = mean(on) − mean(off), Welch, with `FLOW_PROBE_RULE = (0.00015, 0.05)`.
  - "pays" if Δ ≥ +0.00015 and p < 0.05;
  - "costs" if Δ ≤ −0.00015 and p < 0.05;
  - else "no resolved difference".

  95% interval from the Welch t quantile.
- Build only with `python -m benchmarks.build_notebooks --only <name>`; never bare, `--help` or `--all`.
- Commit explicit paths; the user pushes git. Subagents, if any, run on Sonnet 5.5.

## Review Focus

1. A run labelled flow-off whose result lacks `T: 0.0` (the flag lost on the way) would be read as a flow-off run. The reading cells assert `T == 0.0` on the off arm and that `T` is absent on the on arm. (Task 2 Step 3, Task 3 Step 3)
2. A K=64 run stopped on the cap must not enter the reading: skip `epochs_run < 60` and print that it was skipped. (Task 2 Step 3)
3. A probe arm with fewer than two complete runs prints "no reading" instead of raising. (Task 3 Step 3)
4. The pool helper must take exactly base60, pairlab60, the pair latent (seeds 0-1 plus its float64 seed 2), width and the combined model, at 60 epochs on torch 2.11.0+cu128. It asserts the counts (2, 2, 3, 2, 2). (Task 2 Step 1)
5. The job order must alternate off/on within each seed, so a budget cut drops whole pairs from the end. (Task 3 Step 1)

---

### Task 1: `--flow-T 0` is a true flow-off (characterization test)

**Files:** Test: `tests/test_so3c_models.py`

This guards the ablation's premise; no production code changes. To show that it discriminates, it also asserts the contrast at T = 1.

- [ ] **Step 1:** Add `test_flow_T_zero_switches_the_flow_off`.
  - Build `m0 = _lab_model(pair_lab=True, T=0.0)` and `m1 = _lab_model(pair_lab=True)` (T = 1), with `m1.load_state_dict(m0.state_dict())`, and take `x` from `_lab_jets()`.
  - Assert that adding 1.0 to every `w_head[r].weight` leaves `m0(x)` bit-identical (`torch.equal`) but changes `m1(x)`.
  - Assert that a cross-entropy backward through `m0` gives finite gradients everywhere and exactly zero on `w_head`.
- [ ] **Step 2:** `python -m pytest -q tests/test_so3c_models.py -k flow_T_zero`. Expected: PASS. It is a characterization test; the T = 1 contrast proves it can fail.
- [ ] **Step 3:** Commit it together with Task 2.

### Task 2: the K=64 flow-off kernel (a)

**Files:**
- Modify: `benchmarks/build_notebooks.py` (`K64_DUAL_RUNS`, new constants and helper, `build_k64_dual`, registry).
- Test: `tests/test_build_notebooks.py`.
- Generated: `notebooks/kaggle_k64_pairlab60flowoff_seeds01.ipynb`, `notebooks/kernel-metadata-k64-pairlab60flowoff-seeds01.json`.

**Interfaces:**
- Produces: `FLOW_OFF_RULE = (0.0003, 0.0)`.
- Produces: `K64_DUAL_READING = {"pairlab60flowoff": "pairlab60"}`.
- Produces: `_k64_pooled_sd_all() -> tuple[float, int]`.
- Produces: `build_k64_dual(blob, tag, flags, seeds, epochs=60, max_seconds=39000, reading_ref: str | None = None) -> str`.

- [ ] **Step 1:** Add the failing test `test_k64_flow_off_is_pairlab60_plus_flow_T0_read_against_pairlab60(nb_dir)`. It asserts:
  - `B.main(["--only", "k64_pairlab60flowoff_seeds01"]) == 0`;
  - `_assigned_list(nb, "BASE") == pairlab60_BASE + ["--flow-T", "0"]`;
  - `"TAG, SEEDS, EPOCHS, MAX_SECONDS = 'pairlab60flowoff', [0, 1], 60, 39000"` is in the text;
  - `repr(B.FLOW_OFF_RULE)` and `repr(B._k64_pooled_sd_all())` are in the text, and each pairlab60 AUC repr is too;
  - `sd, df = B._k64_pooled_sd_all()` gives `abs(sd - 0.00019) < 1e-5` and `df == 6`;
  - metadata id is `"nsanya/so3c-k64-pairlab60flowoff-seeds01"` and `kernel_sources == ["nsanya/so3c-data-prep-k-128"]`.
- [ ] **Step 2:** Run it. Expected: FAIL, "unknown notebook name".
- [ ] **Step 3:** Implement.
  - Add the `K64_DUAL_RUNS` entry, the constants, and `_k64_pooled_sd_all`. It reads final-weight AUCs from `results_k64/{base60, pairlab60, pairlatlab60, pairlatlab60fp64, w64s24lab60, pairlatw64lab60fp64}` and pools the pair latent's three seeds as one arm; it asserts torch, epochs and counts, then returns `_pooled_sd(...)`.
  - When `reading_ref` is set, `build_k64_dual` appends one code cell. That cell:
    - asserts `so3c_kwargs["T"] == 0.0` on every arm run;
    - skips runs with `epochs_run < EPOCHS` and prints that it did;
    - computes Δ, the both-above check, the verdict and the 95% interval (scipy `stats.t.ppf`);
    - prints the arm against base60 as context.
  - The registry passes `reading_ref=K64_DUAL_READING.get(tag)`.
- [ ] **Step 4:** Run `python -m benchmarks.build_notebooks --only k64_pairlab60flowoff_seeds01`, then `python -m pytest -q tests`. Expected: all pass.
- [ ] **Step 5:** Run a CPU replay from a copy of `restored_scripts/replay_dual.py` in scratch.
  - Set the cell count to 11.
  - Assert `so3c_kwargs["T"] == 0.0`.
  - Expected: `[replay] OK`, with the reading cell printing a verdict line.
- [ ] **Step 6:** Commit `benchmarks/build_notebooks.py`, both test files and the two generated files.

### Task 3: the probe flow-off queue (c)

**Files:**
- Modify: `benchmarks/build_notebooks.py` (`PROBE_QUEUES`, `PROBE_QUEUE_SUMMARY`, `FLOW_PROBE_RULE`, `_FLOWOFF_SUMMARY`, the `build_probe_queue` summary switch).
- Test: `tests/test_build_notebooks.py`.
- Generated: `notebooks/kaggle_probe_queue_flowoff_pairlab.ipynb`, `notebooks/kernel-metadata-probe-queue-flowoff-pairlab.json`.

**Interfaces:**
- Consumes: `_probe_references_all()` (existing; 7 controls, 7 full `--pair-lab`).
- Produces: `FLOW_PROBE_RULE = (0.00015, 0.05)`.
- Produces: `build_probe_queue(..., summary="flowoff")`.

- [ ] **Step 1:** Add the failing test `test_flow_off_probe_queue_pairs_on_and_off_per_seed(nb_dir)`. It asserts:
  - the notebook builds and its BASE equals the committed probe control's;
  - the jobs are `[(arm, flags, s) for s in (0, 1, 2, 3) for arm, flags in (("pairlab_flowoff", ["--pair-lab", "--flow-T", "0"]), ("pairlab_flowon", ["--pair-lab"]))]`, with budget 2.6;
  - `repr(B.FLOW_PROBE_RULE)` and "the flow pays" are in the text, and "carries the gain" is not;
  - every AUC repr of `_probe_references_all()["pairlab"]` and `["control"]` is in the text;
  - metadata id is `"nsanya/so3c-probe-queue-flowoff-pairlab"`.
- [ ] **Step 2:** Run it. Expected: FAIL, "unknown notebook name".
- [ ] **Step 3:** Implement the queue entry, the constant, and `_FLOWOFF_SUMMARY`. The summary:
  - loads both arms, asserting T is 0.0 on off and absent on on;
  - prints "no reading" if either arm has fewer than two 20-epoch runs;
  - otherwise computes Welch Δ, p, the verdict and the 95% interval;
  - prints context: on against the earlier pair-lab runs, off against the controls.
- [ ] **Step 4:** Run `python -m benchmarks.build_notebooks --only probe_queue_flowoff_pairlab`, then the full suite. Expected: all pass.
- [ ] **Step 5:** Run a CPU replay from a copy of scratch `replay_queue_deltaz.py`, with arms and flags adapted. Expected: `[replay] OK` and a verdict line.
- [ ] **Step 6:** Commit the builder, the test and the two generated files.

### Task 4: pre-register, push, schedule

- [ ] **Step 1:** Check directly before the push:
  - each BASE equals the committed reference plus its flags;
  - the rules in the notebooks equal the spec's;
  - the metadata ids are right;
  - bundles were built after the last code change.
- [ ] **Step 2:** In STATUS, open a new section "GPU window 2026-11-21 → 2026-11-28: does the flow carry anything?" with the runs, both readings and the decision table, copied from the spec. Commit it with the spec and this plan.
- [ ] **Step 3:** Push with `python -m benchmarks.kaggle_client push --metadata notebooks/kernel-metadata-<slug>.json --yes` for both. Expected: `pushed:` with the slug equal to the metadata id.
- [ ] **Step 4:** Create one-shot crons: the probe at push + 2.7 h, and K=64 at push + 10.5 h. Each fetches into `C:\Users\Пользователь\so3c_fetch\`, stores, verifies, reads by the rule and reports. Then update memory.
