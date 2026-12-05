# SO3C models

All classes are in [`benchmarks/so3c_models.py`](../../benchmarks/so3c_models.py)
and are built by name through `benchmarks.models.build_model`, which is what
`--models` on the command line resolves to. Parameter counts below were
obtained by instantiating each model.

## Input format

Set models take a `(B, K, 5)` tensor per batch: columns `0:4` are the
constituent 4-momentum $(E,p_x,p_y,p_z)$ and column `4` is a mask (1 for a
real constituent, 0 for padding). `benchmarks.datasets.load_top_tagging_constituents`
produces it: the $K$ leading constituents by $p_T$, zero-padded, divided by one
global scale (the RMS over real training constituents, which keeps
$E^2-\vec p^{\,2}$ up to a constant factor). Each model builds its own lift
internally, so `build_model` passes them no lift or solver arguments; their
capacity knobs arrive through `so3c_kwargs`.

Flat models take `(B, F)` feature vectors (HIGGS, Adult).

## Registry

| `--models` name | Class | Parameters | Flow | Symmetry of the logits |
|---|---|---:|---|---|
| `so3c_invariant_set` | `SO3CInvariantSetClassifier` | 5,122 | none | Lorentz-invariant by construction |
| `so3c_equivariant_set` | `SO3CEquivariantSetClassifier` | 9,056 | `SO3CActivation` per channel | **not invariant** once the connection is non-zero |
| `so3c_covariant_set` | `SO3CCovariantSetClassifier` | 9,078 | one closed-form covariant step | Lorentz-invariant, exactly |
| `so3c_message_set` | `SO3CMessageSetClassifier` | 13,862 | 3 closed-form covariant rounds + scalar channel | Lorentz-invariant, exactly; with `beams`, covariant together with the beams and invariant under rotations about the beam axis |
| `so3c_interaction_set` | `SO3CInteractionSetClassifier` | 5,652 | `SO3CInteraction` ODE | Lorentz-invariant to solver tolerance |
| `so3c_knn_set` | `SO3CMessageSetClassifier` on a sparse graph | 23,485 | 3 covariant rounds over each particle's 16 nearest partners (jet-frame angle) plus the beams, with attention | as `so3c_message_set` with beams |
| `so3c` | `SO3CBottleneck(mode="dynamic")` | $6F+170$ | exact flow on a learned 6-D embedding | no symmetry (learned lift) |
| `so3c_static` | `SO3CBottleneck(mode="static")` | $6F+26$ | same, 6 constant coefficients | no symmetry |
| `so3c_multi` | `MultiChannelSO3C` (4 blocks) | $24F+674$ | 4 parallel bottleneck flows | no symmetry |

$F$ is the number of input features (e.g. 338 / 194 / 1,346 parameters for
the 28 HIGGS features). Three heads used only by
[`run_so3c_boost_ood.py`](../../benchmarks/run_so3c_boost_ood.py) are not in the
registry: `SO3CInvariantsClassifier` (1,218), `SO3CFlowClassifier` (1,952; not
invariant once trained) and `EtaOnlyClassifier` (1,186).

## How invariance was established

"Exactly" means up to floating-point round-off. Freshly built models have a
zero connection, so their flows are the identity and cannot fail an invariance
check; the numbers below were measured in float64 after setting every
connection head to random non-zero values, on random jets transformed by
`so3c.lift.random_lorentz_pair`:

| Model | Relative logit change, boost scale 0.5 | 1.5 |
|---|---:|---:|
| `so3c_invariant_set` | $1.2\times10^{-15}$ | $1.1\times10^{-14}$ |
| `so3c_message_set` | $1.9\times10^{-15}$ | $4.2\times10^{-14}$ |
| `so3c_covariant_set` | $2.4\times10^{-10}$ | $3.3\times10^{-9}$ |
| `so3c_interaction_set` (`rtol=1e-5`) | $5.4\times10^{-7}$ | $4.7\times10^{-7}$ |
| `so3c_equivariant_set` | $6.7\times10^{-2}$ | $3.3\times10^{-1}$ |

With beams the logits are not meant to be invariant under a Lorentz
transformation of the jet alone. For `beams=True, channels=8` with random
weight heads, the largest absolute logit change was $2.2\times10^{-16}$ with the
beams transformed along with the jet and $3.1\times10^{-2}$ with them held
fixed, while a rotation about the beam axis changed nothing
($1.4\times10^{-16}$). All the transformations tried are in
[theory.md §11](theory.md#11-beams-what-symmetry-survives).

The same distinction shows on real data: see the boost-robustness table in
[experiments.md](experiments.md#e-boost-robustness). The mechanism is in
[theory.md §5](theory.md#5-conservation-is-not-equivariance). In the test
suite, `test_trained_regime_invariance`,
`test_covariant_set_is_equivariant_when_excited`,
`test_message_set_is_equivariant_when_excited`,
`test_message_set_neighbour_graph_is_equivariant` and
`test_interaction_set_is_equivariant_when_excited` exercise non-zero
connections; `test_message_set_beams_are_covariant_inputs`,
`test_message_set_bundle_is_exactly_covariant`,
`test_message_set_knn_carries_beams`,
`test_message_set_vector_channel_is_exactly_covariant`,
`test_message_set_pair_latent_symmetries` and
`test_message_set_eq2to2_is_permutation_equivariant` cover the beams and the
switches. `test_set_lorentz_invariance` and `test_classifier_invariance` use
freshly built models, so for the flow models they check the readout only.
`test_message_set_matches_golden` and `test_message_set_matches_reference` hold
the rewritten forward pass of `so3c_message_set` to its earlier implementation
([theory.md §10](theory.md#10-covariant-message-passing-so3c_message_set)).

---

## `so3c_invariant_set`

```
jets ─► z_a = bivec(p_a, P) ─► 5 pooled invariants (simple=True) ─┐
    └──────────────────────────► 7 Minkowski statistics ──────────┴─► MLP 12→64→64→2
```

No flow. Parameters: $832+4{,}160+130=5{,}122$. `regularization_loss()` is 0.
Knob: `hidden` (`--hidden`); `channels`, `act_hidden` and `T` are dropped by
the factory.

Earlier revisions pooled all 11 bivector features (5,506 parameters). The six
removed features are identically zero on the raw lift
([theory.md §9](theory.md#9-lifting-4-momenta-the-bivector-map)); on the
internal protocol AUC was unchanged ($0.9629\pm0.0017$ before,
$0.9631\pm0.0015$ after, 3 seeds). The canonical result for this model in
[experiments.md](experiments.md) was measured with the 5,506-parameter version.

## `so3c_equivariant_set` — not invariant once trained

```
jets ─► z_a ─► z_a^(c) = w_c z_a  (C complex scalars)
      ─► SO3CActivation(dynamic, exact, bilinear bound) on every (c, a)
      ─► per channel: 11 pooled invariants
         + Re/Im of z_tot^(c) · z_tot^(d), c ≤ d
         + 7 Minkowski statistics ─► MLP (11C + C(C+1) + 7 = 71)→64→64→2
```

The connection of `SO3CActivation` is a function of invariants, so it does not
transform with the jet, and the pairwise and cross-channel products the readout
depends on are not invariant once training moves the connection away from zero
([theory.md §5](theory.md#5-conservation-is-not-equivariance)). A model trained
for 8 epochs on 20k jets falls from AUC 0.9424 in the lab frame to
$0.6052\pm0.1954$ at boost scale 2. It remains in the registry because several
recorded results (the canonical 0.9744, the scaling study, the $K$ sweep and
the binned analysis) were measured on it; use `so3c_covariant_set` instead.

Parameters: channel weights 8 + metric MLP 150 + readout 8,898 = 9,056.
Knobs: `channels`, `hidden`, `act_hidden` (metric width), `T` (`--flow-T`).
`regularization_loss()` is the activation's output-layer weight penalty
(`reg_coef=1e-3`).

## `so3c_covariant_set`

```
jets ─► z_a ─► φ(asinh Re/Im of s_aa, s_bb, s_ab) ∈ R^C   (6→act_hidden→C, zero-init)
      ─► a_a^(c) = z_a × (1/n) Σ_b φ_c(a,b) z_b
      ─► z_a^(c) = expm_so3c(a_a^(c), t=−T) z_a          (one group element each)
      ─► same readout as so3c_equivariant_set (71 features at C=4) ─► MLP ─► 2
```

Every channel starts from the same lifted state and differs through its own
weight $\varphi_c$. There is no input bound and no connection normalisation in
this model (unlike `so3c_message_set`). Parameters: $\varphi$ 180 + readout
8,898 = 9,078. Knobs: `channels`, `hidden`, `act_hidden`, `T`.
`regularization_loss()` is $10^{-3}\lVert\varphi_\text{out}\rVert^2$.

## `so3c_message_set`

The covariant step applied for several rounds, with a scalar state per
particle and complex channel mixing
([theory.md §10](theory.md#10-covariant-message-passing-so3c_message_set)).
The readout adds the masked mean and max of the scalar state, so its input is
$11C+C(C+1)+2D+7=87$ features at the defaults. The final flow-on configuration is
`beams=True, channels=8, pair_lab=True, pair_lab_fp64=True`
with both width (`act_hidden=64, msg_dim=24, scalar_dim=24`) and
`pair_latent=8`: 0.98504 over two seeds and 0.98510 for the better one, at
$K=64$, 60 epochs (2026-11-08); its gain over width alone (+0.00016) is
unresolved. Its flow-off ablation reaches 0.98521 over two seeds and 0.98528
for the higher one (2026-12-04), without becoming a newly confirmed architecture. Before it, width alone (0.98488 over two seeds, 0.98539 for their
ensemble) and `pair_latent=8` alone (0.98482 over three seeds, 0.98493 for the
best one) were tied (2026-11-01). Before them, `pair_lab=True` without the pair latent, 60
epochs continued to 120, gave 0.98460 over two seeds and 0.98480 for the better
one. Without `pair_lab`, `beams=True, channels=8`
trained for 60 epochs and continued to 120 (0.98392; [experiments.md, table A](experiments.md#a-canonical-top-tagging)).

| Argument | Default | CLI flag | Meaning |
|---|---|---|---|
| `channels` | 4 | `--channels` | complex channels $C$ |
| `rounds` | 3 | `--rounds` | message-passing rounds $R$ |
| `hidden` | 64 | `--hidden` | readout MLP width |
| `act_hidden` | 16 | `--act-hidden` | width of the tanh edge network, from which the flow weights, the messages and the vector and pair-latent updates are read, and of the scalar node-update MLP |
| `scalar_dim` | 8 | `--scalar-dim` | scalar state width $D$; 0 removes the scalar channel |
| `msg_dim` | 8 | `--msg-dim` | edge message width $M$ |
| `T` | 1.0 | `--flow-T` | flow time |
| `channel_mixing` | `True` | — | per-round complex mixing matrices |
| `neighbors` | `None` | `--neighbors` | $k$ strongest partners by $\lvert\operatorname{Re}z_a\cdot z_b\rvert$, plus the two beam nodes when there are beams; `None` is dense |
| `beams` | `False` | `--beams` | the two beam particles ([theory.md §11](theory.md#11-beams-what-symmetry-survives)) |
| `beam_energy` | 1.0 | `--beam-energy` | energy $E_b$ of each beam, in the normalised input units; needs `--beams` |
| `dropout` | 0.0 | `--dropout` | dropout in the readout MLP |
| `mass_input`, `self_edges`, `relnorm_edge`, `falpha`, `vector_channel`, `pair_latent` | see below | see below | the switches below |

Parameters of the configurations that were run (`neighbors` and `dropout` do
not change the count):

| Configuration | Parameters |
|---|---:|
| defaults ($R=3$, $C=4$, $D=M=8$) | 13,862 |
| `rounds=1` | 11,262 |
| `rounds=6` | 17,762 |
| `scalar_dim=0` | 10,406 |
| `scalar_dim=24, msg_dim=24` | 20,678 |
| `channels=8` | 21,658 |
| `channels=16` | 43,970 |
| `hidden=256` | 92,774 |
| `beams=True` | 15,038 |
| `beams=True, channels=8` (the headline) | 22,834 |
| `beams=True, channels=16` | 45,146 |
| `beams=True, channels=8, rounds=6` | 28,378 |
| `beams=True, channels=8, act_hidden=64, msg_dim=24, scalar_dim=24` (`w64s24`) | 60,834 |
| `beams=True, channels=8, act_hidden=128, msg_dim=32, scalar_dim=32` (`w128s32`) | 120,202 |
| `beams=True, channels=8, pair_lab=True` | 23,026 |
| `beams=True, channels=8, pair_lab=True, pair_latent=8` | 26,738 |
| `beams=True, channels=8, pair_lab=True` + `w64s24` | 61,602 |
| `beams=True, channels=8, pair_lab=True, pair_latent=8` + `w64s24` (the combined model; `pair_lab_fp64` adds none) | 67,874 |

Note that `rounds=1` is not `so3c_covariant_set` plus a scalar channel: this
model also bounds the input lift and the connection, and mixes channels.
`regularization_loss()` is $10^{-3}$ times the squared weights of the flow
weight heads. A dense round costs $O(CK^2)$ per jet. The dense path is
evaluated without building the pairwise edge input; that rewrite computes the
same function and is tested against the earlier implementation
([theory.md §10](theory.md#10-covariant-message-passing-so3c_message_set)).

### Switches screened on the probe protocol

All are off by default, so the defaults reproduce the measured results. Each
was trained on the short probe protocol (`mass_input=False` and
`self_edges=False` only together) and none showed a resolved gain there
([experiments.md, table L](experiments.md#l-switch-screen-and-probe-protocol-noise)).
Only `pair_latent` has since been trained on the full training set, on top of
`pair_lab` ($K=32$ and 64, alone and with width; experiments.md table A).
[theory.md §12](theory.md#12-switches-screened-on-the-probe-protocol) describes
what each computes. Parameter counts are on the headline configuration
(`beams=True, channels=8`, 22,834 parameters).

| Argument | CLI flag | Parameters | Change |
|---|---|---:|---|
| `mass_input=False` | `--no-mass-input` | 22,634 | drops the per-constituent $m^2$, rounding noise on this dataset |
| `self_edges=False` | `--no-self-edges` | 22,834 | removes $a=b$ from the dense graph |
| `relnorm_edge=True` | `--relnorm-edge` | 23,602 | adds $d_{ab}=s_{aa}+s_{bb}-2s_{ab}$ to the edge features |
| `falpha=3` | `--falpha 3` | 24,373 | three learnable compressions of the pair invariants instead of asinh |
| `vector_channel=True` | `--vector-channel` | 23,365 | a covariant 4-vector per node beside the bivector; dense graph only |
| `pair_latent=8` | `--pair-latent 8` | 26,514 | a rank-2 pair state updated by 7 permutation-equivariant maps; dense graph only |
| `vector_channel=True, pair_latent=8`, both fixes | all four flags | 26,861 | the architectural changes and the two fixes together |
| `edge_norm=True` | `--edge-norm` | 22,930 | per-pair LayerNorm over the edge units before their tanh |
| `log_knee=True` | `--log-knee` | 22,841 | $\operatorname{asinh}(e^{\kappa}x)$ with learnable $\kappa$ on the bilinear invariants; not with `falpha` |

GPU time per training step relative to the headline, profiled on a T4 at
$K=64$ in float32 (`results_profile/t4_47ec4ad`, `results_profile/t4_compile_05f18fb`):
1.25× for the vector channel and 1.55× for the pair latent, 1.17× and 1.48×
with `--compile`. For all of them there is also the training wall clock of the
probe-protocol screen (T4, original forward pass, one run each, per-epoch
validation included), here relative to the two fixes, which cost the same per step as the
headline on the CPU: 1.17× for the vector channel, 1.20× for the relative-norm
edge, 1.42× for `falpha=3`, 1.46× for the pair latent and 1.66× for the vector
channel, pair latent and both fixes together. A CPU measurement made before any
GPU run had put `falpha=3` at 3.54×. On the CPU (K=32, batch 256, float32)
`log_knee` costs 1.03× and `edge_norm` 1.06× the headline per step; on the
2026-10-05 T4 screen their sessions took the same time as the control's.

Since 2026-10-05 every result JSON also records `env`: torch and CUDA versions,
Python and the GPU name. Since 2026-10-10 it also records `batch_order`: the
sha256 of epoch 1's permutation and a running hash over all epochs, carried
through checkpoints. Two runs saw the same batch order exactly when these agree,
whatever the architecture. A shared batch order is not a shared trajectory:
same-seed runs in different Kaggle kernels on the T4 with torch 2.11, compiled,
with the same default-path code, do not reproduce each other (epoch-1 losses
4.5e-3 apart at equal fingerprints; final AUC up to 0.00018 apart between two
controls). At the probe protocol that is as far apart as different seeds, so
there same-seed comparisons are read as unpaired. Across torch builds the
batch order was not checked directly, though the long-schedule weight-decay
runs (2.11) tracked their 2.10 counterparts seed by seed; the 2.11 base at the
long schedule did not (`SO3C_STATUS.md`, phase 2).

With `--compile`, the compiled model is checked against eager on the first
training batch before training starts. Since 2026-10-24 the result records
the outcome as `compile_check`: the relative logit and gradient differences
and which model trained. Above 1e-2 in either, the run stops. A logit
difference between 1e-3 and 1e-2 is taken as float32 rounding through badly
conditioned inputs, such as `pair_lab`'s logs of near-collinear pairs, and the
run trains eager (`"eager-fallback"`, about 1.3× slower) instead of stopping.
The largest in the committed results is 3.0e-3, in a one-epoch float32
pair-latent check of the 2026-10-25 float64 screen, which trained eager (1.3e-3
in a 60-epoch run, also eager); with `pair_lab_fp64` the pair-latent runs stay
at or below 1.1e-4.

### Lab-frame features (added and screened 2026-10-10)

Off by default; both need `beams=True`
([theory.md §12](theory.md#12-switches-screened-on-the-probe-protocol)).
Parameter counts are on the headline configuration.

| Argument | CLI flag | Parameters | Change |
|---|---|---:|---|
| `lab_scalars=True` | `--lab-scalars` | 22,890 | ParT's seven particle features in the scalar initialisation |
| `pair_lab=True` | `--pair-lab` | 23,026 | ParT's four interaction features on the edges; since 2026-10-25 also on the sparse graph, gathered per edge |
| both | both flags | 23,082 | |
| `pair_lab=True, pair_lab_set="frame"` | `--pair-lab --pair-lab-set frame` | 22,978 | only ln Δ, ln k_T, ln z (ablation, 2026-10-18) |
| `pair_lab=True, pair_lab_set="mass"` | `--pair-lab --pair-lab-set mass` | 22,882 | only ln m² (ablation, 2026-10-18) |
| `pair_lab=True, pair_lab_set="delta_z"` | `--pair-lab --pair-lab-set delta_z` | 22,930 | only ln Δ, ln z, with no momentum scale (follow-up ablation, 2026-11-08; recovers the gain) |
| `pair_lab=True, pair_lab_fp64=True` | `--pair-lab --pair-lab-fp64` | 23,026 | the four features computed in float64 and cast back (2026-10-25); in float32 ⟨p_a,p_b⟩ cancels for near-collinear pairs and ~0.1% of ln Δ, ln k_T, ln m² values are off by more than 0.1 |

On the CPU (K=32, batch 256, float32) `lab_scalars` costs 0.98×, `pair_lab`
1.50× and both 1.53× the headline per step. On the T4 (probe protocol)
`lab_scalars` took 0.97–0.98× and `pair_lab` 1.04–1.13× the control's training
time. Screened on the probe protocol: `lab_scalars` closed (ΔAUC +0.00004 ±
0.00009), `pair_lab` promoted to the long schedule (+0.00055 ± 0.00009 by seed,
+0.00051 unpaired against the pooled control; `SO3C_STATUS.md`). At the $K=32$
long schedule `pair_lab` gave +0.00064 against the pooled base (two seeds,
Welch t = 6.8) at the control's training time, and at $K=64$ over 60 epochs
+0.00100 against a same-stack control (two seeds each, Welch t = 3.5 on ≈1.7
df, p ≈ 0.1) at 0.98–1.08× its training time.

### `so3c_knn_set` (added 2026-10-25)

The sixth set model: `SO3CMessageSetClassifier` with `neighbors=16`,
`knn_metric="angle"`, `attention=True`, `beams=True`, `channels=8` and
`pair_lab=True`; any of them can be overridden from the CLI. Meant for
$K=128$, where dense rounds cost about 4× $K=64$.

- **Graph.** Each particle's 16 nearest partners by the opening angle in the
  jet rest frame, $1-\cos	heta^*_{ab} = M^2\langle p_a,p_b
angle/(\langle
  p_a,P
angle\langle p_b,P
angle)$ for massless constituents, computed in
  float64. It is a function of Minkowski products only, so the neighbour sets
  are the same in every frame. The two beams are appended to every list, as
  with `--neighbors` before. The existing `--neighbors` ranking
  (`knn_metric="strength"`, the largest $|\mathrm{Re}\,z_a\cdot z_b|$) stays the
  default for `so3c_message_set`.
- **Attention** (`--attention`). Per edge, one logit per flow channel and one
  for the scalar messages, from the invariant edge state; a softmax over each
  node's partners replaces the mean. The logit heads start at zero, so at
  initialisation it is exactly the mean.
- **Pair features on the sparse graph.** `pair_lab`'s four features are
  computed for all pairs once and gathered per edge, in the same column layout
  as the dense path.
- **Checks** (`tests/test_so3c_models.py`). The neighbour sets match an explicit
  boost to each jet's rest frame and do not change under a Lorentz
  transformation of jet and beams. A sparse graph that covers every partner
  reproduces the dense model to 1e-12 (self-edges off), with and without
  attention. The model is exactly covariant with the beams moved along and
  invariant under rotations about the beam axis and under relabelling.
- **Cost.** It is not cheaper than dense $K=64$. On the CPU (batch 64) a step
  costs 1.5 s at $K=128$, against 0.63 s for dense `--pair-lab` at $K=64$ and
  2.0 s at $K=128$. The cost scales with $k$ (1.1 s at $k=8$, 2.2 s at
  $k=32$) on top of per-node work that doubles from $K=64$ to 128. The old P100
  measurement agrees: kNN(16) at $K=128$ was 3.15× faster than dense $K=128$
  but about 1.9× dense $K=64$. On the T4, compiled (2026-10-25,
  `results_profile/t4_knn_e01d7cb`): 1469 s per epoch at $K=128$, 2.92× dense
  `--pair-lab` at $K=64$ (504 s) and 0.76× dense $K=128$ (1927 s); $k=8$ costs
  1104 s and $k=32$ 2196 s. At $K=64$ it costs 631 s (1.25×). Sixty epochs of
  two seeds at $K=128$, $k=16$, take about 27 GPU-h.

## `so3c_interaction_set`

```
jets ─► z_a ─► z_a / (1 + |z_a·z_a|^½) ─► SO3CInteraction (dopri5, rtol 1e-5, atol 1e-7, mask)
      ─► 11 pooled invariants + 7 Minkowski statistics ─► MLP 18→64→64→2
```

The only set model that integrates an ODE. Parameters: interaction MLP 146 +
readout 5,506 = 5,652. Knobs from the CLI: `hidden`, `T`; the interaction
MLP width and solver tolerances are constructor arguments only. On the
canonical protocol it took 4.92 GPU-hours per seed against 0.53 for
`so3c_covariant_set`, for a lower AUC.

## Flat models: `so3c`, `so3c_static`, `so3c_multi`

`SO3CBottleneck` is `Linear(F→6) → SO3CActivation(method="exact", bound_input="none") → Linear(6→2)`;
`MultiChannelSO3C` runs four such blocks in parallel and concatenates their
24 outputs before `Linear(24→2)`. The flow acts on a learned embedding, so
these models have no Lorentz symmetry: they test the flow as an activation
function. The closed-form flow is a bounded group element for any input, so
neither input bounding nor a norm cap is used on this path. `build_model`
forwards `so3c_kwargs` (for example `T`, `hidden_metric`, `bound_input`) to
`SO3CBottleneck` but not to `MultiChannelSO3C`, and it does not forward the
harness `T`. These names reject `representation="constituents"`.

## Synthetic-task heads

Used by [`run_so3c_boost_ood.py`](../../benchmarks/run_so3c_boost_ood.py) on
$(B,6)$ inputs $(\operatorname{Re}z,\operatorname{Im}z)$:

| Model name | Class | Pipeline | Invariant |
|---|---|---|---|
| `so3c_invariants` | `SO3CInvariantsClassifier` | $\operatorname{asinh}(\operatorname{Re}z\cdot z,\operatorname{Im}z\cdot z)$ → MLP 2→32→32→2 | yes |
| `eta_only` | `EtaOnlyClassifier` | $\operatorname{asinh}\operatorname{Re}z\cdot z$ → MLP 1→32→32→2 | yes, and blind to $\operatorname{Im}z\cdot z$ |
| `so3c_flow` | `SO3CFlowClassifier` | $z_c=w_cz$ ($C=4$) → shared `SO3CActivation` → Re/Im of $z_c(T)\cdot z_d(T)$, $c\le d$ (20) → MLP 20→32→32→2 | only while the connection is zero |

## Parameter-matched generic baseline

`--models relu_mlp,gelu_mlp --natural-hidden 1293` builds the Deep Sets model
`Linear(4→1293) → activation per constituent → masked mean → Linear(1293→2)`:
9,053 parameters, matched to the 9,056-parameter set models, with no Lorentz
structure. It is the "same capacity, no geometry" control.
