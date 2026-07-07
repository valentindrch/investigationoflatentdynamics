# Post-Run Analysis Guide

Run commands from the `lfads-torch` repository root using the `lfads` conda
environment:

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe <script> <arguments>
```

The full scientific narrative and current results are documented in
[`docs/PROJECT_STATUS.md`](../../docs/PROJECT_STATUS.md).

## Required Inputs

```text
datasets/mc_maze-20ms-val.h5
lfads_output/mc_maze-20ms-val.h5
runs/lfads-torch-example/nlb_mc_maze/260504_exampleSingle/lightning_checkpoints/496-2982.ckpt
```

## Analysis Order

### Residual Diagnostics

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\residual_analysis.py --split valid
```

Tests whether raw and Pearson residuals retain temporal, neuronal, behavioral,
or condition structure.

Output: `residual_evaluation/valid/`

### Poisson Monte Carlo Validation

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\mc_validation.py --split valid --n-simulations 100
```

Samples spike counts from fixed inferred LFADS rates and compares them with
observed spikes.

Output: `mc_validation/valid/`

### Posterior Trajectory Sampling

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\posterior_trajectory_sampling.py --split valid --n-samples 20
```

Keeps individual LFADS posterior samples instead of averaging them. This can
produce a large HDF5 file.

Output: `posterior_trajectory_samples/valid/`

### Independent Generator Replay And Novel Recombination

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\free_generator_rollout.py --split valid
```

Verifies manual generator replay and compares it with arbitrary initial-state
and input-sequence recombination.

Output: `free_generator_rollouts/valid/`

### Structured Monte Carlo Rollouts

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\structured_mc_rollout.py --split valid --n-samples 20
```

Compares same-condition, nearby-initial-state, and random generator-input
pairing strategies using leave-one-trial-out evaluation.

Output: `structured_mc_rollouts/valid/`

### Time-Resolved Behavior Decoder

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\behavior_decoder.py
```

Fits shared and time-specific ridge decoders from LFADS factors to the recorded
two-dimensional behavior using train trials, then evaluates them on held-out
validation trials. The exported decoder parameters can later be applied to
perturbed trajectories.

Output: `behavior_decoder/`

### Generator-State Perturbation Monte Carlo

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\generator_state_perturbation.py
```

At time bin 15, adds random signed perturbations along leading empirical
generator-state PC directions while preserving each trial's original generator
inputs. Compares paired baseline and perturbed rollouts across several doses,
including latent, firing-rate, decoded-behavior, recovery, dose-response, and
state-manifold diagnostics.

Output: `generator_state_perturbation/`

### Targeted Decoded-Behavior Perturbations

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\targeted_behavior_perturbation.py --n-null 32
```

Constructs generator-state directions that increase each decoded velocity
dimension, projects them into the leading empirical state-PC subspace, and
compares paired interventions against equal-dose random-direction controls.

Because the directions are derived from the decoder, their immediate decoded
effect is expected by construction. The primary dynamical outcomes are effect
persistence, behavioral-axis selectivity, dose response, and manifold
plausibility.

Output: `targeted_behavior_perturbation/`

### Temporal Sensitivity Of Targeted Perturbations

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\temporal_targeted_perturbation.py
```

Applies 0.5-SD decoder-derived generator-state interventions at several time
bins. Measures immediate responsiveness, five-bin persistence, behavioral-axis
selectivity, and manifold plausibility. Also visualizes matched baseline and
perturbed factor and decoded-behavior trajectories.

Output: `temporal_targeted_perturbation/`

### Observed-Analogue Validation

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\observed_analogue_validation.py
```

Selects real training trials using observed behavior only, including matched
pre-intervention context and the model-implied post-intervention behavioral
target. It then independently tests whether perturbed validation factor
trajectories move closer to those real neural analogues than matched baseline
trajectories do.

Output: `observed_analogue_validation/`

### Local Observed-Analogue Validation

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\observed_analogue_validation_v2.py
```

Tests a less brittle real-data analogue question. For each validation trial,
same-condition training trials with similar pre-intervention LFADS factor state
define local real-data variation. The analysis then asks whether the
generator-state perturbation aligns more with naturally observed neural
variation in the intended behavioral direction than with variation in the
opposite direction.

Output: `observed_analogue_validation_v2/`

### Context-Robustness Analysis

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\context_robustness_analysis.py
```

Applies the same 0.5-SD targeted generator-state interventions across all 574
validation trials and 108 conditions while preserving each trial's inferred
generator inputs. Quantifies five-bin propagated effects, trial- and
condition-level sign consistency, bootstrap confidence intervals,
condition-dependent heterogeneity, temporal peak sensitivity, selectivity, and
manifold plausibility.

Output: `context_robustness_analysis/`

### Intervention-Response Map And Poster Figures

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\intervention_response_map.py
```

Summarizes each condition by its targeted-intervention response across time,
constructs descriptive response regimes, and relates them to movement
trajectories inferred from the recorded two-dimensional velocity. It also
exports concise poster-ready result figures, a final intervention landscape,
and condition-level CSV tables.

The available HDF5 files do not contain literal target-position or reach-label
metadata. The plotted relative movement paths are therefore inferred by
integrating condition-mean recorded velocity.

Output: `intervention_response_map/`

## Main Output Files

Each output directory contains:

- `summary.json`: machine-readable numerical results
- `.png` figures: visual diagnostics
- optional `.h5` or `.npz` files: generated arrays for further analysis

Large generated HDF5 files should only be retained when their individual
samples are needed for follow-up analysis.

## Interpretation Rules

- Poisson MC validates the observation model, not free latent dynamics.
- Posterior samples are new plausible trajectories conditioned on observed
  trials.
- Generator recombination produces model-based novel trajectories, not causal
  counterfactuals.
- On-manifold trajectories are plausible relative to the learned/data
  distribution, not necessarily biologically realizable.
- Perturbation experiments should always compare against a matched unperturbed
  rollout from the same initial state.
- Generator-state interventions test LFADS's learned dynamics under controlled
  internal state changes; they are not automatically biological interventions.
