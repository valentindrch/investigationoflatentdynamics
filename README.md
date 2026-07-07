# LFADS Latent Dynamics Perturbation Analysis

This repository contains a project-specific analysis built on top of
[`lfads-torch`](https://github.com/arsedler9/lfads-torch). We use LFADS as a
learned dynamical model of motor-cortex population activity, then analyze
whether controlled perturbations to its latent generator state produce reliable,
plausible, and behaviorally interpretable effects.

The central claim is deliberately cautious: LFADS can support controlled
model-based perturbations of learned neural dynamics, but these perturbations
are not treated as proof of biological causality.

## How LFADS Is Used Here

LFADS takes noisy binned spike activity and infers a smooth latent dynamical
representation. In this project, the trained model maps:

```text
spike counts
  -> encoder
  -> posterior initial state and inferred inputs
  -> recurrent generator
  -> latent factors
  -> inferred firing rates
```

The main saved LFADS outputs used by the analysis are:

- `valid_factors`: LFADS latent factors, used for behavior decoding and neural
  trajectory analyses.
- `valid_gen_states`: generator hidden states, used as the intervention target.
- `valid_gen_init`: initial generator states for trial-matched rollouts.
- `valid_gen_inputs`: inferred time-varying inputs, held fixed during
  perturbations.
- `valid_output_params`: inferred firing rates.
- `valid_behavior`: recorded two-dimensional velocity, used only after LFADS
  training.

The key intervention design is:

```text
keep trial context fixed
keep inferred generator inputs fixed
change only generator state at one time bin
roll the generator forward
compare perturbed and matched unperturbed trajectories
```

This lets us ask how the learned LFADS dynamics respond to controlled internal
state changes without claiming that the state dimensions are identified
biological intervention variables.

## Investigation

The post-run code investigates four connected questions:

1. Did LFADS capture meaningful structure in the neural data?
2. Are LFADS factors behaviorally informative even though behavior was not used
   for LFADS training?
3. Do generator-state perturbations produce reliable and selective decoded
   behavioral effects?
4. Are the perturbation effects plausible relative to the empirical neural
   manifold and local same-condition neural variability?

The main result is that decoder-guided generator-state perturbations produced
highly reliable intended effects, remained mostly close to the empirical LFADS
state manifold, and showed strong context and timing dependence across movement
conditions. Local analogue validation further tested whether perturbation
vectors aligned with real same-condition neural variation in the intended
behavioral direction.

## Repository Structure

Project-specific analysis scripts live in:

```text
lfads_torch/post_run/
```

Important scripts include:

- `behavior_decoder.py`: trains linear ridge decoders from LFADS factors to
  recorded 2D velocity.
- `residual_analysis.py`: evaluates raw and Pearson residual structure.
- `mc_validation.py`, `posterior_trajectory_sampling.py`,
  `free_generator_rollout.py`, `structured_mc_rollout.py`: validate observation
  and latent/generator rollouts.
- `generator_state_perturbation.py`: applies untargeted generator-state
  perturbations.
- `targeted_behavior_perturbation.py`: constructs decoder-guided perturbation
  directions.
- `temporal_targeted_perturbation.py`: sweeps perturbation timing.
- `context_robustness_analysis.py`: evaluates condition-level robustness and
  heterogeneity.
- `observed_analogue_validation.py`: behavior-only analogue validation.
- `observed_analogue_validation_v2.py`: local same-condition analogue
  validation.
- `intervention_response_map.py`: builds compact poster-ready intervention
  maps and summary figures.

Project notes and poster narrative are in:

```text
docs/
```

The most useful documents are:

- `docs/PROJECT_STATUS.md`: full analysis history and result summary.
- `docs/PROJECT_HANDOFF.md`: concise handoff with current paths, results, and
  interpretation boundaries.
- `docs/POSTER_REAL_DATA_NARRATIVE.md`: short project narrative for
  presentation use.

Generated figures and result summaries are organized into:

```text
ResidualAnalysis/
MonteCarloAnalysis/
PerturbationAnalysis/
```

Large local artifacts such as raw datasets, LFADS output HDF5 files, model
checkpoints, and full run folders are intentionally excluded from Git.

## Main Figures

The most important figures for the project story are:

- `PerturbationAnalysis/intervention_response_map/poster_key_result.png`
- `PerturbationAnalysis/intervention_response_map/compact_intervention_map.png`
- `PerturbationAnalysis/observed_analogue_validation_v2/local_analogue_margin_only.png`
- `PerturbationAnalysis/behavior_decoder/time_resolved_r2.png`

Together, these show behaviorally informative LFADS factors, reliable
perturbation effects, context-dependent perturbability, and local neural
plausibility.

## Environment

The analysis was run with the copied `lfads` conda environment:

```text
C:\Users\vallo\anaconda3\envs\lfads\python.exe
```

Example command:

```powershell
C:\Users\vallo\anaconda3\envs\lfads\python.exe lfads_torch\post_run\behavior_decoder.py
```

For a clean reproduction on another machine, install `lfads-torch` in editable
mode and provide the required LFADS output files and checkpoint locally.

## Data And Sharing Notes

The repository is intended to share the analysis code, documentation, summary
statistics, and selected figures. It does not include large local data/model
artifacts such as:

- raw or processed `.h5` datasets
- LFADS output `.h5` files
- model checkpoint `.ckpt` files
- full training run folders

These files are ignored to keep the GitHub repository lightweight and to avoid
redistributing data or model artifacts unintentionally.

## Citation

This project uses `lfads-torch`. If you use the LFADS implementation, cite:

> Sedler AR, Pandarinath C. lfads-torch: A modular and extensible
> implementation of latent factor analysis via dynamical systems. arXiv
> preprint arXiv:2309.01230. 2023 Sep 3.
