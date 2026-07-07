# LFADS Project Handoff

Use this note to continue the project in a fresh Codex chat opened from:

`C:\Users\vallo\Documents\MEiCogSci\S26\IntoResearch\roulettewithvallo\lfads-torch`

The previous chat workspace pointed to `C:\Users\valen\...`, which caused inline plot/file access problems after Windows was reinstalled. Future work should use the `vallo` path.

## Project Goal

We used LFADS on motor-cortex neural population data from a delayed reaching task. The goal was not to claim that LFADS is an identified causal model, but to test whether its learned latent dynamics can support controlled, behaviorally interpretable model-based perturbations.

Preferred phrasing:

> LFADS learned a behaviorally informative latent dynamical representation whose controlled generator-state perturbations produced reliable, plausible, context-dependent effects.

Avoid overclaiming:

> LFADS proves biological causality.

## Data

Dataset:

`datasets/mc_maze-20ms-val.h5`

Important facts:

- 182 recorded/reconstructed neurons
- 137 LFADS encoder-input neurons
- 1,721 train trials
- 574 validation trials
- 108 predefined task conditions
- 20 ms bins
- 45-bin neural reconstruction window
- 35-bin behavior window
- behavior is 2D velocity

Condition labels are numeric condition IDs from the dataset. Literal target-position or reach-label metadata was not available locally. Movement-context plots therefore use relative movement trajectories inferred by integrating condition-mean recorded velocity.

## LFADS Outputs

Main model output file:

`lfads_output/mc_maze-20ms-val.h5`

Key arrays:

- `valid_factors`: `(574, 45, 100)`
- `valid_gen_states`: `(574, 45, 200)`
- `valid_gen_init`: `(574, 200)`
- `valid_gen_inputs`: `(574, 45, 4)`
- `valid_output_params`: `(574, 45, 182)` inferred firing rates
- `valid_behavior`: `(574, 35, 2)` recorded velocity

Checkpoint:

`runs/lfads-torch-example/nlb_mc_maze/260504_exampleSingle/lightning_checkpoints/496-2982.ckpt`

## Environment Status After Windows Reinstall

Use Python:

`C:\Users\vallo\anaconda3\envs\lfads\python.exe`

Post-reinstall repairs already done:

- fixed broken `setuptools` in copied conda environment
- reinstalled `lfads_torch` in editable mode from the new `vallo` path
- verified `pytorch_lightning`, HDF5 loading, behavior decoder, residual analysis, intervention map, and local analogue v2

Representative successful commands:

```powershell
C:\Users\vallo\anaconda3\envs\lfads\python.exe lfads_torch\post_run\behavior_decoder.py
C:\Users\vallo\anaconda3\envs\lfads\python.exe lfads_torch\post_run\residual_analysis.py --split valid
C:\Users\vallo\anaconda3\envs\lfads\python.exe lfads_torch\post_run\intervention_response_map.py
C:\Users\vallo\anaconda3\envs\lfads\python.exe lfads_torch\post_run\observed_analogue_validation_v2.py
```

## Main Analysis Results

### Residual Analysis

Script:

`lfads_torch/post_run/residual_analysis.py`

Output:

`residual_evaluation/valid/`

Key results:

- residual mean: `0.0010`
- mean absolute Pearson cross-neuron correlation: `0.0051`
- Pearson residual-energy versus speed correlation: `-0.0192`
- Pearson condition permutation test: `p = 0.5465`
- RMSE: `0.2608`
- MAE: `0.1156`
- rate/spike correlation: `0.3882`

Interpretation:

LFADS did not leave strong structured residuals. Pearson residuals were approximately unstructured across neurons, behavior, and condition.

Poster-safe sentence:

> Pearson residuals showed little remaining structure after LFADS inference: cross-neuron correlations were near zero (`mean |r| = 0.0051`), residual energy was not meaningfully related to speed (`r = -0.0192`), and condition structure was not significant (`p = 0.5465`).

### Monte Carlo / Trajectory Validation

Relevant scripts:

- `lfads_torch/post_run/mc_validation.py`
- `lfads_torch/post_run/posterior_trajectory_sampling.py`
- `lfads_torch/post_run/free_generator_rollout.py`
- `lfads_torch/post_run/structured_mc_rollout.py`

Interpretation:

Monte Carlo simulations from LFADS-inferred firing rates and latent trajectories reproduced the broad structure of observed neural dynamics. This supports LFADS as a plausible generative model before applying perturbations, but it is a bridge result, not the central contribution.

Poster-safe sentence:

> Monte Carlo simulations from LFADS-inferred firing rates and latent trajectories reproduced the broad structure of observed neural dynamics, supporting LFADS as a plausible generative model before perturbation analysis.

### Behavior Decoder

Script:

`lfads_torch/post_run/behavior_decoder.py`

Output:

`behavior_decoder/`

Key results:

- LFADS was not trained on behavior
- shared decoder held-out R2: `0.852`
- time-specific decoder held-out R2: `0.923`
- best time-specific R2: `0.952` at bin 15

Interpretation:

LFADS factors contain strong behaviorally relevant information even though behavior was only used after training.

Useful figure:

`behavior_decoder/time_resolved_r2.png`

### Perturbation Setup

Main idea:

We perturbed the LFADS generator hidden state at a chosen time bin. We kept each trial's original context fixed: same initial/history, same predefined condition, and same inferred generator-input sequence. Only the internal generator state was changed.

Perturbation target:

- generator state, `gen_state_t`
- not raw spikes
- not firing rates directly
- not behavior directly

Behavior-guided directions:

A post-hoc behavior decoder was used to find directions in LFADS state space expected to increase or decrease one decoded movement dimension.

Short methods wording:

> We applied small, controlled perturbations to the LFADS generator state while keeping each trial's original context and inferred inputs fixed. Perturbation directions were chosen using a behavior decoder, allowing us to increase or decrease one decoded movement dimension. We then compared perturbed and matched unperturbed rollouts across latent trajectories, inferred firing rates, decoded behavior, task conditions, and manifold plausibility.

### Real-Data Intervention Result

Output:

`intervention_response_map/poster_key_result.png`

Key results:

- intended effect direction preserved in at least `98.8%` of trials
- intended effect direction preserved in at least `98.1%` of condition means
- condition explained `58.7-86.4%` of effect-strength variability
- perturbed states remained `98.1-99.3%` on the empirical manifold

Interpretation:

The perturbation direction was highly reliable, but effect strength was strongly context-gated by task condition.

Suggested caption:

> Generator-state perturbations produced reliable, plausible effects across validation trials. The intended effect direction was preserved in nearly all trials and condition means, while task condition explained a large proportion of effect-strength variability. Most perturbed states remained close to the empirical LFADS state manifold, suggesting that the interventions stayed within the learned neural dynamics.

### Local Analogue Validation V2

Script:

`lfads_torch/post_run/observed_analogue_validation_v2.py`

Output:

`observed_analogue_validation_v2/`

Important figures:

- `observed_analogue_validation_v2/local_analogue_margin_only.png`
- `observed_analogue_validation_v2/local_analogue_summary.png`

Concept:

The first behavior-only analogue test was too strict and did not work well. The better v2 test asks whether perturbations point in directions supported by real same-condition neural variability.

Procedure:

For each validation trial:

1. restrict training analogues to the same predefined condition
2. match trials with similar pre-intervention LFADS factor state
3. define real-data directions associated with intended versus opposite behavioral change
4. test whether the perturbation vector aligns more with the intended direction

Key results:

- dim 1 decrease margin: `0.148`
- dim 1 increase margin: `0.177`
- dim 2 decrease margin: `0.261`
- dim 2 increase margin: `0.263`
- shuffle-null tests: `p = 0.001` for all four
- sign-flip tests: `p < 0.001`
- perturbed trajectories stayed within same-condition local 95% density for `97.0-97.9%` of trials

Interpretation:

Perturbations do not reproduce exact real trials, but their high-dimensional effect vectors are locally compatible with real same-context neural variability in the intended behavioral direction.

Suggested caption for `local_analogue_margin_only.png`:

> Local analogue validation showed that LFADS perturbations aligned more strongly with real same-condition neural variation in the intended behavioral direction than with variation in the opposite direction. Positive values indicate that the perturbation followed the intended local neural-behavioral direction.

### Intervention Map

Script:

`lfads_torch/post_run/intervention_response_map.py`

Outputs:

- `intervention_response_map/compact_intervention_map.png`
- `intervention_response_map/final_intervention_map.png`
- `intervention_response_map/poster_key_result.png`
- `intervention_response_map/condition_intervention_features.csv`

Best poster figure:

`intervention_response_map/compact_intervention_map.png`

Why include it:

It shows the most project-specific result: LFADS perturbability is structured by movement context and timing.

Meaning of compact intervention map:

Left panel:

- grey lines are relative movement trajectories from recorded behavior, not latent trajectories
- each dot is one predefined condition, placed at the endpoint of its average relative movement path
- dot color is average perturbation effect strength for that condition

Right panel:

- x-axis: intervention time bin
- y-axis: average effect strength
- two lines: the two decoded behavioral dimensions
- strongest average effects are around bins 10-15

Key numbers:

- mean condition-level effect strength range: `31.0-47.4`
- `73/108` conditions peaked at bin 10
- `35/108` conditions peaked at bin 15
- no condition peaked at bins 5, 20, or 25

Suggested caption:

> LFADS perturbation effects depended on both movement context and intervention timing. Left: each point represents one predefined task condition, positioned by its relative movement trajectory; color indicates average perturbation effect strength. Right: average perturbation effects across conditions were strongest around bins 10-15, suggesting a temporally sensitive window during early movement-related dynamics.

## Poster Figure Priority

If space is limited, use these three:

1. `intervention_response_map/poster_key_result.png`
2. `intervention_response_map/compact_intervention_map.png`
3. `observed_analogue_validation_v2/local_analogue_margin_only.png`

Optional support figure:

4. `behavior_decoder/time_resolved_r2.png`

## Final Results Narrative

A concise poster-ready version:

> LFADS captured meaningful neural population dynamics: residual activity was largely unstructured after model inference, and LFADS latent factors strongly predicted held-out behavior (`R2 = 0.923`) despite behavior not being used during training. Monte Carlo trajectory simulations reproduced the broad structure of observed neural dynamics, validating the model's inferred dynamics.
>
> Controlled generator-state perturbations produced reliable, plausible effects. The intended perturbation direction was preserved in at least `98.8%` of trials and `98.1%` of condition means, while task condition explained `58.7-86.4%` of effect-strength variability. Most perturbed states remained close to the empirical LFADS manifold.
>
> Local analogue validation showed that perturbations aligned more strongly with real same-condition neural variation in the intended behavioral direction than with the opposite direction. Finally, the intervention map showed that perturbation effects depended on both movement context and timing, with strongest average effects around bins 10-15.

## Discussion Points

- LFADS captured meaningful structure in motor-cortex population activity: residuals were largely unstructured, trajectories were plausible, and latent factors predicted held-out behavior.
- Controlled perturbations of the LFADS generator state produced reliable, interpretable effects while remaining close to the empirical neural manifold.
- Perturbation effects were not uniform: task condition shaped effect magnitude, and the system was most sensitive around bins 10-15.
- Local analogue validation suggests perturbations were not arbitrary model artifacts, because they aligned with real same-condition neural variation in the intended behavioral direction.
- LFADS is not an identified causal model. The results support model-based perturbability of learned neural dynamics, not direct biological causality.
- Future work should test these perturbations in synthetic systems with known causal structure, compare different LFADS intervention targets, and connect perturbations more directly to behavioral outcomes.

## Causal-Language Boundary

Safe claim:

> LFADS supports controlled model-based perturbations whose effects are reliable, plausible, behaviorally interpretable, and strongly context-dependent.

Ambitious but still careful claim:

> LFADS may approximate biologically meaningful neural-state interventions when perturbations remain on-manifold and align with real same-context neural variability.

Avoid:

> LFADS learned the true biological causal system.

## Current Important Scripts

- `lfads_torch/post_run/residual_analysis.py`
- `lfads_torch/post_run/mc_validation.py`
- `lfads_torch/post_run/behavior_decoder.py`
- `lfads_torch/post_run/generator_state_perturbation.py`
- `lfads_torch/post_run/targeted_behavior_perturbation.py`
- `lfads_torch/post_run/temporal_targeted_perturbation.py`
- `lfads_torch/post_run/observed_analogue_validation_v2.py`
- `lfads_torch/post_run/intervention_response_map.py`

## Useful One-Line Explanations

LFADS pipeline:

> LFADS takes noisy binned spike activity, infers latent initial states and time-varying inputs, runs them through a recurrent generator, and maps the resulting latent trajectories to smooth firing rates for each neuron.

Context fixed:

> We changed only the LFADS internal state at one time point; the trial's history, condition, and inferred input sequence stayed the same.

Intervention map:

> The intervention map shows that the same perturbation has different strength across movement contexts and is strongest when applied around bins 10-15.

Local analogue validation:

> Perturbations were compared against real same-condition neural variability; positive margins mean they pointed more toward the intended real-data direction than the opposite direction.
