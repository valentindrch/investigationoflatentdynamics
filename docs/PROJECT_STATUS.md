# LFADS Generative Dynamics Project

Status as of June 17, 2026.

## Current Research Question

Can a trained LFADS model provide a plausible generative description of neural
population dynamics, and can its learned generator later support controlled,
biologically meaningful perturbation experiments?

The current work treats LFADS as a learned dynamical system, but not as an
identified causal model. Simulated perturbations should therefore initially be
described as model-based perturbation experiments rather than causal
counterfactuals.

## Neural Data

The `mc_maze-20ms-val.h5` dataset contains neural activity recorded during a
delayed reaching task performed by monkeys.

- Full recorded/reconstructed population: 182 neurons
- LFADS encoder input: 137 neurons
- Training trials: 1,721
- Validation trials: 574
- Task conditions: 108
- Bin size: 20 ms
- Reconstruction window: 45 bins, approximately 900 ms

The file groups trials into 108 condition IDs, but it does not store
human-readable semantic labels for those conditions. Current analyses therefore
use the provided condition groupings without assigning specific behavioral
meanings to individual condition IDs.

Important arrays:

| Array | Shape | Meaning |
| --- | --- | --- |
| `valid_encod_data` | `(574, 35, 137)` | Partial spike-count input provided to LFADS |
| `valid_recon_data` | `(574, 45, 182)` | Observed binned spikes used for reconstruction/evaluation |
| `valid_behavior` | `(574, 35, 2)` | Two-dimensional behavioral time series |
| `valid_cond_idx` | `(108,)` | Trial indices belonging to each task condition |

## LFADS Representation

LFADS converts noisy spike counts into a learned latent dynamical
representation:

```text
observed spike counts
    -> encoder
    -> posterior initial condition and inferred inputs
    -> generator GRU
    -> factors
    -> readout
    -> inferred firing rates
```

Relevant saved validation outputs:

| Array | Shape | Meaning |
| --- | --- | --- |
| `valid_gen_init` | `(574, 200)` | Initial generator state |
| `valid_gen_inputs` | `(574, 45, 4)` | Time-varying inputs driving the generator |
| `valid_gen_states` | `(574, 45, 200)` | Generator hidden states |
| `valid_factors` | `(574, 45, 100)` | Lower-dimensional latent trajectories |
| `valid_output_params` | `(574, 45, 182)` | Inferred Poisson firing rates |

## Analysis Stages

### 1. Residual Analysis

Observed spikes were compared with LFADS inferred rates:

```text
raw residual = observed spike count - inferred rate
Pearson residual = raw residual / sqrt(inferred rate)
```

Pearson residuals account for the rate-dependent variance expected under the
Poisson observation model.

Validation results:

- Residual mean: `0.0010`
- Mean absolute Pearson cross-neuron correlation: `0.0051`
- Pearson residual-energy versus speed correlation: `-0.0192`
- Pearson condition permutation test: `p = 0.5465`

Interpretation: after Poisson normalization, no strong temporal, neuronal,
behavioral, or condition-dependent residual structure was detected. This
supports treating the remaining standardized residuals as approximately
unstructured observation noise.

Run:

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\residual_analysis.py --split valid
```

Outputs: `residual_evaluation/valid/`

### 2. Observation-Level Monte Carlo Validation

Artificial spike trains were sampled from fixed LFADS inferred rates:

```text
y_sim ~ Poisson(valid_output_params)
```

This tests the observation model, not latent trajectory uncertainty.

Validation results:

| Statistic | Observed | Monte Carlo |
| --- | ---: | ---: |
| Global mean count | `0.07349` | `0.07245` |
| Mean neuron Fano factor | `1.017` | `1.055` |

Interpretation: LFADS inferred rates combined with Poisson sampling reproduce
the overall spike-count scale and approximately Poisson-like variability.

Run:

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\mc_validation.py --split valid --n-simulations 100
```

Outputs: `mc_validation/valid/`

### 3. Trial-Conditioned Posterior Trajectory Sampling

The trained LFADS model was repeatedly evaluated with posterior sampling
enabled:

```text
observed validation trial
    -> sample latent posterior
    -> run generator
    -> sampled factors, generator states, and firing rates
```

Unlike observation-level Monte Carlo, this samples latent trajectory
uncertainty rather than only spike noise.

Validation results from 20 samples per trial:

- Mean posterior rate standard deviation: `0.00099`
- Mean posterior factor standard deviation: `0.01472`
- Posterior mean rate versus observed-spike correlation: `0.3882`

Interpretation: posterior factor samples form tight trajectory bundles,
suggesting stable latent inference for observed trials.

Run:

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\posterior_trajectory_sampling.py --split valid --n-samples 20
```

Outputs: `posterior_trajectory_samples/valid/`

### 4. Independent Generator Rollout

The LFADS encoder and controller were bypassed. Saved initial generator states
and generator-input sequences were fed directly into the trained generator:

```text
gen_init + gen_inputs
    -> generator GRU
    -> factors
    -> readout
    -> rates
```

Matched replay reproduced saved LFADS outputs almost exactly:

| Output | Correlation |
| --- | ---: |
| Generator states | `0.999999` |
| Factors | `0.999999` |
| Rates | `0.999999` |

Interpretation: the trained LFADS generator can be operated independently and
faithfully. This establishes the technical basis for novel rollouts and later
perturbations.

Run:

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\free_generator_rollout.py --split valid
```

Outputs: `free_generator_rollouts/valid/`

### 5. Structured Monte Carlo Novel Rollouts

Novel trajectories were generated while retaining a trial's initial generator
state and replacing its generator-input sequence. Three pairing strategies were
compared over 20 samples per trial:

- `same_condition`: inputs from another trial in the same task condition
- `nearest_initial`: inputs from a trial with a nearby initial generator state
- `random`: arbitrary inputs, used as a control

Evaluation is leave-one-trial-out: a generated trajectory is never judged
against its own source trial.

| Pairing strategy | On-manifold fraction | Temporal condition preservation |
| --- | ---: | ---: |
| Same condition | `95.3%` | `41.1%` |
| Nearest initial state | `95.0%` | `16.7%` |
| Random control | `28.4%` | `5.4%` |

For context, real unmodified validation trajectories achieve `23.7%`
leave-one-out temporal condition classification under the same simple nearest
condition-mean metric.

Interpretation:

- Structured pairing produces plausible novel trajectories.
- Similar initial states support staying on the learned manifold.
- Generator inputs strongly influence which condition-specific temporal path
  unfolds.
- Same-condition recombination may emphasize shared condition dynamics while
  reducing individual-trial variability.

Run:

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\structured_mc_rollout.py --split valid --n-samples 20
```

Outputs: `structured_mc_rollouts/valid/`

### 6. Time-Resolved Behavior Decoding

Ridge-regression decoders were trained to predict the recorded two-dimensional
behavior from LFADS factors. All decoders were fitted on train trials and
evaluated on held-out validation trials.

Two decoder forms were evaluated:

- `shared`: one factor-to-behavior mapping across all time bins
- `time-specific`: one mapping for each time bin

| Decoder | Held-out global R² |
| --- | ---: |
| Shared decoder | `0.852` |
| Time-specific decoders | `0.923` |

The time-specific decoder reached its highest validation R² of `0.952` at time
bin 15. Across behaviorally active bins 8-34, its mean validation R² was
`0.860`.

Interpretation: LFADS factors contain strong behaviorally relevant information.
Decoding becomes reliable around bins 8-10 and remains strong through most of
the movement period. Exported decoder parameters can be applied without
refitting to future perturbed factor trajectories.

Run:

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\behavior_decoder.py
```

Outputs: `behavior_decoder/`

### 7. Generator-State Perturbations

The first paired model-based intervention experiment was performed on all 574
validation trials. At time bin 15, the LFADS generator state was shifted along
a randomly selected signed direction among the leading 20 empirical
generator-state PCs. Each trial's inferred generator-input sequence was held
fixed, and eight Monte Carlo direction samples were evaluated per dose.

| Dose | Post factor RMSE | Decoded behavior RMSE / baseline SD | Post states on manifold |
| ---: | ---: | ---: | ---: |
| 0.25 SD | `0.0199` | `0.0259` | `99.0%` |
| 0.50 SD | `0.0398` | `0.0519` | `98.7%` |
| 1.00 SD | `0.0796` | `0.1040` | `96.1%` |

Pre-intervention factor RMSE was exactly zero. Neural and decoded behavioral
effects appeared at the intervention bin, partially decayed over time, and
remained detectable at the end of the rollout. Both latent and behavioral
effect magnitudes showed an approximately linear dose response (`r > 0.999`).

Interpretation: the LFADS generator propagates controlled internal-state
changes into coherent neural and decoded behavioral changes while mostly
remaining near its learned state manifold. This supports the use of LFADS for
model-based perturbation analysis, but does not establish that the selected
latent directions correspond to biological intervention variables.

Run:

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\generator_state_perturbation.py
```

Outputs: `generator_state_perturbation/`

### 8. Targeted Decoded-Behavior Perturbations

The shared factor-to-velocity decoder and LFADS factor readout were composed to
derive generator-state directions that selectively increase either decoded
velocity dimension. These directions were projected into the leading 20
empirical generator-state PCs, preserving `59.8%` and `50.5%` of the original
decoder-gradient norms. Positive and negative interventions were compared with
32 equal-dose random directions from the same state subspace.

At all tested doses, both targeted directions exceeded every random-direction
control in their intended decoded effect. At a 0.5-SD dose:

| Target | Post sign-aligned effect | Target / orthogonal effect | Post states on manifold |
| --- | ---: | ---: | ---: |
| Behavior dimension 0 | approximately `49.1` | approximately `3.5` | approximately `98.3%` |
| Behavior dimension 1 | approximately `42.4` | approximately `2.4` | approximately `98.2%` |

Increasing and decreasing interventions produced nearly symmetric,
sign-opposite effects. Effects appeared at the intervention bin, persisted
through the recurrent rollout, and scaled approximately linearly with dose.
At 1 SD, manifold preservation decreased to approximately `88-91%`.

Important caveat: the targeted directions were explicitly optimized from the
behavior decoder, so their strong immediate decoded effects are expected by
construction. The informative dynamical findings are persistence, selectivity,
dose response, and continued manifold proximity. These remain model-based
decoded-behavior predictions rather than identified biological causal effects.

Run:

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\targeted_behavior_perturbation.py --n-null 32
```

Outputs: `targeted_behavior_perturbation/`

### 9. Temporal Sensitivity Of Targeted Interventions

The 0.5-SD targeted generator-state interventions were repeated at time bins
5, 10, 15, 20, 25, and 30.

The largest immediate decoded effects occurred at bin 15:

- behavior dimension 0: approximately `188`
- behavior dimension 1: approximately `156`

Interventions at bin 10 showed the strongest complete five-bin retention:

- behavior dimension 0: approximately `37%`
- behavior dimension 1: approximately `46%`

Later interventions produced smaller immediate effects but became more
behaviorally selective. At bin 25, target-to-orthogonal effect ratios were
approximately `6.0` for dimension 0 and `3.9` for dimension 1. Bin-30
five-step retention was not evaluated because the recorded behavioral window
ends before a complete five-bin horizon.

Across all intervention times, approximately `98-99.5%` of post-intervention
generator states remained within the training-state manifold threshold.

Interpretation: LFADS's responsiveness is time-dependent. The generator is
most immediately sensitive around bin 15, while perturbations around bin 10
are retained most strongly over the following five bins. Later dynamics appear
less responsive but more behaviorally axis-specific.

Trajectory visualizations show that the intervention is applied to the
200-dimensional generator hidden state. Changes subsequently appear in the
100-dimensional factors and decoded velocity trajectories. The perturbation
can look subtle in the first two generic factor PCs because those PCs maximize
overall factor variance rather than perturbation-related variance.

Run:

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\temporal_targeted_perturbation.py
```

Outputs: `temporal_targeted_perturbation/`

### 10. Observed-Analogue Validation

To test whether decoder-targeted interventions reproduce real neural-behavioral
relationships, each perturbed validation trial was paired with five real
training trials selected using observed behavior only. Analogue selection
matched the ten preceding/context bins and the ten-bin model-implied
post-intervention behavioral target. Neural comparison was then performed
independently in whitened train-factor PCA space.

Contrary to the desired validation outcome, the decoder-targeted perturbations
generally moved away from the neural trajectories of their real
behavior-matched analogues:

| Target | Mean neural-distance improvement | Fraction of trials moving closer |
| --- | ---: | ---: |
| Dimension 0 decrease | `-0.0161` | `24.2%` |
| Dimension 0 increase | `-0.0128` | `31.4%` |
| Dimension 1 decrease | `-0.0190` | `20.9%` |
| Dimension 1 increase | `-0.0125` | `29.1%` |

Positive improvement would mean that the perturbed factor trajectory became
closer to the real neural analogues. All four mean improvements were negative
and below 100 random-analogue null distributions. Neural direction alignment
with the real analogue transitions was weak (`0.039-0.085`) and generally
below random-analogue alignment.

This conclusion was robust when neural distance was evaluated using 10, 20, or
50 whitened factor-PC dimensions.

Interpretation: decoder-gradient interventions successfully control decoded
velocity and remain locally on-manifold, but they do not reproduce the full
neural population trajectories associated with naturally occurring matching
behaviors. Thus, decoder consistency and local manifold proximity are not
sufficient to claim observationally realistic neural consequences.

This is an important boundary result. The next intervention direction should
be estimated from observed neural transitions toward behavior-matched
analogues, rather than solely from the behavior decoder gradient.

Run:

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\observed_analogue_validation.py
```

Outputs: `observed_analogue_validation/`

### 11. Local Observed-Analogue Validation

The first observed-analogue analysis used behavior-selected nearest neighbors
and did not support the perturbations: perturbed trajectories generally did not
move closer to a small set of behavior-matched real training trajectories. This
showed that behavior alone is too underdetermined to identify a unique neural
trajectory analogue.

A second analogue analysis therefore used a local, context-conditioned
criterion. For each validation trial, training trials were restricted to the
same predefined task condition and then matched by similar pre-intervention
LFADS factor state. Within this local real-data neighborhood, training trials
with higher versus lower target behavior defined intended and opposite natural
neural-variation directions. The model perturbation was then tested by whether
its high-dimensional factor-space effect vector aligned more strongly with the
intended direction than with the opposite direction.

All four targeted perturbations showed positive local analogue margins:

- Dimension 0 decrease: mean margin `0.148`, `63.1%` of trials positive
- Dimension 0 increase: mean margin `0.177`, `64.8%` of trials positive
- Dimension 1 decrease: mean margin `0.261`, `74.7%` of trials positive
- Dimension 1 increase: mean margin `0.263`, `74.2%` of trials positive

Shuffle-null tests gave `p = 0.001` for all four targets, and sign-flip tests
gave `p < 0.001`. Perturbed trajectories also remained within the same-condition
local 95% density band for `97.0-97.9%` of trials.

Interpretation: the model perturbations are not usually near a single observed
twin trial, but their effect vectors are locally compatible with real
same-context neural variability in the intended behavioral direction. This is a
stronger and more meaningful analogue result than the behavior-only nearest
neighbor test, while still remaining short of causal validation.

Run:

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\observed_analogue_validation_v2.py
```

Outputs: `observed_analogue_validation_v2/`

### 12. Context-Robustness Analysis

The same 0.5-SD targeted generator-state interventions were applied to all 574
validation trials while each trial's inferred generator inputs were preserved.
Robustness was evaluated five bins after interventions at bins 5, 10, 15, 20,
and 25 across all 108 task conditions.

The intended intervention direction was highly robust:

- `98.8-100%` of individual trials retained the intended effect sign.
- `98.1-100%` of condition means retained the intended effect sign.
- Bootstrap confidence intervals for all global five-bin effects remained
  positive.
- Global post-intervention manifold fractions remained `98.1-99.3%`.

However, context strongly modulated effect magnitude. Condition membership
explained approximately `58.7-86.4%` of five-bin effect variability across the
tested targets and intervention times. Every condition-label permutation test
was significant at the resolution of 1,000 permutations (`p < 0.001`).

Thus, the intervention has a stable direction across contexts, but its strength
is strongly context-gated. Conditions largely amplify or suppress the intended
effect rather than reversing it.

Temporal sensitivity was also context-dependent:

- Dimension 0 condition peaks were divided mainly between bins 10 and 15.
- Dimension 1 peaked at bin 10 for `66-74%` of conditions.
- No condition had its largest five-bin propagated effect at bin 5.

Condition-level inference remains descriptive because each condition contains
only 4-7 validation trials. A small number of individual conditions also had
lower manifold fractions despite high global plausibility.

Run:

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\context_robustness_analysis.py
```

Outputs: `context_robustness_analysis/`

### 13. Intervention-Response Map And Movement Context

Each condition was summarized by its five-bin propagated intervention effects
for both decoded behavioral dimensions and intervention times. The resulting
condition-level response signatures were projected into a two-dimensional map
and grouped into six descriptive response regimes for visualization.

The current HDF5 files contain numeric condition membership and recorded
two-dimensional behavior, but no literal target positions or human-readable
reach labels. To make condition context more intuitive, condition-mean velocity
was integrated to obtain relative movement paths and summarized by direction,
displacement, path length, speed, and timing. These summaries are inferred from
recorded behavior and should not be described as recovered target positions.

The descriptive response regimes were significantly associated with recorded
movement:

- Recorded velocity trajectory association: `eta-squared = 0.339`,
  permutation `p < 0.001`
- Compact movement-descriptor association: `eta-squared = 0.287`,
  permutation `p < 0.001`

The response-regime clustering is a visualization aid rather than evidence for
discrete biological categories; its best tested silhouette score was modest
(`0.283`). The stronger result remains continuous context dependence: task
condition robustly modulates intervention magnitude and timing.

The final intervention map summarizes this as an intervention landscape over
movement context. Across the 108 predefined conditions, mean condition-level
effect strength ranged from `31.0` to `47.4`. Peak response timing was
concentrated at two intervention bins:

- `73/108` conditions peaked at bin 10
- `35/108` conditions peaked at bin 15
- no condition peaked at bins 5, 20, or 25

Thus, the strongest real-data story is that LFADS perturbability is both
context-gated and temporally gated: movement context modulates effect magnitude,
while the most sensitive intervention period lies around bins 10-15.

Run:

```powershell
C:\Users\valen\anaconda3\envs\lfads\python.exe lfads_torch\post_run\intervention_response_map.py
```

Outputs: `intervention_response_map/`

## Key Figures

- Residual condition test:
  [`residual_evaluation/valid/pearson_condition_permutation.png`](../residual_evaluation/valid/pearson_condition_permutation.png)
- Observation-level MC trajectories:
  [`mc_validation/valid/rate_basis_trajectory_examples.png`](../mc_validation/valid/rate_basis_trajectory_examples.png)
- Posterior factor trajectory samples:
  [`posterior_trajectory_samples/valid/posterior_factor_samples.png`](../posterior_trajectory_samples/valid/posterior_factor_samples.png)
- Independent generator replay and recombination:
  [`free_generator_rollouts/valid/factor_rollouts.png`](../free_generator_rollouts/valid/factor_rollouts.png)
- Structured MC strategy comparison:
  [`structured_mc_rollouts/valid/strategy_comparison.png`](../structured_mc_rollouts/valid/strategy_comparison.png)
- Time-resolved behavior decoding:
  [`behavior_decoder/time_resolved_r2.png`](../behavior_decoder/time_resolved_r2.png)
- Generator-state perturbation propagation:
  [`generator_state_perturbation/effects_over_time.png`](../generator_state_perturbation/effects_over_time.png)
- Generator-state perturbation dose response:
  [`generator_state_perturbation/dose_response.png`](../generator_state_perturbation/dose_response.png)
- Targeted decoded-behavior effects versus random directions:
  [`targeted_behavior_perturbation/targeted_effects_vs_random_null.png`](../targeted_behavior_perturbation/targeted_effects_vs_random_null.png)
- Targeted dose response and behavioral-axis selectivity:
  [`targeted_behavior_perturbation/targeted_dose_and_selectivity.png`](../targeted_behavior_perturbation/targeted_dose_and_selectivity.png)
- Temporal intervention sensitivity:
  [`temporal_targeted_perturbation/temporal_sensitivity_summary.png`](../temporal_targeted_perturbation/temporal_sensitivity_summary.png)
- Temporal intervention propagation:
  [`temporal_targeted_perturbation/effect_propagation_heatmaps.png`](../temporal_targeted_perturbation/effect_propagation_heatmaps.png)
- Baseline and perturbed trajectory examples:
  [`temporal_targeted_perturbation/trajectory_examples.png`](../temporal_targeted_perturbation/trajectory_examples.png)
- Observed-analogue validation summary:
  [`observed_analogue_validation/analogue_validation_summary.png`](../observed_analogue_validation/analogue_validation_summary.png)
- Observed-analogue examples:
  [`observed_analogue_validation/analogue_examples.png`](../observed_analogue_validation/analogue_examples.png)
- Local observed-analogue summary:
  [`observed_analogue_validation_v2/local_analogue_summary.png`](../observed_analogue_validation_v2/local_analogue_summary.png)
- Local analogue alignment distributions:
  [`observed_analogue_validation_v2/local_alignment_distributions.png`](../observed_analogue_validation_v2/local_alignment_distributions.png)
- Global context robustness:
  [`context_robustness_analysis/global_context_robustness.png`](../context_robustness_analysis/global_context_robustness.png)
- Condition effect heatmaps:
  [`context_robustness_analysis/condition_effect_heatmaps.png`](../context_robustness_analysis/condition_effect_heatmaps.png)
- Condition heterogeneity:
  [`context_robustness_analysis/condition_heterogeneity.png`](../context_robustness_analysis/condition_heterogeneity.png)
- Poster intervention result:
  [`intervention_response_map/poster_key_result.png`](../intervention_response_map/poster_key_result.png)
- Intervention-response map and relative movement paths:
  [`intervention_response_map/poster_response_map.png`](../intervention_response_map/poster_response_map.png)
- Response-regime temporal profiles:
  [`intervention_response_map/poster_regime_profiles.png`](../intervention_response_map/poster_regime_profiles.png)
- Final intervention map:
  [`intervention_response_map/final_intervention_map.png`](../intervention_response_map/final_intervention_map.png)

The concise poster narrative is available in
[`docs/POSTER_REAL_DATA_NARRATIVE.md`](POSTER_REAL_DATA_NARRATIVE.md).

## Key Decisions Made

1. Use LFADS itself as the primary dynamical model before adding another model.
2. Treat `output_params` as inferred Poisson rates and `recon_data` as observed
   binned spikes.
3. Use Pearson residuals when judging unexplained structure.
4. Separate observation-level Monte Carlo from latent posterior sampling.
5. Require matched generator replay before interpreting novel rollouts.
6. Use structured rather than arbitrary latent recombination.
7. Use leave-one-trial-out evaluation to reduce optimistic bias.
8. Avoid causal language until perturbation semantics and assumptions are
   justified.
9. Begin model-based interventions on `gen_state_t`, while holding each trial's
   generator-input sequence fixed.
10. Express intervention magnitudes in empirical generator-state PC standard
    deviations and evaluate multiple doses and random directions.
11. Use decoder-derived state directions as the first interpretable targeted
    interventions, with equal-dose random state-subspace directions as controls.
12. Evaluate targeted interventions across time to distinguish immediate
    sensitivity, effect persistence, and behavioral selectivity.
13. Require observed-analogue validation before interpreting decoder-targeted
    changes as realistic neural-behavioral transitions.
14. Distinguish robustness of intervention direction from context-dependent
    modulation of intervention strength.
15. Use recorded behavior to make numeric task conditions interpretable, while
    clearly labeling integrated velocity paths as inferred movement summaries.
16. Treat response regimes as descriptive visualization aids, not discrete
    biological categories.
17. Replace the brittle behavior-only nearest-neighbor analogue criterion with
    a context- and state-conditioned local alignment criterion.

## Current Limitations

- LFADS is a generative latent dynamical model, not an identified causal model.
- Posterior trajectory samples remain conditioned on observed trials.
- Novel recombination uses empirical latent ingredients; it is not sampling
  freely from a validated prior over complete trials.
- The current manifold metric is based on trajectory centers in factor-PCA
  space and does not fully characterize biological plausibility.
- The temporal condition measure compares against condition-mean trajectories;
  it is useful but is not a trained, cross-validated condition decoder.
- Behavior is decoded from LFADS factors rather than generated by LFADS, so
  decoded behavioral changes are predictions from an observational mapping.
- The current targeted perturbations use decoder-derived state directions,
  which are behaviorally interpretable but are not identified biological
  intervention variables.
- The local observed-analogue metric validates high-dimensional directional
  compatibility with real data, not exact trial reproduction or causal truth.
- Semantic meanings of the 108 condition indices are not stored in the current
  output file, and each condition contains only 4-7 validation trials.

## Decisions Requiring Supervisor Guidance

1. Which biological hypothesis should determine targeted perturbation
   directions and intervention times?
2. Should perturbations target generator states only, or also compare initial
   conditions, generator inputs, factors, and firing rates?
3. What level of causal language is appropriate for model-based perturbation
   results?
4. Which plausibility criteria are required before interpreting novel or
   perturbed trajectories?
5. Which decoded behavioral outcomes are scientifically meaningful beyond
   instantaneous velocity?

## Suggested Next Technical Step

The main real-data perturbation, local analogue, and context-robustness
analyses are complete.
The cleanest remaining answer to how well LFADS learns causal relations is a
synthetic ground-truth benchmark: train LFADS on data generated from a known
dynamical system, apply matched true-system and LFADS interventions, and
measure interventional trajectory error and effect-recovery accuracy.
