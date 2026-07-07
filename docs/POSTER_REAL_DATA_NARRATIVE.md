# Real-Data Results Narrative

## Poster-Ready Research Question

Does LFADS learn a plausible, behaviorally informative dynamical representation
of motor-cortex population activity that supports controlled model-based
interventions?

## Data And Model

LFADS was trained on binned activity from 182 recorded neurons during a delayed
reaching task. It inferred smooth firing rates and latent dynamical
trajectories from noisy spike counts. The model was not trained on behavior;
recorded two-dimensional velocity was used only in post-run analyses.

## Results

LFADS captured the dominant structure in the observed neural activity.
Poisson-normalized residuals contained little remaining temporal, neuronal,
behavioral, or condition structure. A behavior decoder trained after LFADS
training predicted held-out velocity from LFADS factors with an overall
time-specific R-squared of `0.923`, showing that the learned latent dynamics
retain substantial movement-related information.

Controlled interventions were then applied to the LFADS generator hidden state
while preserving each trial's original inferred inputs. Across all 574
validation trials and 108 task conditions, the intended behavioral effect
direction remained consistent in at least `98.8%` of trials and `98.1%` of
condition means. Between `98.1%` and `99.3%` of perturbed states remained on
the empirical state manifold.

Intervention magnitude was strongly context-dependent: task condition explained
`58.7-86.4%` of effect-strength variability across intervention targets and
times, with all condition-label permutation tests yielding `p < 0.001`.
Descriptive intervention-response regimes were significantly associated with
recorded movement trajectories (`eta-squared = 0.339`, permutation
`p < 0.001`) and compact movement descriptors (`eta-squared = 0.287`,
permutation `p < 0.001`).

The final intervention map showed that perturbability was temporally gated:
`73/108` conditions had their strongest response at bin 10 and `35/108` at bin
15, with no condition peaking at bins 5, 20, or 25. Mean condition-level effect
strength ranged from `31.0` to `47.4`, indicating that movement context changed
how strongly the same perturbation propagated through the learned dynamics.

A stricter behavior-only analogue test did not show that perturbed trajectories
approached individual real twin trials. A local analogue analysis gave a more
meaningful result: within same-condition, pre-state-matched real neighborhoods,
perturbation vectors aligned more with naturally observed neural variation in
the intended behavioral direction than with the opposite direction. The mean
alignment margin was positive for all four targeted perturbations (`0.148` to
`0.263`), with shuffle-null `p = 0.001`.

## Main Interpretation

LFADS learned a behaviorally informative nonlinear dynamical representation
whose response to controlled internal-state perturbations is directionally
reliable but strongly gated by the ongoing movement context. These results
support LFADS as a useful model for studying model-based neural perturbations,
but they do not establish that its latent variables or interventions are
biological causes.

## Important Limitations

- LFADS is a learned generative dynamical model, not an identified causal model.
- Behavioral changes are decoded predictions, because behavior is not generated
  directly by LFADS.
- The response regimes are descriptive summaries with modest cluster separation,
  not established biological categories.
- The local analogue result supports directional compatibility with real neural
  variation, not exact reproduction of real trials.
- Literal target-position and reach-label metadata are absent from the current
  files. Relative movement paths were inferred by integrating recorded velocity.
- Each condition contains only 4-7 validation trials.

## Recommended Poster Figures

1. `intervention_response_map/poster_key_result.png`
   Headline result: reliable direction, context-dependent magnitude, and
   manifold plausibility.
2. `intervention_response_map/poster_response_map.png`
   Links condition-level intervention-response patterns to recorded movement.
3. `intervention_response_map/final_intervention_map.png`
   Shows where interventions are strongest and when they peak across movement
   contexts.
4. `behavior_decoder/time_resolved_r2.png`
   Shows that LFADS factors predict held-out behavior despite behavior not being
   used during LFADS training.
5. `residual_evaluation/valid/pearson_condition_permutation.png`
   Supports the claim that major condition structure is not left in the
   standardized residuals.
6. `temporal_targeted_perturbation/trajectory_examples.png`
   Provides an intuitive example of how a perturbation changes a trajectory
   through time.
7. `observed_analogue_validation_v2/local_analogue_summary.png`
   Shows that perturbation directions align with local real-data variation in
   the intended behavioral direction.

## Short Poster Conclusion

LFADS captured a behaviorally informative dynamical representation of
motor-cortex activity. Model-based generator-state interventions produced
reliable, plausible effects whose magnitude and timing depended strongly on the
ongoing movement context. Local real-data analogue tests further suggested that
these effects are directionally compatible with naturally observed neural
variation. This establishes a real-data foundation for future causal
benchmarking and biologically grounded perturbation hypotheses.
