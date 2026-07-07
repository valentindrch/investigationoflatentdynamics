"""Context- and state-conditioned analogue validation for LFADS perturbations.

The first observed-analogue analysis searched for real trials with similar
behavioral targets and asked whether perturbed trajectories moved toward those
trials. That is a stringent nearest-neighbor test, but behavior alone does not
identify a unique neural trajectory.

This version asks a more local question: within the same predefined task
condition and among training trials with similar pre-intervention LFADS state,
does the perturbation vector align with naturally observed neural variation in
the intended behavioral direction more than with variation in the opposite
direction?
"""

from argparse import ArgumentParser
from pathlib import Path
import json

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from lfads_torch.post_run.generator_state_perturbation import (
    decode_behavior,
    load_lfads_outputs,
    load_model,
    load_shared_decoder,
    rollout,
)
from lfads_torch.post_run.targeted_behavior_perturbation import (
    behavior_state_directions,
    empirical_direction_scale,
)


DIMENSION_NAMES = ("behavior_dim_0", "behavior_dim_1")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")


def load_observed_metadata(h5_path):
    with h5py.File(h5_path, "r") as h5file:
        output = {}
        for split in ("train", "valid"):
            behavior = h5file[f"{split}_behavior"][()].astype(np.float32)
            labels = np.full(len(behavior), -1, dtype=np.int32)
            for condition, indices in enumerate(h5file[f"{split}_cond_idx"][()]):
                labels[np.asarray(indices, dtype=int)] = condition
            output[split] = {"behavior": behavior, "labels": labels}
    return output


def generate_perturbed(
    model, valid, direction, scale, dose, intervention_bin, device, batch_size
):
    deltas = np.tile(
        (dose * scale * direction).astype(np.float32),
        (len(valid["gen_init"]), 1),
    )
    return rollout(
        model,
        valid["gen_init"],
        valid["gen_inputs"],
        device,
        batch_size,
        intervention_bin=intervention_bin,
        deltas=deltas,
    )


def flattened_window(values, window):
    return values[:, window].reshape(len(values), -1)


def fit_feature_spaces(train_factors, baseline_factors, perturbed_by_target, pre_window, post_window, n_components):
    pre_scaler = StandardScaler().fit(flattened_window(train_factors, pre_window))
    train_pre = pre_scaler.transform(flattened_window(train_factors, pre_window))
    baseline_pre = pre_scaler.transform(flattened_window(baseline_factors, pre_window))

    factor_pca = PCA(
        n_components=n_components,
        whiten=True,
        svd_solver="randomized",
        random_state=0,
    ).fit(train_factors.reshape(-1, train_factors.shape[-1]))

    def post_features(values):
        projected = factor_pca.transform(values[:, post_window].reshape(-1, values.shape[-1]))
        return projected.reshape(len(values), -1)

    train_post = post_features(train_factors)
    baseline_post = post_features(baseline_factors)
    perturbed_post = {
        key: post_features(values) for key, values in perturbed_by_target.items()
    }
    return train_pre, baseline_pre, train_post, baseline_post, perturbed_post, factor_pca


def row_cosine(a, b):
    return np.sum(a * b, axis=1) / (
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8
    )


def bootstrap_ci(values, rng, n_bootstrap=2000):
    samples = rng.choice(values, size=(n_bootstrap, len(values)), replace=True).mean(axis=1)
    return [float(value) for value in np.percentile(samples, (2.5, 97.5))]


def sign_flip_p(values):
    observed = abs(np.mean(values))
    centered = values - np.mean(values)
    rng = np.random.default_rng(0)
    null = []
    for _ in range(5000):
        signs = rng.choice((-1, 1), size=len(centered))
        null.append(abs(np.mean(centered * signs)))
    null = np.asarray(null)
    return float((1 + np.sum(null >= observed)) / (len(null) + 1))


def condition_density_percentiles(train_post, train_labels, query_post, query_labels):
    percentiles = np.zeros(len(query_post), dtype=np.float32)
    nearest_distances = np.zeros(len(query_post), dtype=np.float32)
    for condition in np.unique(train_labels):
        train_idx = np.flatnonzero(train_labels == condition)
        query_idx = np.flatnonzero(query_labels == condition)
        if len(query_idx) == 0:
            continue
        reference = train_post[train_idx]
        distance_matrix = np.sqrt(
            np.mean((reference[:, None, :] - reference[None, :, :]) ** 2, axis=-1)
        )
        distance_matrix[distance_matrix == 0] = np.nan
        reference_distances = np.nanmin(distance_matrix, axis=1)
        query_distances = np.sqrt(
            np.mean((query_post[query_idx, None, :] - reference[None, :, :]) ** 2, axis=-1)
        ).min(axis=1)
        nearest_distances[query_idx] = query_distances
        percentiles[query_idx] = [
            100 * np.mean(reference_distances <= distance) for distance in query_distances
        ]
    return percentiles, nearest_distances


def local_direction_for_trial(
    trial_idx,
    target_dim,
    sign,
    train_pre,
    baseline_pre,
    train_post,
    train_behavior,
    source_behavior,
    train_labels,
    source_label,
    target_window,
    local_k,
    target_k,
):
    condition_idx = np.flatnonzero(train_labels == source_label)
    distances = np.sqrt(
        np.mean((train_pre[condition_idx] - baseline_pre[trial_idx]) ** 2, axis=1)
    )
    local_idx = condition_idx[np.argsort(distances)[: min(local_k, len(condition_idx))]]
    train_target = train_behavior[local_idx, target_window, target_dim].mean(axis=1)
    source_target = source_behavior[trial_idx, target_window, target_dim].mean()
    signed_delta = sign * (train_target - source_target)
    intended_idx = local_idx[np.argsort(-signed_delta)[: min(target_k, len(local_idx))]]
    opposite_idx = local_idx[np.argsort(signed_delta)[: min(target_k, len(local_idx))]]
    local_center = train_post[local_idx].mean(axis=0)
    intended_direction = train_post[intended_idx].mean(axis=0) - local_center
    opposite_direction = train_post[opposite_idx].mean(axis=0) - local_center
    return {
        "local_idx": local_idx,
        "intended_idx": intended_idx,
        "opposite_idx": opposite_idx,
        "intended_direction": intended_direction,
        "opposite_direction": opposite_direction,
        "intended_behavior_delta": float(np.mean(signed_delta[np.argsort(-signed_delta)[: min(target_k, len(local_idx))]])),
        "opposite_behavior_delta": float(np.mean(signed_delta[np.argsort(signed_delta)[: min(target_k, len(local_idx))]])),
    }


def evaluate_target(
    target_dim,
    sign,
    train_pre,
    baseline_pre,
    train_post,
    baseline_post,
    perturbed_post,
    train_behavior,
    source_behavior,
    train_labels,
    source_labels,
    target_window,
    local_k,
    target_k,
    n_null,
    rng,
):
    effect = perturbed_post - baseline_post
    intended_directions = []
    opposite_directions = []
    intended_indices = []
    opposite_indices = []
    local_indices = []
    intended_behavior_deltas = []
    opposite_behavior_deltas = []

    for trial_idx, source_label in enumerate(source_labels):
        local = local_direction_for_trial(
            trial_idx,
            target_dim,
            sign,
            train_pre,
            baseline_pre,
            train_post,
            train_behavior,
            source_behavior,
            train_labels,
            source_label,
            target_window,
            local_k,
            target_k,
        )
        intended_directions.append(local["intended_direction"])
        opposite_directions.append(local["opposite_direction"])
        intended_indices.append(local["intended_idx"])
        opposite_indices.append(local["opposite_idx"])
        local_indices.append(local["local_idx"])
        intended_behavior_deltas.append(local["intended_behavior_delta"])
        opposite_behavior_deltas.append(local["opposite_behavior_delta"])

    intended_directions = np.asarray(intended_directions)
    opposite_directions = np.asarray(opposite_directions)
    intended_alignment = row_cosine(effect, intended_directions)
    opposite_alignment = row_cosine(effect, opposite_directions)
    alignment_margin = intended_alignment - opposite_alignment
    intended_norm = np.linalg.norm(intended_directions, axis=1)
    effect_norm = np.linalg.norm(effect, axis=1)
    natural_effect_ratio = effect_norm / (intended_norm + 1e-8)

    null_margins = []
    for _ in range(n_null):
        shuffled = rng.permutation(len(effect))
        null_margins.append(
            np.mean(row_cosine(effect, intended_directions[shuffled]) - row_cosine(effect, opposite_directions[shuffled]))
        )
    null_margins = np.asarray(null_margins)

    perturbed_density, perturbed_distance = condition_density_percentiles(
        train_post, train_labels, perturbed_post, source_labels
    )
    baseline_density, baseline_distance = condition_density_percentiles(
        train_post, train_labels, baseline_post, source_labels
    )

    summary = {
        "mean_intended_alignment": float(np.mean(intended_alignment)),
        "mean_opposite_alignment": float(np.mean(opposite_alignment)),
        "mean_alignment_margin": float(np.mean(alignment_margin)),
        "alignment_margin_bootstrap_95": bootstrap_ci(alignment_margin, rng),
        "fraction_trials_intended_alignment_larger": float(np.mean(alignment_margin > 0)),
        "alignment_margin_shuffle_p": float(
            (1 + np.sum(null_margins >= np.mean(alignment_margin))) / (n_null + 1)
        ),
        "alignment_margin_sign_flip_p": sign_flip_p(alignment_margin),
        "median_effect_to_natural_direction_norm_ratio": float(np.median(natural_effect_ratio)),
        "mean_intended_behavior_delta_in_local_pool": float(np.mean(intended_behavior_deltas)),
        "mean_opposite_behavior_delta_in_local_pool": float(np.mean(opposite_behavior_deltas)),
        "baseline_local_density_percentile_mean": float(np.mean(baseline_density)),
        "perturbed_local_density_percentile_mean": float(np.mean(perturbed_density)),
        "fraction_perturbed_within_95pct_local_density": float(np.mean(perturbed_density <= 95)),
        "fraction_baseline_within_95pct_local_density": float(np.mean(baseline_density <= 95)),
        "mean_nearest_condition_distance_change": float(np.mean(perturbed_distance - baseline_distance)),
    }
    arrays = {
        "effect": effect,
        "intended_directions": intended_directions,
        "opposite_directions": opposite_directions,
        "intended_alignment": intended_alignment,
        "opposite_alignment": opposite_alignment,
        "alignment_margin": alignment_margin,
        "natural_effect_ratio": natural_effect_ratio,
        "baseline_density_percentile": baseline_density,
        "perturbed_density_percentile": perturbed_density,
        "baseline_nearest_condition_distance": baseline_distance,
        "perturbed_nearest_condition_distance": perturbed_distance,
        "null_alignment_margins": null_margins,
        "intended_indices": np.asarray(intended_indices, dtype=object),
        "opposite_indices": np.asarray(opposite_indices, dtype=object),
        "local_indices": np.asarray(local_indices, dtype=object),
    }
    return summary, arrays


def style_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=9)


def save_summary_plot(results, path):
    labels = []
    intended = []
    opposite = []
    margin = []
    density = []
    for target_idx, (key, result) in enumerate(results.items()):
        dim_idx, sign = key
        labels.append(f"dim {dim_idx + 1}\n{'increase' if sign == 1 else 'decrease'}")
        intended.append(result["summary"]["mean_intended_alignment"])
        opposite.append(result["summary"]["mean_opposite_alignment"])
        margin.append(result["summary"]["mean_alignment_margin"])
        density.append(result["summary"]["fraction_perturbed_within_95pct_local_density"])
    x = np.arange(len(labels))
    width = 0.36
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    axes[0].bar(x - width / 2, intended, width, color="#0072B2", label="intended")
    axes[0].bar(x + width / 2, opposite, width, color="#D55E00", label="opposite")
    axes[0].axhline(0, color="#333333", linewidth=0.8)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Mean cosine alignment")
    axes[0].set_title("Perturbation direction")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].bar(x, margin, color="#009E73")
    axes[1].axhline(0, color="#333333", linewidth=0.8)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Intended minus opposite alignment")
    axes[1].set_title("Local analogue margin")

    axes[2].bar(x, 100 * np.asarray(density), color="#CC79A7")
    axes[2].set_ylim(0, 105)
    axes[2].set_xticks(x, labels)
    axes[2].set_ylabel("Perturbed trials within local 95% density (%)")
    axes[2].set_title("Same-condition plausibility")
    for axis in axes:
        style_axis(axis)
    figure.suptitle(
        "Observed analogue v2: perturbations align with local real-data variation",
        fontsize=14,
        fontweight="bold",
    )
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def save_distribution_plot(results, path):
    labels = []
    data = []
    for key, result in results.items():
        dim_idx, sign = key
        labels.append(f"dim {dim_idx + 1}\n{'+' if sign == 1 else '-'}")
        data.append(result["arrays"]["alignment_margin"])
    figure, axis = plt.subplots(figsize=(8, 4.4))
    violin = axis.violinplot(data, showmeans=True, showextrema=False)
    for body, color in zip(violin["bodies"], COLORS):
        body.set_facecolor(color)
        body.set_alpha(0.45)
    violin["cmeans"].set_color("#222222")
    axis.axhline(0, color="#333333", linewidth=0.9)
    axis.set_xticks(np.arange(1, len(labels) + 1), labels)
    axis.set_ylabel("Trial-wise intended minus opposite alignment")
    axis.set_title("Positive values mean the perturbation follows the intended local analogue")
    style_axis(axis)
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def save_margin_only_plot(results, path):
    labels = []
    margins = []
    errors_lower = []
    errors_upper = []
    for key, result in results.items():
        dim_idx, sign = key
        labels.append(f"dim {dim_idx + 1}\n{'increase' if sign == 1 else 'decrease'}")
        summary = result["summary"]
        margin = summary["mean_alignment_margin"]
        ci_low, ci_high = summary["alignment_margin_bootstrap_95"]
        margins.append(margin)
        errors_lower.append(margin - ci_low)
        errors_upper.append(ci_high - margin)

    figure, axis = plt.subplots(figsize=(6.8, 4.2))
    x = np.arange(len(labels))
    axis.bar(x, margins, color="#009E73", width=0.68)
    axis.errorbar(
        x,
        margins,
        yerr=[errors_lower, errors_upper],
        fmt="none",
        ecolor="#222222",
        elinewidth=1.2,
        capsize=4,
    )
    axis.axhline(0, color="#333333", linewidth=0.9)
    axis.set_xticks(x, labels)
    axis.set_ylabel("Intended minus opposite alignment")
    axis.set_title("Perturbations align with intended local real-data variation")
    style_axis(axis)
    figure.tight_layout()
    figure.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(figure)


def save_example_plot(results, source_behavior, train_behavior, baseline_factors, perturbed_by_target, train_factors, factor_pca, target_window, path):
    figure, axes = plt.subplots(len(results), 2, figsize=(11, 2.7 * len(results)))
    if len(results) == 1:
        axes = axes[None]
    for row, (key, result) in enumerate(results.items()):
        dim_idx, sign = key
        margins = result["arrays"]["alignment_margin"]
        trial_idx = int(np.argsort(margins)[int(0.8 * len(margins))])
        intended_idx = np.asarray(result["arrays"]["intended_indices"][trial_idx], dtype=int)
        opposite_idx = np.asarray(result["arrays"]["opposite_indices"][trial_idx], dtype=int)
        perturbed_factors = perturbed_by_target[key]

        axes[row, 0].plot(source_behavior[trial_idx, :, dim_idx], color="#222222", label="observed trial")
        axes[row, 0].plot(train_behavior[intended_idx, :, dim_idx].mean(axis=0), color="#0072B2", label="intended local real trials")
        axes[row, 0].plot(train_behavior[opposite_idx, :, dim_idx].mean(axis=0), color="#D55E00", label="opposite local real trials")
        axes[row, 0].axvspan(target_window.start, target_window.stop - 1, color="#999999", alpha=0.15)
        axes[row, 0].set_title(f"Dim {dim_idx + 1} {'increase' if sign == 1 else 'decrease'} behavior context")
        axes[row, 0].set_ylabel("velocity")

        def project_traj(values):
            return factor_pca.transform(values)

        base = project_traj(baseline_factors[trial_idx])
        pert = project_traj(perturbed_factors[trial_idx])
        intended = project_traj(train_factors[intended_idx].mean(axis=0))
        opposite = project_traj(train_factors[opposite_idx].mean(axis=0))
        axes[row, 1].plot(base[:, 0], base[:, 1], color="#222222", label="baseline")
        axes[row, 1].plot(pert[:, 0], pert[:, 1], color="#009E73", label="perturbed")
        axes[row, 1].plot(intended[:, 0], intended[:, 1], color="#0072B2", linestyle="--", label="intended real")
        axes[row, 1].plot(opposite[:, 0], opposite[:, 1], color="#D55E00", linestyle="--", label="opposite real")
        axes[row, 1].set_title("Factor trajectory example")
        axes[row, 1].set_xlabel("factor PC1")
        axes[row, 1].set_ylabel("factor PC2")
        if row == 0:
            axes[row, 0].legend(frameon=False, fontsize=8)
            axes[row, 1].legend(frameon=False, fontsize=8)
        for axis in axes[row]:
            style_axis(axis)
    figure.suptitle("Examples selected from high local analogue-margin trials", fontsize=14, fontweight="bold")
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def run(args):
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(args.ckpt_path, device)
    data = load_lfads_outputs(args.h5_path)
    metadata = load_observed_metadata(args.h5_path)
    decoder = load_shared_decoder(args.decoder_path)

    baseline = rollout(
        model, data["valid"]["gen_init"], data["valid"]["gen_inputs"], device, args.batch_size
    )
    state_pca = PCA(
        n_components=args.direction_components,
        svd_solver="randomized",
        random_state=args.seed,
    ).fit(data["train"]["gen_states"].reshape(-1, data["train"]["gen_states"].shape[-1]))
    directions, retained = behavior_state_directions(model, decoder, state_pca)
    scales = [
        empirical_direction_scale(data["train"]["gen_states"][:, args.intervention_bin], direction)
        for direction in directions
    ]

    perturbed_by_target = {}
    for dim_idx, (direction, scale) in enumerate(zip(directions, scales)):
        for sign in (-1, 1):
            perturbed = generate_perturbed(
                model,
                data["valid"],
                sign * direction,
                scale,
                args.dose,
                args.intervention_bin,
                device,
                args.batch_size,
            )
            perturbed_by_target[(dim_idx, sign)] = perturbed["factors"]

    pre_window = slice(max(0, args.intervention_bin - args.pre_bins), args.intervention_bin)
    target_window = slice(args.intervention_bin, min(args.intervention_bin + args.window_bins, 35))
    train_pre, baseline_pre, train_post, baseline_post, perturbed_post, factor_pca = fit_feature_spaces(
        data["train"]["factors"],
        baseline["factors"],
        perturbed_by_target,
        pre_window,
        target_window,
        args.neural_components,
    )

    rng = np.random.default_rng(args.seed)
    results = {}
    for dim_idx in (0, 1):
        for sign in (-1, 1):
            summary, arrays = evaluate_target(
                dim_idx,
                sign,
                train_pre,
                baseline_pre,
                train_post,
                baseline_post,
                perturbed_post[(dim_idx, sign)],
                metadata["train"]["behavior"],
                metadata["valid"]["behavior"],
                metadata["train"]["labels"],
                metadata["valid"]["labels"],
                target_window,
                args.local_k,
                args.target_k,
                args.n_null,
                rng,
            )
            results[(dim_idx, sign)] = {"summary": summary, "arrays": arrays}

    summary = {
        "definition": (
            "For each validation trial, same-condition training trials with similar "
            "pre-intervention LFADS factor state define local real-data variation. "
            "The test asks whether a generator-state perturbation aligns more with "
            "the intended local behavioral-neural direction than with the opposite direction."
        ),
        "intervention_bin": args.intervention_bin,
        "pre_intervention_match_window_bins": [pre_window.start, pre_window.stop],
        "post_intervention_evaluation_window_bins": [target_window.start, target_window.stop],
        "dose_sd": args.dose,
        "local_same_condition_neighbors": args.local_k,
        "target_trials_per_local_direction": args.target_k,
        "n_shuffle_nulls": args.n_null,
        "neural_representation": f"whitened train-factor PCA, {args.neural_components} components across the post window",
        "target_direction_gradient_norm_retained": [float(value) for value in retained],
        "results": [
            {
                "target_dimension": dim_idx,
                "target_name": DIMENSION_NAMES[dim_idx],
                "sign": sign,
                **results[(dim_idx, sign)]["summary"],
            }
            for dim_idx, sign in results
        ],
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    np.savez_compressed(
        output_dir / "local_analogue_results.npz",
        **{
            f"dim{dim_idx}_sign{sign}_{name}": value
            for (dim_idx, sign), result in results.items()
            for name, value in result["arrays"].items()
        },
    )
    save_summary_plot(results, output_dir / "local_analogue_summary.png")
    save_margin_only_plot(results, output_dir / "local_analogue_margin_only.png")
    save_distribution_plot(results, output_dir / "local_alignment_distributions.png")
    save_example_plot(
        results,
        metadata["valid"]["behavior"],
        metadata["train"]["behavior"],
        baseline["factors"],
        perturbed_by_target,
        data["train"]["factors"],
        factor_pca,
        target_window,
        output_dir / "local_analogue_examples.png",
    )
    print(f"Saved observed analogue v2 results to {output_dir}")
    print(json.dumps(summary["results"], indent=2))


def main():
    parser = ArgumentParser()
    parser.add_argument(
        "--ckpt-path",
        type=Path,
        default=Path("runs")
        / "lfads-torch-example"
        / "nlb_mc_maze"
        / "260504_exampleSingle"
        / "lightning_checkpoints"
        / "496-2982.ckpt",
    )
    parser.add_argument("--h5-path", type=Path, default=Path("lfads_output") / "mc_maze-20ms-val.h5")
    parser.add_argument("--decoder-path", type=Path, default=Path("behavior_decoder") / "decoder_parameters.npz")
    parser.add_argument("--output-dir", type=Path, default=Path("observed_analogue_validation_v2"))
    parser.add_argument("--intervention-bin", type=int, default=15)
    parser.add_argument("--window-bins", type=int, default=10)
    parser.add_argument("--pre-bins", type=int, default=10)
    parser.add_argument("--dose", type=float, default=0.5)
    parser.add_argument("--local-k", type=int, default=12)
    parser.add_argument("--target-k", type=int, default=4)
    parser.add_argument("--n-null", type=int, default=1000)
    parser.add_argument("--direction-components", type=int, default=20)
    parser.add_argument("--neural-components", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
