"""Trial- and condition-level robustness of targeted LFADS interventions."""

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

from lfads_torch.post_run.generator_state_perturbation import (
    decode_behavior,
    fit_state_manifold,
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


def load_condition_labels(h5_path, split="valid"):
    with h5py.File(h5_path, "r") as h5file:
        n_trials = len(h5file[f"{split}_gen_init"])
        labels = np.full(n_trials, -1, dtype=np.int32)
        for condition, indices in enumerate(h5file[f"{split}_cond_idx"][()]):
            labels[np.asarray(indices, dtype=int)] = condition
    return labels


def bootstrap_mean_ci(values, rng, n_bootstrap):
    samples = rng.choice(values, size=(n_bootstrap, len(values)), replace=True).mean(axis=1)
    return [float(value) for value in np.percentile(samples, (2.5, 97.5))]


def condition_eta_squared(values, labels):
    grand_mean = np.mean(values)
    total = np.sum((values - grand_mean) ** 2)
    between = sum(
        np.sum(labels == condition)
        * (np.mean(values[labels == condition]) - grand_mean) ** 2
        for condition in np.unique(labels)
    )
    return float(between / (total + 1e-8))


def permutation_p_eta(values, labels, observed_eta, rng, n_permutations):
    null = np.asarray(
        [
            condition_eta_squared(values, rng.permutation(labels))
            for _ in range(n_permutations)
        ]
    )
    return float((1 + np.sum(null >= observed_eta)) / (n_permutations + 1))


def per_trial_manifold_fraction(states, geometry, start_bin):
    pca, models, thresholds = geometry
    fractions = []
    for time_idx in range(start_bin, states.shape[1]):
        projected = pca.transform(states[:, time_idx])
        distances = models[time_idx].kneighbors(
            projected, n_neighbors=1, return_distance=True
        )[0][:, 0]
        fractions.append(distances <= thresholds[time_idx])
    return np.mean(np.stack(fractions, axis=1), axis=1)


def summarize_effect(values, labels, rng, n_bootstrap, n_permutations):
    conditions = np.unique(labels)
    condition_means = np.asarray(
        [np.mean(values[labels == condition]) for condition in conditions]
    )
    eta = condition_eta_squared(values, labels)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "bootstrap_95": bootstrap_mean_ci(values, rng, n_bootstrap),
        "trial_intended_fraction": float(np.mean(values > 0)),
        "condition_mean_intended_fraction": float(np.mean(condition_means > 0)),
        "condition_mean_min": float(np.min(condition_means)),
        "condition_mean_max": float(np.max(condition_means)),
        "condition_mean_std": float(np.std(condition_means)),
        "condition_eta_squared": eta,
        "condition_eta_permutation_p": permutation_p_eta(
            values, labels, eta, rng, n_permutations
        ),
    }


def generate_intervention(
    model,
    valid,
    direction,
    scale,
    dose,
    intervention_bin,
    device,
    batch_size,
):
    delta = np.tile(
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
        deltas=delta,
    )


def save_global_summary(entries, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    colors = ("#4c78a8", "#e45756")
    styles = {-1: "--", 1: "-"}
    for dim_idx in range(2):
        for sign in (-1, 1):
            selected = [
                entry
                for entry in entries
                if entry["target_dimension"] == dim_idx and entry["sign"] == sign
            ]
            bins = np.asarray([entry["intervention_bin"] for entry in selected])
            label = f"dim {dim_idx} {'increase' if sign == 1 else 'decrease'}"
            means = np.asarray([entry["horizon_effect"]["mean"] for entry in selected])
            cis = np.asarray([entry["horizon_effect"]["bootstrap_95"] for entry in selected])
            axes[0, 0].plot(
                bins, means, color=colors[dim_idx], linestyle=styles[sign], marker="o", label=label
            )
            axes[0, 0].fill_between(
                bins, cis[:, 0], cis[:, 1], color=colors[dim_idx], alpha=0.12
            )
            axes[0, 1].plot(
                bins,
                [entry["horizon_effect"]["trial_intended_fraction"] for entry in selected],
                color=colors[dim_idx],
                linestyle=styles[sign],
                marker="o",
            )
            axes[1, 0].plot(
                bins,
                [
                    entry["horizon_effect"]["condition_mean_intended_fraction"]
                    for entry in selected
                ],
                color=colors[dim_idx],
                linestyle=styles[sign],
                marker="o",
            )
            axes[1, 1].plot(
                bins,
                [entry["manifold_fraction_mean"] for entry in selected],
                color=colors[dim_idx],
                linestyle=styles[sign],
                marker="o",
            )
    axes[0, 0].axhline(0, color="black", linewidth=0.8)
    axes[0, 0].set_title("Five-bin propagated effect")
    axes[0, 0].set_ylabel("sign-aligned decoded effect")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 1].set_title("Trial-level intended response")
    axes[0, 1].set_ylabel("fraction of trials")
    axes[1, 0].set_title("Condition-level intended response")
    axes[1, 0].set_ylabel("fraction of condition means")
    axes[1, 1].set_title("Condition-averaged manifold plausibility")
    axes[1, 1].set_ylabel("post states on manifold")
    for ax in axes.ravel()[1:]:
        ax.set_ylim(0, 1.02)
    for ax in axes[1]:
        ax.set_xlabel("intervention time bin")
    fig.suptitle("Context robustness of targeted generator-state interventions")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_condition_heatmaps(condition_matrices, bins, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), sharex=True, sharey=True)
    for dim_idx in range(2):
        for sign_idx, sign in enumerate((-1, 1)):
            matrix = condition_matrices[(dim_idx, sign)]
            limit = np.percentile(np.abs(matrix), 99)
            image = axes[dim_idx, sign_idx].imshow(
                matrix,
                aspect="auto",
                origin="lower",
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
            )
            axes[dim_idx, sign_idx].set_title(
                f"Dim {dim_idx} {'increase' if sign == 1 else 'decrease, aligned'}"
            )
            axes[dim_idx, sign_idx].set_xlabel("intervention bin")
            axes[dim_idx, sign_idx].set_ylabel("condition")
            axes[dim_idx, sign_idx].set_xticks(np.arange(len(bins)), labels=bins)
            fig.colorbar(image, ax=axes[dim_idx, sign_idx], label="condition mean effect")
    fig.suptitle("Five-bin propagated effects across all 108 task conditions")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_heterogeneity(entries, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    colors = ("#4c78a8", "#e45756")
    styles = {-1: "--", 1: "-"}
    for dim_idx in range(2):
        for sign in (-1, 1):
            selected = [
                entry
                for entry in entries
                if entry["target_dimension"] == dim_idx and entry["sign"] == sign
            ]
            bins = [entry["intervention_bin"] for entry in selected]
            axes[0].plot(
                bins,
                [entry["horizon_effect"]["condition_eta_squared"] for entry in selected],
                color=colors[dim_idx],
                linestyle=styles[sign],
                marker="o",
                label=f"dim {dim_idx} {'increase' if sign == 1 else 'decrease'}",
            )
            axes[1].plot(
                bins,
                [entry["selectivity_median"] for entry in selected],
                color=colors[dim_idx],
                linestyle=styles[sign],
                marker="o",
            )
    axes[0].set_title("Effect variability explained by condition")
    axes[0].set_ylabel("condition eta-squared")
    axes[0].set_xlabel("intervention time bin")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_title("Trial-level behavioral selectivity")
    axes[1].set_ylabel("median |target| / |orthogonal|")
    axes[1].set_xlabel("intervention time bin")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(args):
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = load_model(args.ckpt_path, device)
    data = load_lfads_outputs(args.h5_path)
    labels = load_condition_labels(args.h5_path)
    decoder = load_shared_decoder(args.decoder_path)
    valid = data["valid"]
    baseline = rollout(
        model, valid["gen_init"], valid["gen_inputs"], device, args.batch_size
    )
    baseline_behavior = decode_behavior(baseline["factors"], decoder)
    state_pca = PCA(
        n_components=args.direction_components,
        svd_solver="randomized",
        random_state=args.seed,
    ).fit(data["train"]["gen_states"].reshape(-1, data["train"]["gen_states"].shape[-1]))
    directions, retained = behavior_state_directions(model, decoder, state_pca)
    manifold_geometry = fit_state_manifold(
        data["train"]["gen_states"], args.manifold_components
    )
    rng = np.random.default_rng(args.seed)
    conditions = np.unique(labels)
    entries = []
    trial_arrays = {}
    condition_matrices = {
        (dim_idx, sign): np.zeros((len(conditions), len(args.intervention_bins)), dtype=np.float32)
        for dim_idx in range(2)
        for sign in (-1, 1)
    }

    for bin_idx, intervention_bin in enumerate(args.intervention_bins):
        horizon_bin = intervention_bin + args.horizon
        if horizon_bin >= baseline_behavior.shape[1]:
            continue
        scales = [
            empirical_direction_scale(
                data["train"]["gen_states"][:, intervention_bin], direction
            )
            for direction in directions
        ]
        for dim_idx, (direction, scale) in enumerate(zip(directions, scales)):
            for sign in (-1, 1):
                perturbed = generate_intervention(
                    model,
                    valid,
                    sign * direction,
                    scale,
                    args.dose,
                    intervention_bin,
                    device,
                    args.batch_size,
                )
                behavior = decode_behavior(perturbed["factors"], decoder)
                delta = behavior - baseline_behavior
                aligned_horizon = sign * delta[:, horizon_bin, dim_idx]
                aligned_post = sign * delta[:, intervention_bin:, dim_idx].mean(axis=1)
                orthogonal_post = np.abs(
                    delta[:, intervention_bin:, 1 - dim_idx]
                ).mean(axis=1)
                selectivity = np.abs(aligned_post) / (orthogonal_post + 1e-8)
                manifold = per_trial_manifold_fraction(
                    perturbed["states"], manifold_geometry, intervention_bin
                )
                rate_rmse = np.sqrt(
                    np.mean(
                        (
                            perturbed["rates"][:, intervention_bin:]
                            - baseline["rates"][:, intervention_bin:]
                        )
                        ** 2,
                        axis=(1, 2),
                    )
                )
                condition_means = np.asarray(
                    [
                        np.mean(aligned_horizon[labels == condition])
                        for condition in conditions
                    ]
                )
                condition_matrices[(dim_idx, sign)][:, bin_idx] = condition_means
                key = f"bin{intervention_bin}_dim{dim_idx}_sign{sign}"
                trial_arrays[f"{key}_horizon_effect"] = aligned_horizon
                trial_arrays[f"{key}_post_effect"] = aligned_post
                trial_arrays[f"{key}_selectivity"] = selectivity
                trial_arrays[f"{key}_manifold"] = manifold
                entry = {
                    "intervention_bin": intervention_bin,
                    "horizon_bin": horizon_bin,
                    "target_dimension": dim_idx,
                    "target_name": DIMENSION_NAMES[dim_idx],
                    "sign": sign,
                    "horizon_effect": summarize_effect(
                        aligned_horizon,
                        labels,
                        rng,
                        args.n_bootstrap,
                        args.n_permutations,
                    ),
                    "post_effect": summarize_effect(
                        aligned_post,
                        labels,
                        rng,
                        args.n_bootstrap,
                        args.n_permutations,
                    ),
                    "selectivity_median": float(np.median(selectivity)),
                    "selectivity_mean": float(np.mean(selectivity)),
                    "manifold_fraction_mean": float(np.mean(manifold)),
                    "condition_manifold_mean_min": float(
                        min(np.mean(manifold[labels == condition]) for condition in conditions)
                    ),
                    "condition_manifold_mean_max": float(
                        max(np.mean(manifold[labels == condition]) for condition in conditions)
                    ),
                    "post_rate_rmse_mean": float(np.mean(rate_rmse)),
                }
                entries.append(entry)

    peak_summary = []
    for dim_idx in range(2):
        for sign in (-1, 1):
            matrix = condition_matrices[(dim_idx, sign)]
            peak_indices = np.argmax(matrix, axis=1)
            counts = np.bincount(peak_indices, minlength=len(args.intervention_bins))
            peak_summary.append(
                {
                    "target_dimension": dim_idx,
                    "sign": sign,
                    "modal_peak_intervention_bin": int(
                        args.intervention_bins[np.argmax(counts)]
                    ),
                    "modal_peak_condition_fraction": float(np.max(counts) / len(conditions)),
                    "peak_bin_condition_counts": {
                        str(bin_value): int(counts[index])
                        for index, bin_value in enumerate(args.intervention_bins)
                    },
                }
            )

    summary = {
        "definition": (
            "Apply the same targeted generator-state intervention to every "
            "validation trial while preserving each trial's inferred generator "
            "inputs, then quantify propagated effects across trials and conditions."
        ),
        "dose_sd": args.dose,
        "horizon_bins": args.horizon,
        "n_trials": len(labels),
        "n_conditions": len(conditions),
        "condition_trial_count_range": [
            int(min(np.sum(labels == condition) for condition in conditions)),
            int(max(np.sum(labels == condition) for condition in conditions)),
        ],
        "condition_inference_caveat": (
            "Each condition contains only 4-7 validation trials; condition-level "
            "means and heterogeneity estimates should be interpreted descriptively."
        ),
        "direction_gradient_norm_retained": [float(value) for value in retained],
        "results": entries,
        "condition_peak_time_summary": peak_summary,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    np.savez_compressed(
        output_dir / "trial_and_condition_effects.npz",
        labels=labels,
        **trial_arrays,
        **{
            f"condition_matrix_dim{dim_idx}_sign{sign}": matrix
            for (dim_idx, sign), matrix in condition_matrices.items()
        },
    )
    save_global_summary(entries, output_dir / "global_context_robustness.png")
    save_condition_heatmaps(
        condition_matrices,
        args.intervention_bins,
        output_dir / "condition_effect_heatmaps.png",
    )
    save_heterogeneity(entries, output_dir / "condition_heterogeneity.png")
    print(f"Saved context robustness analysis to {output_dir}")
    print(json.dumps(peak_summary, indent=2))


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
    parser.add_argument(
        "--h5-path", type=Path, default=Path("lfads_output") / "mc_maze-20ms-val.h5"
    )
    parser.add_argument(
        "--decoder-path",
        type=Path,
        default=Path("behavior_decoder") / "decoder_parameters.npz",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("context_robustness_analysis")
    )
    parser.add_argument(
        "--intervention-bins", type=int, nargs="+", default=(5, 10, 15, 20, 25)
    )
    parser.add_argument("--dose", type=float, default=0.5)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument("--direction-components", type=int, default=20)
    parser.add_argument("--manifold-components", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
