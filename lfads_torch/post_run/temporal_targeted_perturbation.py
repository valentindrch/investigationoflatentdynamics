"""Sweep targeted LFADS generator-state perturbations across intervention times."""

from argparse import ArgumentParser
from pathlib import Path
import json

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
    evaluate_direction,
)


DIMENSION_NAMES = ("behavior_dim_0", "behavior_dim_1")


def summarize_result(result, target_dim, sign, intervention_bin, horizon):
    aligned = sign * result["behavior_delta"][..., target_dim]
    orthogonal = result["behavior_delta"][..., 1 - target_dim]
    last_bin = aligned.shape[1] - 1
    horizon_bin = intervention_bin + horizon
    complete_horizon = horizon_bin <= last_bin
    horizon_effect = (
        float(aligned[:, horizon_bin].mean()) if complete_horizon else None
    )
    horizon_fraction = (
        float(aligned[:, horizon_bin].mean() / (aligned[:, intervention_bin].mean() + 1e-8))
        if complete_horizon
        else None
    )
    post = slice(intervention_bin, None)
    return {
        "intervention_bin": intervention_bin,
        "target_dimension": target_dim,
        "target_name": DIMENSION_NAMES[target_dim],
        "sign": sign,
        "immediate_aligned_effect": float(aligned[:, intervention_bin].mean()),
        "horizon_bin": horizon_bin if complete_horizon else None,
        "horizon_aligned_effect": horizon_effect,
        "horizon_retained_fraction": horizon_fraction,
        "post_aligned_effect": float(aligned[:, post].mean()),
        "post_orthogonal_abs_effect": float(np.abs(orthogonal[:, post]).mean()),
        "post_selectivity_ratio": float(
            np.abs(aligned[:, post]).mean() / (np.abs(orthogonal[:, post]).mean() + 1e-8)
        ),
        "post_factor_rmse": float(result["factor_rmse_time"][post].mean()),
        "post_rate_rmse": float(result["rate_rmse_time"][post].mean()),
        "post_on_manifold_fraction": float(result["on_manifold_fraction"]),
    }


def save_temporal_summary(entries, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    colors = ("#4c78a8", "#e45756")
    styles = {1: "-", -1: "--"}
    for dim_idx in range(2):
        for sign in (-1, 1):
            selected = [
                entry
                for entry in entries
                if entry["target_dimension"] == dim_idx and entry["sign"] == sign
            ]
            bins = [entry["intervention_bin"] for entry in selected]
            label = f"{DIMENSION_NAMES[dim_idx]} {'increase' if sign == 1 else 'decrease'}"
            axes[0, 0].plot(
                bins,
                [entry["immediate_aligned_effect"] for entry in selected],
                color=colors[dim_idx],
                linestyle=styles[sign],
                marker="o",
                label=label,
            )
            axes[0, 1].plot(
                bins,
                [
                    np.nan
                    if entry["horizon_retained_fraction"] is None
                    else entry["horizon_retained_fraction"]
                    for entry in selected
                ],
                color=colors[dim_idx],
                linestyle=styles[sign],
                marker="o",
            )
            axes[1, 0].plot(
                bins,
                [entry["post_selectivity_ratio"] for entry in selected],
                color=colors[dim_idx],
                linestyle=styles[sign],
                marker="o",
            )
            axes[1, 1].plot(
                bins,
                [entry["post_on_manifold_fraction"] for entry in selected],
                color=colors[dim_idx],
                linestyle=styles[sign],
                marker="o",
            )
    axes[0, 0].set_title("Immediate targeted effect")
    axes[0, 0].set_ylabel("sign-aligned decoded effect")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 1].set_title("Effect retained after fixed horizon")
    axes[0, 1].set_ylabel("horizon / immediate effect")
    axes[1, 0].set_title("Behavioral-axis selectivity")
    axes[1, 0].set_ylabel("|target effect| / |orthogonal effect|")
    axes[1, 1].set_title("State-manifold plausibility")
    axes[1, 1].set_ylabel("post states within train 95% NN radius")
    axes[1, 1].set_ylim(0, 1.02)
    for ax in axes[1]:
        ax.set_xlabel("intervention time bin")
    fig.suptitle("Temporal sensitivity of targeted generator-state interventions")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_effect_heatmaps(results, bins, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    for dim_idx in range(2):
        for sign_idx, sign in enumerate((-1, 1)):
            ax = axes[dim_idx, sign_idx]
            matrix = np.stack(
                [
                    sign * results[(intervention_bin, dim_idx, sign)]["behavior_delta"][
                        ..., dim_idx
                    ].mean(axis=0)
                    for intervention_bin in bins
                ]
            )
            limit = np.max(np.abs(matrix))
            image = ax.imshow(
                matrix,
                aspect="auto",
                origin="lower",
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
            )
            for row_idx, intervention_bin in enumerate(bins):
                ax.scatter(intervention_bin, row_idx, marker="|", color="black", s=50)
            ax.set_title(
                f"{DIMENSION_NAMES[dim_idx]} {'increase' if sign == 1 else 'decrease, aligned'}"
            )
            ax.set_xlabel("trajectory time bin")
            ax.set_ylabel("intervention bin")
            ax.set_yticks(np.arange(len(bins)), labels=bins)
            fig.colorbar(image, ax=ax, label="sign-aligned decoded effect")
    fig.suptitle("When interventions occur and how their effects propagate")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_trajectory_examples(
    train_factors,
    baseline,
    baseline_behavior,
    example_results,
    intervention_bin,
    path,
    n_trials,
):
    factor_pca = PCA(n_components=2, svd_solver="randomized", random_state=0).fit(
        train_factors.reshape(-1, train_factors.shape[-1])
    )
    baseline_pca = factor_pca.transform(
        baseline["factors"][:n_trials].reshape(-1, baseline["factors"].shape[-1])
    ).reshape(n_trials, baseline["factors"].shape[1], 2)
    colors = plt.cm.tab10(np.linspace(0, 1, n_trials))
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    for dim_idx in range(2):
        result = example_results[dim_idx]
        perturbed_pca = factor_pca.transform(
            result["factors"][:n_trials].reshape(-1, result["factors"].shape[-1])
        ).reshape(n_trials, result["factors"].shape[1], 2)
        perturbed_behavior = result["behavior"]
        for trial_idx, color in enumerate(colors):
            axes[dim_idx, 0].plot(
                baseline_pca[trial_idx, :, 0],
                baseline_pca[trial_idx, :, 1],
                color=color,
                alpha=0.28,
                linewidth=1,
            )
            axes[dim_idx, 0].plot(
                perturbed_pca[trial_idx, :, 0],
                perturbed_pca[trial_idx, :, 1],
                color=color,
                linestyle="--",
                linewidth=1.7,
            )
            axes[dim_idx, 0].plot(
                [baseline_pca[trial_idx, intervention_bin, 0], perturbed_pca[trial_idx, intervention_bin, 0]],
                [baseline_pca[trial_idx, intervention_bin, 1], perturbed_pca[trial_idx, intervention_bin, 1]],
                color=color,
                linewidth=1,
            )
            axes[dim_idx, 0].scatter(
                perturbed_pca[trial_idx, intervention_bin, 0],
                perturbed_pca[trial_idx, intervention_bin, 1],
                color=color,
                s=16,
            )
            axes[dim_idx, 1].plot(
                baseline_behavior[trial_idx, :, dim_idx],
                color=color,
                alpha=0.28,
                linewidth=1,
            )
            axes[dim_idx, 1].plot(
                perturbed_behavior[trial_idx, :, dim_idx],
                color=color,
                linestyle="--",
                linewidth=1.7,
            )
        axes[dim_idx, 0].set_title(
            f"{DIMENSION_NAMES[dim_idx]} target: factor trajectories"
        )
        axes[dim_idx, 0].set_xlabel("factor PC1")
        axes[dim_idx, 0].set_ylabel("factor PC2")
        axes[dim_idx, 1].set_title(
            f"{DIMENSION_NAMES[dim_idx]} target: decoded component"
        )
        axes[dim_idx, 1].set_xlabel("time bin")
        axes[dim_idx, 1].set_ylabel("decoded velocity")
        axes[dim_idx, 1].axvline(
            intervention_bin, color="black", linestyle=":", linewidth=1
        )
    fig.suptitle("Baseline faint, targeted perturbation dashed; dots mark intervention")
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
    decoder = load_shared_decoder(args.decoder_path)
    valid = data["valid"]
    baseline = rollout(
        model, valid["gen_init"], valid["gen_inputs"], device, args.batch_size
    )
    baseline_behavior = decode_behavior(baseline["factors"], decoder)

    train_states_flat = data["train"]["gen_states"].reshape(
        -1, data["train"]["gen_states"].shape[-1]
    )
    direction_pca = PCA(
        n_components=args.direction_components,
        svd_solver="randomized",
        random_state=args.seed,
    ).fit(train_states_flat)
    directions, retained = behavior_state_directions(model, decoder, direction_pca)
    manifold_geometry = fit_state_manifold(
        data["train"]["gen_states"], args.manifold_components
    )

    results = {}
    entries = []
    example_results = {}
    for intervention_bin in args.intervention_bins:
        scales = [
            empirical_direction_scale(
                data["train"]["gen_states"][:, intervention_bin], direction
            )
            for direction in directions
        ]
        for dim_idx, (direction, scale) in enumerate(zip(directions, scales)):
            for sign in (-1, 1):
                result = evaluate_direction(
                    model,
                    valid,
                    baseline,
                    baseline_behavior,
                    decoder,
                    sign * direction,
                    scale,
                    args.dose,
                    intervention_bin,
                    device,
                    args.batch_size,
                    manifold_geometry,
                )
                results[(intervention_bin, dim_idx, sign)] = result
                entries.append(
                    summarize_result(
                        result,
                        dim_idx,
                        sign,
                        intervention_bin,
                        args.horizon,
                    )
                )
                if intervention_bin == args.example_bin and sign == 1:
                    delta = np.tile(
                        (args.dose * scale * direction).astype(np.float32),
                        (len(valid["gen_init"]), 1),
                    )
                    perturbed = rollout(
                        model,
                        valid["gen_init"],
                        valid["gen_inputs"],
                        device,
                        args.batch_size,
                        intervention_bin=intervention_bin,
                        deltas=delta,
                    )
                    example_results[dim_idx] = {
                        "factors": perturbed["factors"],
                        "behavior": decode_behavior(perturbed["factors"], decoder),
                    }

    summary = {
        "intervention": (
            "Sweep the same decoder-derived generator-state directions across "
            "multiple time bins, scaled by their empirical state variability at "
            "each intervention time."
        ),
        "dose_sd": args.dose,
        "horizon_bins": args.horizon,
        "intervention_bins": args.intervention_bins,
        "direction_gradient_norm_retained": [float(value) for value in retained],
        "results": entries,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    save_temporal_summary(entries, output_dir / "temporal_sensitivity_summary.png")
    save_effect_heatmaps(
        results, args.intervention_bins, output_dir / "effect_propagation_heatmaps.png"
    )
    save_trajectory_examples(
        data["train"]["factors"],
        baseline,
        baseline_behavior,
        example_results,
        args.example_bin,
        output_dir / "trajectory_examples.png",
        min(args.plot_trials, len(valid["gen_init"])),
    )
    print(f"Saved temporal targeted perturbations to {output_dir}")
    print(json.dumps(entries, indent=2))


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
        "--output-dir", type=Path, default=Path("temporal_targeted_perturbation")
    )
    parser.add_argument(
        "--intervention-bins", type=int, nargs="+", default=(5, 10, 15, 20, 25, 30)
    )
    parser.add_argument("--example-bin", type=int, default=15)
    parser.add_argument("--dose", type=float, default=0.5)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--direction-components", type=int, default=20)
    parser.add_argument("--manifold-components", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--plot-trials", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
