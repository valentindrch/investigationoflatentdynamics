"""Target LFADS generator-state directions associated with decoded behavior.

The shared linear behavior decoder and LFADS factor readout define a gradient
from generator state to each decoded velocity dimension. This script projects
those gradients into the empirical generator-state PCA subspace, intervenes at
one time bin, and compares the resulting effects with equal-dose random
directions from the same subspace.
"""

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
    manifold_fraction,
    rollout,
)


DIMENSION_NAMES = ("behavior_dim_0", "behavior_dim_1")


def normalized_factor_weights(model):
    weights = model.decoder.rnn.cell.fac_linear.weight.detach().cpu().numpy()
    return weights / np.linalg.norm(weights, axis=1, keepdims=True)


def behavior_state_directions(model, decoder, state_pca):
    factor_weights = normalized_factor_weights(model)
    factor_gradients = decoder["coef"] / decoder["scale"][None, :]
    raw_gradients = factor_gradients @ factor_weights
    projected = (raw_gradients @ state_pca.components_.T) @ state_pca.components_
    retained = np.linalg.norm(projected, axis=1) / np.linalg.norm(raw_gradients, axis=1)
    directions = projected / np.linalg.norm(projected, axis=1, keepdims=True)
    return directions.astype(np.float32), retained


def empirical_direction_scale(states_at_bin, direction):
    return float(np.std(states_at_bin @ direction))


def random_subspace_directions(pca, n_directions, rng):
    coefficients = rng.normal(size=(n_directions, pca.n_components_))
    directions = coefficients @ pca.components_
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def evaluate_direction(
    model,
    valid,
    baseline,
    baseline_behavior,
    decoder,
    direction,
    direction_scale,
    dose,
    intervention_bin,
    device,
    batch_size,
    manifold_geometry,
):
    deltas = np.tile(
        (dose * direction_scale * direction).astype(np.float32),
        (len(valid["gen_init"]), 1),
    )
    perturbed = rollout(
        model,
        valid["gen_init"],
        valid["gen_inputs"],
        device,
        batch_size,
        intervention_bin=intervention_bin,
        deltas=deltas,
    )
    behavior = decode_behavior(perturbed["factors"], decoder)
    behavior_delta = behavior - baseline_behavior
    factor_delta = perturbed["factors"] - baseline["factors"]
    rate_delta = perturbed["rates"] - baseline["rates"]
    manifold = manifold_fraction(
        perturbed["states"],
        *manifold_geometry,
        intervention_bin,
    )
    return {
        "behavior_delta": behavior_delta,
        "factor_rmse_time": np.sqrt(np.mean(factor_delta**2, axis=-1)).mean(axis=0),
        "rate_rmse_time": np.sqrt(np.mean(rate_delta**2, axis=-1)).mean(axis=0),
        "on_manifold_fraction": manifold[0],
        "nn_distance_mean": manifold[1],
    }


def summarize_target(result, target_dim, sign, intervention_bin):
    aligned = sign * result["behavior_delta"][..., target_dim]
    orthogonal = result["behavior_delta"][..., 1 - target_dim]
    post = slice(intervention_bin, None)
    return {
        "immediate_aligned_target_effect": float(aligned[:, intervention_bin].mean()),
        "post_aligned_target_effect": float(aligned[:, post].mean()),
        "final_aligned_target_effect": float(aligned[:, -1].mean()),
        "post_orthogonal_abs_effect": float(np.abs(orthogonal[:, post]).mean()),
        "post_selectivity_ratio": float(
            np.abs(aligned[:, post]).mean() / (np.abs(orthogonal[:, post]).mean() + 1e-8)
        ),
        "post_factor_rmse": float(result["factor_rmse_time"][post].mean()),
        "post_rate_rmse": float(result["rate_rmse_time"][post].mean()),
        "post_on_manifold_fraction": result["on_manifold_fraction"],
        "post_nn_distance_mean": result["nn_distance_mean"],
    }


def percentile(value, null_values):
    return float(100 * np.mean(np.asarray(null_values) <= value))


def empirical_p(value, null_values):
    null_values = np.asarray(null_values)
    return float((1 + np.sum(null_values >= value)) / (len(null_values) + 1))


def save_behavior_effect_plot(target_results, null_curves, doses, intervention_bin, path):
    fig, axes = plt.subplots(2, len(doses), figsize=(5 * len(doses), 8), sharex=True)
    colors = ("#4c78a8", "#e45756")
    for dim_idx in range(2):
        for dose_idx, dose in enumerate(doses):
            ax = axes[dim_idx, dose_idx]
            null = null_curves[dim_idx][dose_idx]
            time = np.arange(null.shape[1])
            ax.fill_between(
                time,
                np.percentile(null, 2.5, axis=0),
                np.percentile(null, 97.5, axis=0),
                color="#bab0ac",
                alpha=0.45,
                label="random-direction 95% interval",
            )
            for sign, linestyle, label in (
                (1, "-", "target increase"),
                (-1, "--", "target decrease, sign-aligned"),
            ):
                delta = target_results[(dim_idx, sign, dose)]["behavior_delta"][..., dim_idx]
                ax.plot(
                    time,
                    sign * delta.mean(axis=0),
                    color=colors[dim_idx],
                    linestyle=linestyle,
                    label=label,
                )
            ax.axhline(0, color="black", linewidth=0.8)
            ax.axvline(intervention_bin, color="black", linestyle=":", linewidth=1)
            ax.set_title(f"{DIMENSION_NAMES[dim_idx]}, dose {dose:g} SD")
            ax.set_xlabel("time bin")
            if dose_idx == 0:
                ax.set_ylabel("sign-aligned decoded effect")
            if dim_idx == 0 and dose_idx == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Targeted decoded-behavior effects versus random-direction null")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_selectivity_plot(summary_entries, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = ("#4c78a8", "#e45756")
    for dim_idx in range(2):
        for sign, linestyle, label in ((1, "-", "increase"), (-1, "--", "decrease")):
            entries = [
                entry
                for entry in summary_entries
                if entry["target_dimension"] == dim_idx and entry["sign"] == sign
            ]
            doses = [entry["dose_sd"] for entry in entries]
            axes[0].plot(
                doses,
                [entry["post_aligned_target_effect"] for entry in entries],
                color=colors[dim_idx],
                linestyle=linestyle,
                marker="o",
                label=f"{DIMENSION_NAMES[dim_idx]} {label}",
            )
            axes[1].plot(
                doses,
                [entry["post_selectivity_ratio"] for entry in entries],
                color=colors[dim_idx],
                linestyle=linestyle,
                marker="o",
            )
    axes[0].set_title("Targeted dose response")
    axes[0].set_xlabel("dose (empirical SD)")
    axes[0].set_ylabel("post sign-aligned decoded effect")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_title("Behavioral-axis selectivity")
    axes[1].set_xlabel("dose (empirical SD)")
    axes[1].set_ylabel("|target effect| / |orthogonal effect|")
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
    target_directions, retained = behavior_state_directions(model, decoder, direction_pca)
    train_states_at_bin = data["train"]["gen_states"][:, args.intervention_bin]
    target_scales = [
        empirical_direction_scale(train_states_at_bin, direction)
        for direction in target_directions
    ]
    manifold_geometry = fit_state_manifold(
        data["train"]["gen_states"], args.manifold_components
    )

    rng = np.random.default_rng(args.seed)
    random_directions = random_subspace_directions(direction_pca, args.n_null, rng)
    random_scales = [
        empirical_direction_scale(train_states_at_bin, direction)
        for direction in random_directions
    ]
    doses = np.asarray(args.doses, dtype=np.float32)
    target_results = {}
    summary_entries = []
    null_curves = [[[] for _ in doses] for _ in range(2)]
    null_immediate = [[[] for _ in doses] for _ in range(2)]
    null_post = [[[] for _ in doses] for _ in range(2)]

    for dose_idx, dose in enumerate(doses):
        for direction, scale in zip(random_directions, random_scales):
            result = evaluate_direction(
                model,
                valid,
                baseline,
                baseline_behavior,
                decoder,
                direction,
                scale,
                dose,
                args.intervention_bin,
                device,
                args.batch_size,
                manifold_geometry,
            )
            for dim_idx in range(2):
                curve = result["behavior_delta"][..., dim_idx].mean(axis=0)
                null_curves[dim_idx][dose_idx].append(curve)
                null_immediate[dim_idx][dose_idx].append(abs(curve[args.intervention_bin]))
                null_post[dim_idx][dose_idx].append(
                    abs(result["behavior_delta"][..., dim_idx][:, args.intervention_bin :].mean())
                )

        for dim_idx, (direction, scale) in enumerate(zip(target_directions, target_scales)):
            for sign in (-1, 1):
                result = evaluate_direction(
                    model,
                    valid,
                    baseline,
                    baseline_behavior,
                    decoder,
                    sign * direction,
                    scale,
                    dose,
                    args.intervention_bin,
                    device,
                    args.batch_size,
                    manifold_geometry,
                )
                target_results[(dim_idx, sign, float(dose))] = result
                entry = {
                    "target_dimension": dim_idx,
                    "target_name": DIMENSION_NAMES[dim_idx],
                    "sign": sign,
                    "dose_sd": float(dose),
                    **summarize_target(result, dim_idx, sign, args.intervention_bin),
                }
                entry["immediate_effect_random_null_percentile"] = percentile(
                    abs(entry["immediate_aligned_target_effect"]),
                    null_immediate[dim_idx][dose_idx],
                )
                entry["immediate_effect_random_null_empirical_p"] = empirical_p(
                    abs(entry["immediate_aligned_target_effect"]),
                    null_immediate[dim_idx][dose_idx],
                )
                entry["post_effect_random_null_percentile"] = percentile(
                    abs(entry["post_aligned_target_effect"]),
                    null_post[dim_idx][dose_idx],
                )
                entry["post_effect_random_null_empirical_p"] = empirical_p(
                    abs(entry["post_aligned_target_effect"]),
                    null_post[dim_idx][dose_idx],
                )
                summary_entries.append(entry)

    null_curves = [
        [np.asarray(curves, dtype=np.float32) for curves in dimension]
        for dimension in null_curves
    ]
    summary = {
        "intervention": (
            "Generator-state directions maximizing the shared decoder's selected "
            "behavior dimension, projected into the empirical state-PC subspace."
        ),
        "interpretation": (
            "These are targeted model-based interventions on decoded velocity "
            "dimensions, not identified biological causal variables."
        ),
        "selection_caveat": (
            "The directions are explicitly optimized using the behavior decoder, "
            "so their immediate decoded effect is expected by construction. "
            "Persistence, selectivity, dose response, and manifold plausibility "
            "are the informative dynamical results."
        ),
        "intervention_bin": args.intervention_bin,
        "n_trials": len(valid["gen_init"]),
        "n_random_null_directions": args.n_null,
        "direction_components": args.direction_components,
        "raw_gradient_norm_retained_after_projection": [
            float(value) for value in retained
        ],
        "target_direction_empirical_scales": [float(value) for value in target_scales],
        "results": summary_entries,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    np.savez_compressed(
        output_dir / "directions_and_null.npz",
        target_directions=target_directions,
        target_scales=np.asarray(target_scales),
        random_directions=random_directions,
        random_scales=np.asarray(random_scales),
        doses=doses,
        null_dim_0=np.stack(null_curves[0]),
        null_dim_1=np.stack(null_curves[1]),
    )
    save_behavior_effect_plot(
        target_results,
        null_curves,
        doses,
        args.intervention_bin,
        output_dir / "targeted_effects_vs_random_null.png",
    )
    save_selectivity_plot(summary_entries, output_dir / "targeted_dose_and_selectivity.png")
    print(f"Saved targeted behavior perturbations to {output_dir}")
    print(json.dumps(summary_entries, indent=2))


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
        "--output-dir", type=Path, default=Path("targeted_behavior_perturbation")
    )
    parser.add_argument("--intervention-bin", type=int, default=15)
    parser.add_argument("--doses", type=float, nargs="+", default=(0.25, 0.5, 1.0))
    parser.add_argument("--n-null", type=int, default=16)
    parser.add_argument("--direction-components", type=int, default=20)
    parser.add_argument("--manifold-components", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
