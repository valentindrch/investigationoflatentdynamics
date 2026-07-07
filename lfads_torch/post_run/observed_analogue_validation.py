"""Validate targeted LFADS perturbations against real observed analogues.

For each perturbed validation trial, select real training trials using observed
behavior only. Then test whether the perturbed LFADS factor trajectory moves
closer to the selected real neural trajectories than its matched baseline does.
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


def load_observed_metadata(h5_path):
    with h5py.File(h5_path, "r") as h5file:
        output = {}
        for split in ("train", "valid"):
            behavior = h5file[f"{split}_behavior"][()].astype(np.float32)
            decode_mask = h5file[f"{split}_decode_mask"][()].astype(bool).ravel()
            labels = np.full(len(behavior), -1, dtype=np.int32)
            for condition, indices in enumerate(h5file[f"{split}_cond_idx"][()]):
                labels[np.asarray(indices, dtype=int)] = condition
            output[split] = {
                "behavior": behavior,
                "decode_mask": decode_mask,
                "labels": labels,
            }
    return output


def generate_perturbed(model, valid, direction, scale, dose, intervention_bin, device, batch_size):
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


def standardized_behavior_vectors(train_behavior, values, window):
    reference = train_behavior[:, window]
    mean = reference.reshape(-1, reference.shape[-1]).mean(axis=0)
    scale = reference.reshape(-1, reference.shape[-1]).std(axis=0) + 1e-8
    return ((values[:, window] - mean) / scale).reshape(len(values), -1)


def neural_vectors(train_factors, baseline_factors, perturbed_factors, window, n_components):
    pca = PCA(
        n_components=n_components,
        whiten=True,
        svd_solver="randomized",
        random_state=0,
    ).fit(train_factors.reshape(-1, train_factors.shape[-1]))

    def transform(values):
        projected = pca.transform(values[:, window].reshape(-1, values.shape[-1]))
        return projected.reshape(len(values), -1)

    return pca, transform(train_factors), transform(baseline_factors), transform(perturbed_factors)


def select_analogues(
    train_behavior,
    source_behavior,
    desired_behavior,
    target_dim,
    sign,
    match_window,
    target_window,
    k,
):
    train_vectors = standardized_behavior_vectors(train_behavior, train_behavior, match_window)
    desired_vectors = standardized_behavior_vectors(train_behavior, desired_behavior, match_window)
    train_target = train_behavior[:, target_window, target_dim].mean(axis=1)
    source_target = source_behavior[:, target_window, target_dim].mean(axis=1)
    indices = np.empty((len(source_behavior), k), dtype=np.int32)
    for trial_idx in range(len(source_behavior)):
        candidates = np.flatnonzero(sign * (train_target - source_target[trial_idx]) > 0)
        if len(candidates) < k:
            candidates = np.arange(len(train_behavior))
        distances = np.mean(
            (train_vectors[candidates] - desired_vectors[trial_idx]) ** 2, axis=1
        )
        indices[trial_idx] = candidates[np.argpartition(distances, k - 1)[:k]]
    return indices, train_vectors, desired_vectors


def row_cosine(a, b):
    return np.sum(a * b, axis=1) / (
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-8
    )


def evaluate_analogues(
    train_behavior,
    source_behavior,
    desired_behavior,
    train_neural,
    baseline_neural,
    perturbed_neural,
    train_labels,
    source_labels,
    target_dim,
    sign,
    match_window,
    target_window,
    k,
    n_null,
    rng,
):
    analogue_indices, train_behavior_vectors, desired_vectors = select_analogues(
        train_behavior,
        source_behavior,
        desired_behavior,
        target_dim,
        sign,
        match_window,
        target_window,
        k,
    )
    analogue_neural = train_neural[analogue_indices].mean(axis=1)
    analogue_behavior = train_behavior_vectors[analogue_indices].mean(axis=1)
    baseline_distance = np.sqrt(np.mean((baseline_neural - analogue_neural) ** 2, axis=1))
    perturbed_distance = np.sqrt(np.mean((perturbed_neural - analogue_neural) ** 2, axis=1))
    improvement = baseline_distance - perturbed_distance
    actual_change = perturbed_neural - baseline_neural
    analogue_change = analogue_neural - baseline_neural
    alignment = row_cosine(actual_change, analogue_change)
    behavior_target_distance = np.sqrt(
        np.mean((desired_vectors - analogue_behavior) ** 2, axis=1)
    )

    target_condition = np.asarray(
        [
            np.bincount(train_labels[indices], minlength=np.max(train_labels) + 1).argmax()
            for indices in analogue_indices
        ]
    )

    train_target = train_behavior[:, target_window, target_dim].mean(axis=1)
    source_target = source_behavior[:, target_window, target_dim].mean(axis=1)
    null_improvements = []
    null_alignments = []
    for _ in range(n_null):
        random_indices = np.empty_like(analogue_indices)
        for trial_idx in range(len(source_behavior)):
            candidates = np.flatnonzero(sign * (train_target - source_target[trial_idx]) > 0)
            if len(candidates) < k:
                candidates = np.arange(len(train_behavior))
            random_indices[trial_idx] = rng.choice(candidates, size=k, replace=False)
        random_neural = train_neural[random_indices].mean(axis=1)
        random_baseline_distance = np.sqrt(
            np.mean((baseline_neural - random_neural) ** 2, axis=1)
        )
        random_perturbed_distance = np.sqrt(
            np.mean((perturbed_neural - random_neural) ** 2, axis=1)
        )
        null_improvements.append(np.mean(random_baseline_distance - random_perturbed_distance))
        null_alignments.append(np.mean(row_cosine(actual_change, random_neural - baseline_neural)))

    null_improvements = np.asarray(null_improvements)
    null_alignments = np.asarray(null_alignments)
    summary = {
        "mean_neural_distance_improvement": float(np.mean(improvement)),
        "median_neural_distance_improvement": float(np.median(improvement)),
        "fraction_trials_neural_distance_improved": float(np.mean(improvement > 0)),
        "mean_neural_direction_alignment": float(np.mean(alignment)),
        "median_neural_direction_alignment": float(np.median(alignment)),
        "mean_behavior_distance_to_real_analogues": float(np.mean(behavior_target_distance)),
        "fraction_target_analogue_condition_differs": float(np.mean(target_condition != source_labels)),
        "random_analogue_improvement_mean": float(np.mean(null_improvements)),
        "random_analogue_improvement_95": [
            float(value) for value in np.percentile(null_improvements, (2.5, 97.5))
        ],
        "improvement_random_null_empirical_p": float(
            (1 + np.sum(null_improvements >= np.mean(improvement))) / (n_null + 1)
        ),
        "random_analogue_alignment_mean": float(np.mean(null_alignments)),
        "random_analogue_alignment_95": [
            float(value) for value in np.percentile(null_alignments, (2.5, 97.5))
        ],
        "alignment_random_null_empirical_p": float(
            (1 + np.sum(null_alignments >= np.mean(alignment))) / (n_null + 1)
        ),
    }
    arrays = {
        "analogue_indices": analogue_indices,
        "analogue_neural": analogue_neural,
        "baseline_distance": baseline_distance,
        "perturbed_distance": perturbed_distance,
        "improvement": improvement,
        "alignment": alignment,
        "null_improvements": null_improvements,
        "null_alignments": null_alignments,
    }
    return summary, arrays


def save_summary_plot(results, path):
    labels = []
    improvements = []
    improvement_null = []
    alignments = []
    alignment_null = []
    fractions = []
    for key, result in results.items():
        dim_idx, sign = key
        labels.append(f"dim {dim_idx}\n{'increase' if sign == 1 else 'decrease'}")
        improvements.append(result["summary"]["mean_neural_distance_improvement"])
        improvement_null.append(result["arrays"]["null_improvements"])
        alignments.append(result["summary"]["mean_neural_direction_alignment"])
        alignment_null.append(result["arrays"]["null_alignments"])
        fractions.append(result["summary"]["fraction_trials_neural_distance_improved"])
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].bar(x, improvements, color="#4c78a8")
    axes[0].errorbar(
        x,
        [np.mean(values) for values in improvement_null],
        yerr=[
            [
                np.mean(values) - np.percentile(values, 2.5)
                for values in improvement_null
            ],
            [
                np.percentile(values, 97.5) - np.mean(values)
                for values in improvement_null
            ],
        ],
        fmt="o",
        color="black",
        label="random analogue null",
    )
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Movement toward real neural analogues")
    axes[0].set_ylabel("baseline distance - perturbed distance")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].bar(x, alignments, color="#54a24b")
    axes[1].errorbar(
        x,
        [np.mean(values) for values in alignment_null],
        yerr=[
            [np.mean(values) - np.percentile(values, 2.5) for values in alignment_null],
            [np.percentile(values, 97.5) - np.mean(values) for values in alignment_null],
        ],
        fmt="o",
        color="black",
    )
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Alignment with real neural change")
    axes[1].set_ylabel("cosine alignment")
    axes[2].bar(x, fractions, color="#f58518")
    axes[2].axhline(0.5, color="black", linestyle=":", linewidth=1)
    axes[2].set_ylim(0, 1)
    axes[2].set_title("Trial-level consistency")
    axes[2].set_ylabel("fraction closer after perturbation")
    for ax in axes:
        ax.set_xticks(x, labels)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_examples(
    results,
    train_behavior,
    source_behavior,
    desired_behaviors,
    train_factors,
    baseline_factors,
    perturbed_factors,
    target_window,
    path,
):
    pca = PCA(n_components=2, svd_solver="randomized", random_state=0).fit(
        train_factors.reshape(-1, train_factors.shape[-1])
    )
    fig, axes = plt.subplots(4, 2, figsize=(13, 15))
    for row_idx, ((dim_idx, sign), result) in enumerate(results.items()):
        trial_idx = int(np.argmax(result["arrays"]["improvement"]))
        analogue_indices = result["arrays"]["analogue_indices"][trial_idx]
        analogue_behavior = train_behavior[analogue_indices].mean(axis=0)
        source_factor = pca.transform(baseline_factors[trial_idx])
        perturbed_factor = pca.transform(perturbed_factors[(dim_idx, sign)][trial_idx])
        analogue_factor = pca.transform(train_factors[analogue_indices].mean(axis=0))
        axes[row_idx, 0].plot(
            source_behavior[trial_idx, :, dim_idx], color="black", label="observed source"
        )
        axes[row_idx, 0].plot(
            desired_behaviors[(dim_idx, sign)][trial_idx, :, dim_idx],
            color="#e45756",
            linestyle="--",
            label="model-implied target",
        )
        axes[row_idx, 0].plot(
            analogue_behavior[:, dim_idx],
            color="#54a24b",
            label="real analogue mean",
        )
        axes[row_idx, 0].axvspan(
            target_window.start, target_window.stop - 1, color="#bab0ac", alpha=0.15
        )
        axes[row_idx, 0].set_title(
            f"Dim {dim_idx} {'increase' if sign == 1 else 'decrease'}: behavior"
        )
        axes[row_idx, 0].set_xlabel("time bin")
        axes[row_idx, 0].set_ylabel("velocity")
        axes[row_idx, 1].plot(
            source_factor[:, 0], source_factor[:, 1], color="black", alpha=0.5, label="baseline"
        )
        axes[row_idx, 1].plot(
            perturbed_factor[:, 0],
            perturbed_factor[:, 1],
            color="#e45756",
            linestyle="--",
            label="perturbed",
        )
        axes[row_idx, 1].plot(
            analogue_factor[:, 0], analogue_factor[:, 1], color="#54a24b", label="real analogue"
        )
        axes[row_idx, 1].set_title("Factor trajectory")
        axes[row_idx, 1].set_xlabel("factor PC1")
        axes[row_idx, 1].set_ylabel("factor PC2")
        if row_idx == 0:
            axes[row_idx, 0].legend(frameon=False, fontsize=8)
            axes[row_idx, 1].legend(frameon=False, fontsize=8)
    fig.suptitle("Examples where targeted perturbations approach real observed analogues")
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
    metadata = load_observed_metadata(args.h5_path)
    decoder = load_shared_decoder(args.decoder_path)
    baseline = rollout(
        model, data["valid"]["gen_init"], data["valid"]["gen_inputs"], device, args.batch_size
    )
    baseline_decoded = decode_behavior(baseline["factors"], decoder)
    train_behavior = metadata["train"]["behavior"]
    source_behavior = metadata["valid"]["behavior"]
    target_window = slice(
        args.intervention_bin, min(args.intervention_bin + args.window_bins, 35)
    )
    match_window = slice(
        max(0, args.intervention_bin - args.pre_bins),
        target_window.stop,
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

    rng = np.random.default_rng(args.seed)
    results = {}
    desired_behaviors = {}
    perturbed_factors = {}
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
            perturbed_decoded = decode_behavior(perturbed["factors"], decoder)
            desired_behavior = source_behavior + (perturbed_decoded - baseline_decoded)
            desired_behaviors[(dim_idx, sign)] = desired_behavior
            perturbed_factors[(dim_idx, sign)] = perturbed["factors"]
            _, train_neural, baseline_neural, perturbed_neural = neural_vectors(
                data["train"]["factors"],
                baseline["factors"],
                perturbed["factors"],
                target_window,
                args.neural_components,
            )
            summary, arrays = evaluate_analogues(
                train_behavior,
                source_behavior,
                desired_behavior,
                train_neural,
                baseline_neural,
                perturbed_neural,
                metadata["train"]["labels"],
                metadata["valid"]["labels"],
                dim_idx,
                sign,
                match_window,
                target_window,
                args.k_analogues,
                args.n_null,
                rng,
            )
            results[(dim_idx, sign)] = {"summary": summary, "arrays": arrays}

    summary = {
        "definition": (
            "Real training trials are selected using observed behavior only. "
            "Neural validation then asks whether perturbed validation factors "
            "move closer to those behavior-selected real neural trajectories."
        ),
        "intervention_bin": args.intervention_bin,
        "behavior_match_window_bins": [match_window.start, match_window.stop],
        "post_intervention_evaluation_window_bins": [
            target_window.start,
            target_window.stop,
        ],
        "dose_sd": args.dose,
        "k_real_analogues": args.k_analogues,
        "n_random_analogue_nulls": args.n_null,
        "neural_representation": f"whitened train-factor PCA, {args.neural_components} components",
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
        output_dir / "analogue_results.npz",
        **{
            f"dim{dim_idx}_sign{sign}_{name}": value
            for (dim_idx, sign), result in results.items()
            for name, value in result["arrays"].items()
        },
    )
    save_summary_plot(results, output_dir / "analogue_validation_summary.png")
    save_examples(
        results,
        train_behavior,
        source_behavior,
        desired_behaviors,
        data["train"]["factors"],
        baseline["factors"],
        perturbed_factors,
        target_window,
        output_dir / "analogue_examples.png",
    )
    print(f"Saved observed-analogue validation to {output_dir}")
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
    parser.add_argument(
        "--h5-path", type=Path, default=Path("lfads_output") / "mc_maze-20ms-val.h5"
    )
    parser.add_argument(
        "--decoder-path",
        type=Path,
        default=Path("behavior_decoder") / "decoder_parameters.npz",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("observed_analogue_validation")
    )
    parser.add_argument("--intervention-bin", type=int, default=15)
    parser.add_argument("--window-bins", type=int, default=10)
    parser.add_argument("--pre-bins", type=int, default=10)
    parser.add_argument("--dose", type=float, default=0.5)
    parser.add_argument("--k-analogues", type=int, default=5)
    parser.add_argument("--n-null", type=int, default=100)
    parser.add_argument("--direction-components", type=int, default=20)
    parser.add_argument("--neural-components", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
