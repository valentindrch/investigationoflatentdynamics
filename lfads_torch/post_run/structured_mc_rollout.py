"""Structured Monte Carlo sampling of LFADS generator rollouts.

For each validation trial, keep its generator initial state and repeatedly pair
it with generator-input sequences chosen using three strategies:

1. same_condition: another trial from the same task condition
2. nearest_initial: a trial with a nearby generator initial state
3. random: an arbitrary trial, used as a control

Generated trajectories are evaluated for latent-manifold proximity, rate
realism, smoothness, and condition preservation.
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
from sklearn.neighbors import NearestNeighbors
from torch import nn

from lfads_torch.model import LFADS
from lfads_torch.modules.priors import MultivariateNormal
from lfads_torch.modules.readin_readout import FanInLinear
from lfads_torch.modules.recons import Poisson


EPS = 1e-8
STRATEGIES = ("same_condition", "nearest_initial", "random")


def load_model(ckpt_path, device):
    model = LFADS.load_from_checkpoint(
        ckpt_path,
        reconstruction=nn.ModuleList([Poisson()]),
        ic_prior=MultivariateNormal(mean=0, variance=0.1, shape=64),
        readin=nn.ModuleList([nn.Identity()]),
        readout=nn.ModuleList([FanInLinear(in_features=100, out_features=182)]),
    )
    model = model.to(device)
    model.eval()
    return model


def load_data(h5_path, split):
    names = ("gen_init", "gen_inputs", "factors", "output_params")
    with h5py.File(h5_path, "r") as h5file:
        arrays = {
            name: h5file[f"{split}_{name}"][()].astype(np.float32) for name in names
        }
        cond_idx = h5file[f"{split}_cond_idx"][()]
    arrays["labels"] = condition_labels(cond_idx, len(arrays["gen_init"]))
    return arrays


def condition_labels(cond_idx, n_trials):
    labels = np.full(n_trials, -1, dtype=np.int32)
    for cond_id, trial_indices in enumerate(cond_idx):
        labels[np.asarray(trial_indices, dtype=int)] = cond_id
    return labels


def rollout_generator(model, gen_init, gen_inputs, batch_size, device):
    factor_batches = []
    rate_batches = []
    gen_cell = model.decoder.rnn.cell.gen_cell
    factor_map = model.decoder.rnn.cell.fac_linear

    with torch.no_grad():
        for start in range(0, len(gen_init), batch_size):
            stop = min(start + batch_size, len(gen_init))
            state = torch.as_tensor(gen_init[start:stop], device=device)
            inputs = torch.as_tensor(gen_inputs[start:stop], device=device)
            factors = []
            for time_idx in range(inputs.shape[1]):
                state = gen_cell(inputs[:, time_idx], state)
                factors.append(factor_map(state))
            factors = torch.stack(factors, dim=1)
            raw_output = model.readout[0](factors)
            output_params = model.recon[0].reshape_output_params(raw_output)
            rates = model.recon[0].compute_means(output_params)
            factor_batches.append(factors.cpu().numpy().astype(np.float32))
            rate_batches.append(rates.cpu().numpy().astype(np.float32))
    return np.concatenate(factor_batches), np.concatenate(rate_batches)


def pca_fit(matrix, n_components):
    mean = matrix.mean(axis=0, keepdims=True)
    centered = matrix - mean
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    eigvals = singular_values**2 / max(matrix.shape[0] - 1, 1)
    explained = eigvals / eigvals.sum()
    return mean, vt[:n_components], explained[:n_components]


def pca_transform(data, mean, components):
    flat = data.reshape(-1, data.shape[-1])
    projected = (flat - mean) @ components.T
    return projected.reshape(*data.shape[:-1], components.shape[0])


def build_pairings(gen_init, labels, n_samples, seed, nearest_pool=20):
    rng = np.random.default_rng(seed)
    n_trials = len(gen_init)
    all_indices = np.arange(n_trials)
    nearest_model = NearestNeighbors(n_neighbors=min(nearest_pool + 1, n_trials))
    nearest_model.fit(gen_init)
    nearest_indices = nearest_model.kneighbors(gen_init, return_distance=False)[:, 1:]

    pairings = {strategy: np.empty((n_samples, n_trials), dtype=np.int32) for strategy in STRATEGIES}
    for sample_idx in range(n_samples):
        for trial_idx in range(n_trials):
            same_condition = all_indices[(labels == labels[trial_idx]) & (all_indices != trial_idx)]
            if len(same_condition) == 0:
                same_condition = all_indices[all_indices != trial_idx]
            pairings["same_condition"][sample_idx, trial_idx] = rng.choice(same_condition)
            pairings["nearest_initial"][sample_idx, trial_idx] = rng.choice(
                nearest_indices[trial_idx]
            )
            random_pool = all_indices[all_indices != trial_idx]
            pairings["random"][sample_idx, trial_idx] = rng.choice(random_pool)
    return pairings


def fit_reference_geometry(reference_factors, labels, pca_components):
    mean, components, explained = pca_fit(
        reference_factors.reshape(-1, reference_factors.shape[-1]), pca_components
    )
    reference_pca = pca_transform(reference_factors, mean, components)
    reference_centers = reference_pca.mean(axis=1)
    neighbors = NearestNeighbors(n_neighbors=2).fit(reference_centers)
    reference_nn = neighbors.kneighbors(reference_centers)[0][:, 1]
    conditions = sorted(np.unique(labels))
    condition_centroids = np.stack(
        [reference_pca[labels == cond].mean(axis=(0, 1)) for cond in conditions]
    )
    condition_mean_trajectories = np.stack(
        [reference_pca[labels == cond].mean(axis=0) for cond in conditions]
    )
    condition_trajectory_sums = np.stack(
        [reference_pca[labels == cond].sum(axis=0) for cond in conditions]
    )
    condition_counts = np.array(
        [np.sum(labels == cond) for cond in conditions], dtype=np.int32
    )
    return {
        "mean": mean,
        "components": components,
        "explained": explained,
        "reference_pca": reference_pca,
        "reference_centers": reference_centers,
        "neighbors": neighbors,
        "nn_threshold": np.percentile(reference_nn, 95),
        "condition_centroids": condition_centroids,
        "condition_mean_trajectories": condition_mean_trajectories,
        "condition_trajectory_sums": condition_trajectory_sums,
        "condition_counts": condition_counts,
    }


def evaluate_rollout(factors, rates, intended_labels, geometry, reference_rates):
    factor_pca = pca_transform(factors, geometry["mean"], geometry["components"])
    trajectory_centers = factor_pca.mean(axis=1)
    neighbor_distances, neighbor_indices = geometry["neighbors"].kneighbors(
        trajectory_centers, n_neighbors=2
    )
    source_indices = np.arange(len(factors))
    nearest_is_source = neighbor_indices[:, 0] == source_indices
    distances = np.where(
        nearest_is_source, neighbor_distances[:, 1], neighbor_distances[:, 0]
    )
    centroid_distances = np.linalg.norm(
        trajectory_centers[:, None, :] - geometry["condition_centroids"][None, :, :],
        axis=2,
    )
    loo_intended_trajectories = (
        geometry["condition_trajectory_sums"][intended_labels] - geometry["reference_pca"]
    ) / (geometry["condition_counts"][intended_labels, None, None] - 1)
    loo_intended_centers = loo_intended_trajectories.mean(axis=1)
    centroid_distances[source_indices, intended_labels] = np.linalg.norm(
        trajectory_centers - loo_intended_centers, axis=1
    )
    predicted_conditions = np.argmin(centroid_distances, axis=1)
    trajectory_distances = np.sqrt(
        np.mean(
            (
                factor_pca[:, None, :, :]
                - geometry["condition_mean_trajectories"][None, :, :, :]
            )
            ** 2,
            axis=(2, 3),
        )
    )
    loo_intended_distances = np.sqrt(
        np.mean((factor_pca - loo_intended_trajectories) ** 2, axis=(1, 2))
    )
    trajectory_distances[source_indices, intended_labels] = loo_intended_distances
    temporal_predicted_conditions = np.argmin(trajectory_distances, axis=1)
    step_sizes = np.linalg.norm(np.diff(factors, axis=1), axis=2)
    return {
        "on_manifold_fraction": float(np.mean(distances <= geometry["nn_threshold"])),
        "nn_distance_mean": float(np.mean(distances)),
        "nn_distance_95": float(np.percentile(distances, 95)),
        "center_condition_preservation": float(
            np.mean(predicted_conditions == intended_labels)
        ),
        "temporal_condition_preservation": float(
            np.mean(temporal_predicted_conditions == intended_labels)
        ),
        "intended_condition_trajectory_rmse": float(
            np.mean(loo_intended_distances)
        ),
        "factor_step_mean": float(np.mean(step_sizes)),
        "factor_step_std": float(np.std(step_sizes)),
        "rate_mean": float(np.mean(rates)),
        "rate_std": float(np.std(rates)),
        "rate_mean_abs_difference": float(
            np.mean(np.abs(rates.mean(axis=(1, 2)) - reference_rates.mean(axis=(1, 2))))
        ),
    }


def reference_condition_baseline(labels, geometry):
    source_indices = np.arange(len(labels))
    reference_pca = geometry["reference_pca"]
    trajectory_centers = reference_pca.mean(axis=1)
    loo_intended_trajectories = (
        geometry["condition_trajectory_sums"][labels] - reference_pca
    ) / (geometry["condition_counts"][labels, None, None] - 1)
    loo_intended_centers = loo_intended_trajectories.mean(axis=1)

    center_distances = np.linalg.norm(
        trajectory_centers[:, None, :] - geometry["condition_centroids"][None, :, :],
        axis=2,
    )
    center_distances[source_indices, labels] = np.linalg.norm(
        trajectory_centers - loo_intended_centers, axis=1
    )

    temporal_distances = np.sqrt(
        np.mean(
            (
                reference_pca[:, None, :, :]
                - geometry["condition_mean_trajectories"][None, :, :, :]
            )
            ** 2,
            axis=(2, 3),
        )
    )
    loo_intended_distances = np.sqrt(
        np.mean((reference_pca - loo_intended_trajectories) ** 2, axis=(1, 2))
    )
    temporal_distances[source_indices, labels] = loo_intended_distances
    return {
        "center_condition_preservation": float(
            np.mean(np.argmin(center_distances, axis=1) == labels)
        ),
        "temporal_condition_preservation": float(
            np.mean(np.argmin(temporal_distances, axis=1) == labels)
        ),
        "intended_condition_trajectory_rmse": float(
            np.mean(loo_intended_distances)
        ),
    }


def aggregate_metrics(metrics):
    keys = metrics[0].keys()
    return {
        key: {
            "mean": float(np.mean([metric[key] for metric in metrics])),
            "lower_95": float(np.percentile([metric[key] for metric in metrics], 2.5)),
            "upper_95": float(np.percentile([metric[key] for metric in metrics], 97.5)),
        }
        for key in keys
    }


def save_strategy_comparison(summary, path):
    metrics = (
        "on_manifold_fraction",
        "temporal_condition_preservation",
        "nn_distance_mean",
        "intended_condition_trajectory_rmse",
    )
    titles = (
        "On-manifold fraction",
        "Temporal condition preservation",
        "Mean manifold distance",
        "Intended-condition trajectory RMSE",
    )
    colors = {"same_condition": "#54a24b", "nearest_initial": "#4c78a8", "random": "#e45756"}

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, metric, title in zip(axes.ravel(), metrics, titles):
        means = [summary[strategy][metric]["mean"] for strategy in STRATEGIES]
        lows = [summary[strategy][metric]["lower_95"] for strategy in STRATEGIES]
        highs = [summary[strategy][metric]["upper_95"] for strategy in STRATEGIES]
        x = np.arange(len(STRATEGIES))
        ax.bar(x, means, color=[colors[strategy] for strategy in STRATEGIES])
        ax.errorbar(
            x,
            means,
            yerr=[np.array(means) - np.array(lows), np.array(highs) - np.array(means)],
            fmt="none",
            color="black",
            linewidth=1,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(["same condition", "near initial", "random"], rotation=15)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_example_trajectories(reference, examples, geometry, path, n_trials):
    reference_pca = pca_transform(reference[:n_trials], geometry["mean"], geometry["components"])
    colors = plt.cm.tab10(np.linspace(0, 1, n_trials))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)
    for ax, strategy in zip(axes, STRATEGIES):
        generated_pca = pca_transform(
            examples[strategy][:n_trials], geometry["mean"], geometry["components"]
        )
        for trial_idx, color in enumerate(colors):
            ax.plot(
                reference_pca[trial_idx, :, 0],
                reference_pca[trial_idx, :, 1],
                color=color,
                alpha=0.22,
                linewidth=1,
            )
            ax.plot(
                generated_pca[trial_idx, :, 0],
                generated_pca[trial_idx, :, 1],
                color=color,
                linewidth=2,
            )
        ax.set_title(strategy.replace("_", " "))
        ax.set_xlabel("factor PC1")
    axes[0].set_ylabel("factor PC2")
    fig.suptitle("Structured novel rollouts: reference faint, generated solid")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(args):
    output_dir = args.output_dir / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = load_model(args.ckpt_path, device)
    data = load_data(args.h5_path, args.split)
    pairings = build_pairings(
        data["gen_init"], data["labels"], args.n_samples, args.seed, args.nearest_pool
    )
    geometry = fit_reference_geometry(
        data["factors"], data["labels"], args.pca_components
    )

    all_metrics = {strategy: [] for strategy in STRATEGIES}
    examples = {}
    with h5py.File(output_dir / "structured_mc_rollouts.h5", "w") as h5file:
        h5file.create_dataset("labels", data=data["labels"])
        for strategy in STRATEGIES:
            h5file.create_dataset(f"{strategy}_pairings", data=pairings[strategy])
            strategy_group = h5file.create_group(strategy)
            for sample_idx in range(args.n_samples):
                selected_inputs = data["gen_inputs"][pairings[strategy][sample_idx]]
                factors, rates = rollout_generator(
                    model,
                    data["gen_init"],
                    selected_inputs,
                    args.batch_size,
                    device,
                )
                all_metrics[strategy].append(
                    evaluate_rollout(
                        factors,
                        rates,
                        data["labels"],
                        geometry,
                        data["output_params"],
                    )
                )
                if sample_idx == 0:
                    examples[strategy] = factors
                    strategy_group.create_dataset(
                        "example_factors", data=factors, compression="gzip"
                    )
                    strategy_group.create_dataset(
                        "example_rates", data=rates, compression="gzip"
                    )

    summary = {
        "split": args.split,
        "n_trials": int(len(data["gen_init"])),
        "n_samples_per_strategy": int(args.n_samples),
        "leave_one_out_reference_ceiling": reference_condition_baseline(
            data["labels"], geometry
        ),
        "strategies": {strategy: aggregate_metrics(all_metrics[strategy]) for strategy in STRATEGIES},
        "reference_factor_pca_explained_total": float(np.sum(geometry["explained"])),
        "reference_manifold_nn_95_threshold": float(geometry["nn_threshold"]),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_strategy_comparison(summary["strategies"], output_dir / "strategy_comparison.png")
    save_example_trajectories(
        data["factors"],
        examples,
        geometry,
        output_dir / "strategy_trajectory_examples.png",
        min(args.plot_trials, len(data["factors"])),
    )

    print(f"Saved structured MC rollouts to {output_dir}")
    for strategy in STRATEGIES:
        metrics = summary["strategies"][strategy]
        print(
            f"{strategy}: on-manifold={metrics['on_manifold_fraction']['mean']:.3f}, "
            f"temporal-condition-preservation="
            f"{metrics['temporal_condition_preservation']['mean']:.3f}"
        )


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
        "--h5-path",
        type=Path,
        default=Path("lfads_output") / "mc_maze-20ms-val.h5",
    )
    parser.add_argument("--split", default="valid", choices=("train", "valid"))
    parser.add_argument("--output-dir", type=Path, default=Path("structured_mc_rollouts"))
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--nearest-pool", type=int, default=20)
    parser.add_argument("--pca-components", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--plot-trials", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
