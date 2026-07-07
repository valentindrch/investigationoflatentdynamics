"""Roll the trained LFADS generator without using the encoder.

Two rollout modes are compared:

1. matched replay:
   use each trial's saved generator initial state and generator-input sequence.
2. recombined rollout:
   pair each initial state with another trial's generator-input sequence.

Matched replay verifies that the manual generator rollout is faithful. Recombined
rollouts create novel trajectories from empirically plausible LFADS ingredients.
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


def load_saved_outputs(h5_path, split):
    names = ("gen_init", "gen_inputs", "gen_states", "factors", "output_params")
    with h5py.File(h5_path, "r") as h5file:
        arrays = {
            name: h5file[f"{split}_{name}"][()].astype(np.float32) for name in names
        }
    return arrays


def rollout_generator(model, gen_init, gen_inputs, batch_size, device):
    factor_batches = []
    state_batches = []
    rate_batches = []
    gen_cell = model.decoder.rnn.cell.gen_cell
    factor_map = model.decoder.rnn.cell.fac_linear

    with torch.no_grad():
        for start in range(0, len(gen_init), batch_size):
            stop = min(start + batch_size, len(gen_init))
            state = torch.as_tensor(gen_init[start:stop], device=device)
            inputs = torch.as_tensor(gen_inputs[start:stop], device=device)
            states = []
            factors = []
            for time_idx in range(inputs.shape[1]):
                state = gen_cell(inputs[:, time_idx], state)
                factor = factor_map(state)
                states.append(state)
                factors.append(factor)
            states = torch.stack(states, dim=1)
            factors = torch.stack(factors, dim=1)
            raw_output = model.readout[0](factors)
            output_params = model.recon[0].reshape_output_params(raw_output)
            rates = model.recon[0].compute_means(output_params)

            state_batches.append(states.cpu().numpy().astype(np.float32))
            factor_batches.append(factors.cpu().numpy().astype(np.float32))
            rate_batches.append(rates.cpu().numpy().astype(np.float32))

    return {
        "gen_states": np.concatenate(state_batches),
        "factors": np.concatenate(factor_batches),
        "rates": np.concatenate(rate_batches),
    }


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


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def step_size(trajectories):
    return np.linalg.norm(np.diff(trajectories, axis=1), axis=2)


def scalar_stats(data):
    return {
        "mean": float(np.mean(data)),
        "std": float(np.std(data)),
        "min": float(np.min(data)),
        "max": float(np.max(data)),
    }


def manifold_diagnostics(reference_factors, generated_factors, pca_components=10):
    mean, components, explained = pca_fit(
        reference_factors.reshape(-1, reference_factors.shape[-1]), pca_components
    )
    reference_pca = pca_transform(reference_factors, mean, components).reshape(
        -1, pca_components
    )
    generated_pca = pca_transform(generated_factors, mean, components).reshape(
        -1, pca_components
    )
    neighbors = NearestNeighbors(n_neighbors=2).fit(reference_pca)
    reference_distances = neighbors.kneighbors(reference_pca)[0][:, 1]
    generated_distances = neighbors.kneighbors(
        generated_pca, n_neighbors=1
    )[0][:, 0]
    threshold = np.percentile(reference_distances, 95)
    return {
        "pca_explained_total": float(np.sum(explained)),
        "reference_nn_distance_mean": float(np.mean(reference_distances)),
        "reference_nn_distance_95": float(threshold),
        "generated_nn_distance_mean": float(np.mean(generated_distances)),
        "generated_nn_distance_95": float(np.percentile(generated_distances, 95)),
        "generated_states_within_reference_95_fraction": float(
            np.mean(generated_distances <= threshold)
        ),
    }


def save_factor_rollout_plot(reference, matched, recombined, path, n_trials=12):
    mean, components, _ = pca_fit(
        reference.reshape(-1, reference.shape[-1]), n_components=3
    )
    reference_pca = pca_transform(reference[:n_trials], mean, components)
    matched_pca = pca_transform(matched[:n_trials], mean, components)
    recombined_pca = pca_transform(recombined[:n_trials], mean, components)
    colors = plt.cm.tab20(np.linspace(0, 1, n_trials))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    for trial_idx, color in enumerate(colors):
        axes[0].plot(
            reference_pca[trial_idx, :, 0],
            reference_pca[trial_idx, :, 1],
            color=color,
            alpha=0.35,
            linewidth=1.0,
        )
        axes[0].plot(
            matched_pca[trial_idx, :, 0],
            matched_pca[trial_idx, :, 1],
            color=color,
            linewidth=2.0,
            linestyle="--",
        )
        axes[1].plot(
            reference_pca[trial_idx, :, 0],
            reference_pca[trial_idx, :, 1],
            color=color,
            alpha=0.25,
            linewidth=1.0,
        )
        axes[1].plot(
            recombined_pca[trial_idx, :, 0],
            recombined_pca[trial_idx, :, 1],
            color=color,
            linewidth=2.0,
        )
        axes[1].scatter(
            recombined_pca[trial_idx, 0, 0],
            recombined_pca[trial_idx, 0, 1],
            color=color,
            s=14,
        )
    axes[0].set_title("Matched replay: saved faint, rollout dashed")
    axes[1].set_title("Novel recombination: saved faint, generated solid")
    for ax in axes:
        ax.set_xlabel("factor PC1")
    axes[0].set_ylabel("factor PC2")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_rate_distribution_plot(reference, matched, recombined, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.linspace(
        0,
        np.percentile(np.concatenate([reference.ravel(), recombined.ravel()]), 99.5),
        80,
    )
    axes[0].hist(reference.ravel(), bins=bins, density=True, alpha=0.45, label="saved")
    axes[0].hist(matched.ravel(), bins=bins, density=True, alpha=0.45, label="matched")
    axes[0].hist(
        recombined.ravel(), bins=bins, density=True, alpha=0.45, label="recombined"
    )
    axes[0].set_xlabel("inferred rate")
    axes[0].set_ylabel("density")
    axes[0].set_title("Rate distributions")
    axes[0].legend(frameon=False)

    reference_time = reference.mean(axis=(0, 2))
    matched_time = matched.mean(axis=(0, 2))
    recombined_time = recombined.mean(axis=(0, 2))
    axes[1].plot(reference_time, label="saved", color="#4c78a8")
    axes[1].plot(matched_time, label="matched", color="#54a24b", linestyle="--")
    axes[1].plot(recombined_time, label="recombined", color="#f58518")
    axes[1].set_xlabel("time bin")
    axes[1].set_ylabel("population mean rate")
    axes[1].set_title("Population rate over time")
    axes[1].legend(frameon=False)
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
    saved = load_saved_outputs(args.h5_path, args.split)

    matched = rollout_generator(
        model, saved["gen_init"], saved["gen_inputs"], args.batch_size, device
    )

    rng = np.random.default_rng(args.seed)
    input_permutation = rng.permutation(len(saved["gen_inputs"]))
    # Avoid unchanged pairings so every recombined trajectory is genuinely new.
    while np.any(input_permutation == np.arange(len(input_permutation))):
        input_permutation = rng.permutation(len(saved["gen_inputs"]))
    recombined_inputs = saved["gen_inputs"][input_permutation]
    recombined = rollout_generator(
        model, saved["gen_init"], recombined_inputs, args.batch_size, device
    )

    summary = {
        "split": args.split,
        "n_trajectories": int(len(saved["gen_init"])),
        "rollout_definition": (
            "Matched replay uses saved gen_init + matching gen_inputs. "
            "Novel recombination uses saved gen_init + another trial's gen_inputs."
        ),
        "matched_replay": {
            "gen_state_rmse": rmse(saved["gen_states"], matched["gen_states"]),
            "gen_state_corr": corr(saved["gen_states"], matched["gen_states"]),
            "factor_rmse": rmse(saved["factors"], matched["factors"]),
            "factor_corr": corr(saved["factors"], matched["factors"]),
            "rate_rmse": rmse(saved["output_params"], matched["rates"]),
            "rate_corr": corr(saved["output_params"], matched["rates"]),
        },
        "saved_rates": scalar_stats(saved["output_params"]),
        "matched_rates": scalar_stats(matched["rates"]),
        "recombined_rates": scalar_stats(recombined["rates"]),
        "saved_factor_step_size": scalar_stats(step_size(saved["factors"])),
        "recombined_factor_step_size": scalar_stats(step_size(recombined["factors"])),
        "recombined_factor_manifold": manifold_diagnostics(
            saved["factors"], recombined["factors"]
        ),
    }

    with h5py.File(output_dir / "free_generator_rollouts.h5", "w") as h5file:
        h5file.create_dataset("input_permutation", data=input_permutation)
        for prefix, arrays in (("matched", matched), ("recombined", recombined)):
            for name, array in arrays.items():
                h5file.create_dataset(
                    f"{prefix}_{name}", data=array, compression="gzip"
                )

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_factor_rollout_plot(
        saved["factors"],
        matched["factors"],
        recombined["factors"],
        output_dir / "factor_rollouts.png",
        n_trials=min(args.plot_trials, len(saved["factors"])),
    )
    save_rate_distribution_plot(
        saved["output_params"],
        matched["rates"],
        recombined["rates"],
        output_dir / "rate_rollouts.png",
    )

    print(f"Saved free generator rollouts to {output_dir}")
    print(
        "matched factor corr={factor_corr:.4f}, matched rate corr={rate_corr:.4f}, "
        "recombined on-manifold fraction={on_manifold:.4f}".format(
            factor_corr=summary["matched_replay"]["factor_corr"],
            rate_corr=summary["matched_replay"]["rate_corr"],
            on_manifold=summary["recombined_factor_manifold"][
                "generated_states_within_reference_95_fraction"
            ],
        )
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
    parser.add_argument("--output-dir", type=Path, default=Path("free_generator_rollouts"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--plot-trials", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
