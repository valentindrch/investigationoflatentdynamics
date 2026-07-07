"""Keep individual LFADS posterior trajectory samples.

The existing posterior-sampling utility averages repeated samples. For studying
latent dynamics, we also need the individual sampled trajectories:

    posterior sample -> factors / generator states / rates -> optional spikes

This script conditions on real trials, samples LFADS posteriors repeatedly, and
saves the sampled rates/factors for downstream trajectory analysis.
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
from torch import nn
from tqdm import tqdm

from lfads_torch.datamodules import BasicDataModule
from lfads_torch.model import LFADS
from lfads_torch.modules.priors import MultivariateNormal
from lfads_torch.modules.readin_readout import FanInLinear
from lfads_torch.modules.recons import Poisson
from lfads_torch.tuples import SessionBatch


EPS = 1e-8


def send_to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, SessionBatch):
        return SessionBatch(*[send_to_device(item, device) for item in obj])
    if isinstance(obj, tuple):
        return tuple(send_to_device(item, device) for item in obj)
    if isinstance(obj, list):
        return [send_to_device(item, device) for item in obj]
    if isinstance(obj, dict):
        return {key: send_to_device(value, device) for key, value in obj.items()}
    return obj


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


def make_datamodule(data_path, batch_size):
    datamodule = BasicDataModule(
        datafile_pattern=str(data_path),
        batch_keys=["behavior"],
        attr_keys=[
            "psth",
            "train_cond_idx",
            "valid_cond_idx",
            "train_decode_mask",
            "valid_decode_mask",
        ],
        batch_size=batch_size,
    )
    datamodule.setup()
    return datamodule


def collect_split_batches(datamodule, split, device, max_trials=None):
    loader = datamodule.predict_dataloader()[0][split]
    batches = []
    observed = []
    behavior = []
    n_seen = 0
    for batch in loader:
        if max_trials is not None and n_seen >= max_trials:
            break
        session_batch, extra = batch
        n_take = session_batch.recon_data.shape[0]
        if max_trials is not None:
            n_take = min(n_take, max_trials - n_seen)
            session_batch = SessionBatch(*[tensor[:n_take] for tensor in session_batch])
            extra = tuple(tensor[:n_take] for tensor in extra)
        observed.append(session_batch.recon_data.detach().cpu().numpy().astype(np.float32))
        if len(extra) > 0:
            behavior.append(extra[0].detach().cpu().numpy().astype(np.float32))
        batches.append(send_to_device((session_batch, extra), device))
        n_seen += n_take
    observed = np.concatenate(observed, axis=0)
    behavior = np.concatenate(behavior, axis=0) if behavior else None
    return batches, observed, behavior


def sample_posteriors(model, batches, n_samples):
    rate_samples = []
    factor_samples = []
    gen_state_samples = []
    for _ in tqdm(range(n_samples), desc="posterior samples"):
        rate_batches = []
        factor_batches = []
        gen_state_batches = []
        with torch.no_grad():
            for batch in batches:
                output = model.predict_step({0: batch}, None, sample_posteriors=True)[0]
                rate_batches.append(output.output_params.detach().cpu().numpy().astype(np.float32))
                factor_batches.append(output.factors.detach().cpu().numpy().astype(np.float32))
                gen_state_batches.append(output.gen_states.detach().cpu().numpy().astype(np.float32))
        rate_samples.append(np.concatenate(rate_batches, axis=0))
        factor_samples.append(np.concatenate(factor_batches, axis=0))
        gen_state_samples.append(np.concatenate(gen_state_batches, axis=0))
    return (
        np.stack(rate_samples, axis=0),
        np.stack(factor_samples, axis=0),
        np.stack(gen_state_samples, axis=0),
    )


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


def save_rate_uncertainty_plot(observed, rate_samples, output_dir):
    obs_time = observed.mean(axis=(0, 2))
    # For plotting over time, keep sample x time.
    sample_time = rate_samples.mean(axis=(1, 3))
    low, high = np.percentile(sample_time, [2.5, 97.5], axis=0)
    mean = sample_time.mean(axis=0)
    time = np.arange(observed.shape[1])

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.fill_between(time, low, high, color="#54a24b", alpha=0.25, label="posterior 95%")
    ax.plot(time, mean, color="#54a24b", label="posterior mean rate")
    ax.plot(time, obs_time, color="#4c78a8", label="observed")
    ax.set_xlabel("time bin")
    ax.set_ylabel("population mean")
    ax.set_title("Posterior rate-sample uncertainty")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "posterior_rate_uncertainty.png", dpi=180)
    plt.close(fig)


def save_factor_sample_trajectories(factor_samples, output_dir, n_trials=8):
    mean, components, explained = pca_fit(
        factor_samples.mean(axis=0).reshape(-1, factor_samples.shape[-1]), 3
    )
    projected = pca_transform(factor_samples[:, :n_trials], mean, components)
    colors = plt.cm.tab10(np.linspace(0, 1, n_trials))

    fig, ax = plt.subplots(figsize=(7, 6))
    for trial_idx in range(n_trials):
        for sample_idx in range(projected.shape[0]):
            ax.plot(
                projected[sample_idx, trial_idx, :, 0],
                projected[sample_idx, trial_idx, :, 1],
                color=colors[trial_idx],
                alpha=0.18,
                linewidth=0.8,
            )
        mean_traj = projected[:, trial_idx].mean(axis=0)
        ax.plot(
            mean_traj[:, 0],
            mean_traj[:, 1],
            color=colors[trial_idx],
            linewidth=2.3,
        )
        ax.scatter(mean_traj[0, 0], mean_traj[0, 1], color=colors[trial_idx], s=18)
    ax.set_xlabel("factor PC1")
    ax.set_ylabel("factor PC2")
    ax.set_title("LFADS posterior factor trajectory samples")
    fig.tight_layout()
    fig.savefig(output_dir / "posterior_factor_samples.png", dpi=180)
    plt.close(fig)
    return explained


def save_rate_sample_trajectories(rate_samples, observed, output_dir, n_trials=8):
    mean, components, explained = pca_fit(
        rate_samples.mean(axis=0).reshape(-1, rate_samples.shape[-1]), 3
    )
    projected_samples = pca_transform(rate_samples[:, :n_trials], mean, components)
    projected_observed = pca_transform(observed[:n_trials], mean, components)
    colors = plt.cm.tab10(np.linspace(0, 1, n_trials))

    fig, ax = plt.subplots(figsize=(7, 6))
    for trial_idx in range(n_trials):
        ax.plot(
            projected_observed[trial_idx, :, 0],
            projected_observed[trial_idx, :, 1],
            color=colors[trial_idx],
            alpha=0.25,
            linewidth=1.0,
        )
        for sample_idx in range(projected_samples.shape[0]):
            ax.plot(
                projected_samples[sample_idx, trial_idx, :, 0],
                projected_samples[sample_idx, trial_idx, :, 1],
                color=colors[trial_idx],
                alpha=0.14,
                linewidth=0.8,
                linestyle=":",
            )
        mean_traj = projected_samples[:, trial_idx].mean(axis=0)
        ax.plot(
            mean_traj[:, 0],
            mean_traj[:, 1],
            color=colors[trial_idx],
            linewidth=2.2,
        )
    ax.set_xlabel("rate PC1")
    ax.set_ylabel("rate PC2")
    ax.set_title("Posterior rate trajectories: observed faint, samples dotted")
    fig.tight_layout()
    fig.savefig(output_dir / "posterior_rate_samples.png", dpi=180)
    plt.close(fig)
    return explained


def summarize_samples(observed, rate_samples, factor_samples, factor_explained, rate_explained):
    rate_mean = rate_samples.mean(axis=0)
    rate_std = rate_samples.std(axis=0)
    factor_std = factor_samples.std(axis=0)
    residual = observed - rate_mean
    return {
        "n_posterior_samples": int(rate_samples.shape[0]),
        "n_trials": int(rate_samples.shape[1]),
        "n_time_bins": int(rate_samples.shape[2]),
        "n_neurons": int(rate_samples.shape[3]),
        "observed_global_mean": float(observed.mean()),
        "posterior_rate_global_mean": float(rate_mean.mean()),
        "posterior_rate_global_std_mean": float(rate_std.mean()),
        "posterior_rate_global_std_median": float(np.median(rate_std)),
        "posterior_factor_std_mean": float(factor_std.mean()),
        "posterior_factor_std_median": float(np.median(factor_std)),
        "posterior_mean_residual_rmse": float(np.sqrt(np.mean(residual**2))),
        "posterior_mean_observed_corr": float(
            np.corrcoef(observed.ravel(), rate_mean.ravel())[0, 1]
        ),
        "factor_pca_explained": [float(value) for value in factor_explained],
        "rate_pca_explained": [float(value) for value in rate_explained],
    }


def run(args):
    output_dir = args.output_dir / args.split
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(args.ckpt_path, device)
    datamodule = make_datamodule(args.data_path, args.batch_size)
    batches, observed, behavior = collect_split_batches(
        datamodule, args.split, device, max_trials=args.max_trials
    )
    rate_samples, factor_samples, gen_state_samples = sample_posteriors(
        model, batches, args.n_samples
    )

    with h5py.File(output_dir / "posterior_trajectory_samples.h5", "w") as h5file:
        h5file.create_dataset("observed", data=observed, compression="gzip")
        h5file.create_dataset("rate_samples", data=rate_samples, compression="gzip")
        h5file.create_dataset("factor_samples", data=factor_samples, compression="gzip")
        h5file.create_dataset(
            "gen_state_samples", data=gen_state_samples, compression="gzip"
        )
        if behavior is not None:
            h5file.create_dataset("behavior", data=behavior, compression="gzip")

    save_rate_uncertainty_plot(observed, rate_samples, output_dir)
    factor_explained = save_factor_sample_trajectories(
        factor_samples, output_dir, n_trials=args.plot_trials
    )
    rate_explained = save_rate_sample_trajectories(
        rate_samples, observed, output_dir, n_trials=args.plot_trials
    )
    summary = summarize_samples(
        observed, rate_samples, factor_samples, factor_explained, rate_explained
    )
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved posterior trajectory samples to {output_dir}")
    print(
        "rate posterior std mean={posterior_rate_global_std_mean:.5f}, "
        "factor posterior std mean={posterior_factor_std_mean:.5f}, "
        "rate/observed corr={posterior_mean_observed_corr:.4f}".format(**summary)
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
        "--data-path",
        type=Path,
        default=Path("datasets") / "mc_maze-20ms-val.h5",
    )
    parser.add_argument("--split", default="valid", choices=("train", "valid"))
    parser.add_argument("--output-dir", type=Path, default=Path("posterior_trajectory_samples"))
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-trials", type=int, default=None)
    parser.add_argument("--plot-trials", type=int, default=8)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
