"""Monte Carlo validation of LFADS inferred rates and trajectories.

This script uses saved LFADS posterior means to simulate spike-count time series:

    y_sim ~ Poisson(output_params)

It then compares simulated data with observed data at two levels:
1. firing-rate / spike-count statistics
2. low-dimensional neural trajectory geometry
"""

from argparse import ArgumentParser
from pathlib import Path
import json

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


EPS = 1e-8


def load_split(h5_path, split):
    with h5py.File(h5_path, "r") as h5file:
        observed = h5file[f"{split}_recon_data"][()].astype(np.float32)
        rates = h5file[f"{split}_output_params"][()].astype(np.float32)
        factors = h5file[f"{split}_factors"][()].astype(np.float32)
        cond_idx = h5file[f"{split}_cond_idx"][()] if f"{split}_cond_idx" in h5file else None
    return observed, rates, factors, cond_idx


def condition_labels_from_indices(cond_idx, n_trials):
    labels = np.full(n_trials, -1, dtype=int)
    if cond_idx is None:
        return labels
    for cond_id, trial_indices in enumerate(cond_idx):
        labels[np.asarray(trial_indices, dtype=int)] = cond_id
    return labels


def pca_fit(matrix, n_components):
    mean = matrix.mean(axis=0, keepdims=True)
    centered = matrix - mean
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:n_components]
    eigvals = singular_values**2 / max(matrix.shape[0] - 1, 1)
    explained = eigvals / eigvals.sum()
    return mean, components, explained[:n_components]


def pca_transform(data, mean, components):
    flat = data.reshape(-1, data.shape[-1])
    projected = (flat - mean) @ components.T
    return projected.reshape(data.shape[0], data.shape[1], components.shape[0])


def smooth_time(trajectories, window=5):
    if window <= 1:
        return trajectories
    pad = window // 2
    padded = np.pad(trajectories, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    smoothed = np.empty_like(trajectories)
    for t in range(trajectories.shape[1]):
        smoothed[:, t, :] = padded[:, t : t + window, :].mean(axis=1)
    return smoothed


def condition_average(trajectories, labels):
    valid_conditions = [cond for cond in sorted(np.unique(labels)) if cond >= 0]
    if len(valid_conditions) == 0:
        return np.empty((0, trajectories.shape[1], trajectories.shape[2])), []
    averages = []
    for cond in valid_conditions:
        averages.append(trajectories[labels == cond].mean(axis=0))
    return np.stack(averages), valid_conditions


def scalar_stats(data):
    neuron_mean = data.mean(axis=(0, 1))
    neuron_var = data.var(axis=(0, 1))
    fano = neuron_var / np.clip(neuron_mean, EPS, None)
    return {
        "global_mean": float(data.mean()),
        "global_var": float(data.var()),
        "mean_neuron_fano": float(np.mean(fano)),
        "median_neuron_fano": float(np.median(fano)),
    }


def count_distribution(data):
    flat = data.ravel()
    total = flat.size
    return np.array(
        [
            np.mean(flat == 0),
            np.mean(flat == 1),
            np.mean(flat == 2),
            np.mean(flat >= 3),
        ],
        dtype=np.float32,
    )


def autocorr_by_lag(data, max_lag):
    lag_corrs = []
    for lag in range(1, max_lag + 1):
        x = data[:, :-lag, :].ravel()
        y = data[:, lag:, :].ravel()
        if np.std(x) < EPS or np.std(y) < EPS:
            lag_corrs.append(np.nan)
        else:
            lag_corrs.append(np.corrcoef(x, y)[0, 1])
    return np.array(lag_corrs)


def neuron_corr(data):
    matrix = data.reshape(-1, data.shape[2])
    return np.corrcoef(matrix, rowvar=False)


def interval(values):
    values = np.asarray(values)
    return {
        "mean": float(np.mean(values)),
        "lower_95": float(np.percentile(values, 2.5)),
        "upper_95": float(np.percentile(values, 97.5)),
    }


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def corr_flat(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def save_count_distribution_plot(obs_dist, sim_dists, path):
    labels = ["0", "1", "2", ">=3"]
    sim_mean = sim_dists.mean(axis=0)
    sim_low, sim_high = np.percentile(sim_dists, [2.5, 97.5], axis=0)
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.18, obs_dist, width=0.36, label="observed", color="#4c78a8")
    ax.bar(x + 0.18, sim_mean, width=0.36, label="MC mean", color="#f58518")
    ax.errorbar(
        x + 0.18,
        sim_mean,
        yerr=[sim_mean - sim_low, sim_high - sim_mean],
        fmt="none",
        color="black",
        linewidth=1,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("proportion")
    ax.set_xlabel("spike count per bin")
    ax.set_title("Observed vs simulated spike-count distribution")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_time_profile_plot(observed, rates, sim_time_profiles, path):
    obs = observed.mean(axis=(0, 2))
    rate = rates.mean(axis=(0, 2))
    sim_mean = sim_time_profiles.mean(axis=0)
    sim_low, sim_high = np.percentile(sim_time_profiles, [2.5, 97.5], axis=0)
    time = np.arange(observed.shape[1])

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.fill_between(time, sim_low, sim_high, color="#f58518", alpha=0.25)
    ax.plot(time, sim_mean, color="#f58518", label="MC simulated")
    ax.plot(time, rate, color="#54a24b", label="LFADS rate")
    ax.plot(time, obs, color="#4c78a8", label="observed")
    ax.set_xlabel("time bin")
    ax.set_ylabel("mean count / rate")
    ax.set_title("Population mean over time")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_neuron_mean_plot(observed, rates, sim_neuron_means, path):
    obs = observed.mean(axis=(0, 1))
    rate = rates.mean(axis=(0, 1))
    sim_mean = sim_neuron_means.mean(axis=0)
    order = np.argsort(obs)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(obs[order], color="#4c78a8", label="observed")
    ax.plot(rate[order], color="#54a24b", label="LFADS rate")
    ax.plot(sim_mean[order], color="#f58518", label="MC simulated")
    ax.set_xlabel("neuron sorted by observed mean")
    ax.set_ylabel("mean count / rate")
    ax.set_title("Neuron-wise mean activity")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_autocorr_plot(obs_autocorr, sim_autocorrs, path):
    sim_mean = sim_autocorrs.mean(axis=0)
    sim_low, sim_high = np.percentile(sim_autocorrs, [2.5, 97.5], axis=0)
    lags = np.arange(1, len(obs_autocorr) + 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.fill_between(lags, sim_low, sim_high, color="#f58518", alpha=0.25)
    ax.plot(lags, sim_mean, marker="o", color="#f58518", label="MC simulated")
    ax.plot(lags, obs_autocorr, marker="o", color="#4c78a8", label="observed")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("lag")
    ax.set_ylabel("autocorrelation")
    ax.set_title("Spike-count temporal autocorrelation")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_trajectory_rmse_plot(sim_rmses, rate_rmse, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(sim_rmses, bins=30, color="#f58518", alpha=0.85)
    ax.axvline(rate_rmse, color="#54a24b", linewidth=2, label="LFADS rate trajectory")
    ax.set_xlabel("condition-averaged PCA trajectory RMSE")
    ax.set_ylabel("MC simulations")
    ax.set_title("Trajectory match to observed data")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_trajectory_examples(obs_cond, sim_cond_mean, cond_ids, path, max_conditions):
    n_conditions = min(max_conditions, len(cond_ids))
    colors = plt.cm.tab20(np.linspace(0, 1, n_conditions))

    fig, ax = plt.subplots(figsize=(7, 6))
    for i in range(n_conditions):
        color = colors[i]
        ax.plot(
            obs_cond[i, :, 0],
            obs_cond[i, :, 1],
            color=color,
            linewidth=1.0,
            alpha=0.22,
        )
        ax.plot(
            sim_cond_mean[i, :, 0],
            sim_cond_mean[i, :, 1],
            color=color,
            linewidth=2.4,
            linestyle=":",
            alpha=0.95,
        )
        ax.scatter(
            sim_cond_mean[i, 0, 0],
            sim_cond_mean[i, 0, 1],
            color=color,
            s=18,
            alpha=0.95,
        )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Spike PCA trajectories: observed faint, MC dotted")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_rate_basis_trajectory_examples(
    obs_cond,
    rate_cond,
    sim_cond_mean,
    cond_ids,
    path,
    max_conditions,
    smooth_window=5,
):
    obs_cond = smooth_time(obs_cond, smooth_window)
    rate_cond = smooth_time(rate_cond, smooth_window)
    sim_cond_mean = smooth_time(sim_cond_mean, smooth_window)
    n_conditions = min(max_conditions, len(cond_ids))
    colors = plt.cm.tab20(np.linspace(0, 1, n_conditions))

    fig, ax = plt.subplots(figsize=(7, 6))
    for i in range(n_conditions):
        color = colors[i]
        ax.plot(
            obs_cond[i, :, 0],
            obs_cond[i, :, 1],
            color=color,
            linewidth=1.2,
            alpha=0.35,
        )
        ax.plot(
            sim_cond_mean[i, :, 0],
            sim_cond_mean[i, :, 1],
            color=color,
            linewidth=1.4,
            linestyle="--",
            alpha=0.75,
        )
        ax.plot(
            rate_cond[i, :, 0],
            rate_cond[i, :, 1],
            color=color,
            linewidth=2.2,
            alpha=0.95,
        )
        ax.scatter(rate_cond[i, 0, 0], rate_cond[i, 0, 1], color=color, s=14)
    ax.set_xlabel("LFADS-rate PC1")
    ax.set_ylabel("LFADS-rate PC2")
    ax.set_title("Rate-basis trajectories: observed faint, MC dashed, LFADS solid")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_factor_trajectory_examples(factor_cond, cond_ids, path, max_conditions):
    n_conditions = min(max_conditions, len(cond_ids))
    colors = plt.cm.tab20(np.linspace(0, 1, n_conditions))

    fig, ax = plt.subplots(figsize=(7, 6))
    for i in range(n_conditions):
        ax.plot(
            factor_cond[i, :, 0],
            factor_cond[i, :, 1],
            color=colors[i],
            linewidth=2,
            alpha=0.9,
        )
        ax.scatter(factor_cond[i, 0, 0], factor_cond[i, 0, 1], color=colors[i], s=12)
    ax.set_xlabel("factor PC1")
    ax.set_ylabel("factor PC2")
    ax.set_title("LFADS factor trajectories by condition")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_validation(
    h5_path,
    split,
    output_dir,
    n_simulations,
    seed,
    max_lag,
    pca_components,
    max_plot_conditions,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    observed, rates, factors, cond_idx = load_split(h5_path, split)
    labels = condition_labels_from_indices(cond_idx, observed.shape[0])
    rates_safe = np.clip(rates, EPS, None)
    rng = np.random.default_rng(seed)

    obs_stats = scalar_stats(observed)
    rate_stats = scalar_stats(rates_safe)
    obs_dist = count_distribution(observed)
    obs_autocorr = autocorr_by_lag(observed, max_lag)
    obs_corr = neuron_corr(observed)

    obs_mean, obs_components, obs_explained = pca_fit(
        observed.reshape(-1, observed.shape[2]), pca_components
    )
    rate_mean, rate_components, rate_explained = pca_fit(
        rates_safe.reshape(-1, rates_safe.shape[2]), pca_components
    )
    obs_traj = pca_transform(observed, obs_mean, obs_components)
    rate_traj = pca_transform(rates_safe, obs_mean, obs_components)
    obs_cond_traj, cond_ids = condition_average(obs_traj, labels)
    rate_cond_traj, _ = condition_average(rate_traj, labels)
    obs_rate_basis_traj = pca_transform(observed, rate_mean, rate_components)
    rate_basis_traj = pca_transform(rates_safe, rate_mean, rate_components)
    obs_rate_basis_cond, _ = condition_average(obs_rate_basis_traj, labels)
    rate_basis_cond, _ = condition_average(rate_basis_traj, labels)

    factor_mean, factor_components, factor_explained = pca_fit(
        factors.reshape(-1, factors.shape[2]), pca_components
    )
    factor_traj = pca_transform(factors, factor_mean, factor_components)
    factor_cond_traj, _ = condition_average(factor_traj, labels)

    sim_stats = []
    sim_dists = []
    sim_time_profiles = []
    sim_neuron_means = []
    sim_autocorrs = []
    sim_corr_rmses = []
    sim_traj_rmses = []
    sim_traj_corrs = []
    sim_cond_sum = np.zeros_like(obs_cond_traj)
    sim_rate_basis_cond_sum = np.zeros_like(obs_rate_basis_cond)

    for _ in range(n_simulations):
        sim = rng.poisson(rates_safe).astype(np.float32)
        sim_stats.append(scalar_stats(sim))
        sim_dists.append(count_distribution(sim))
        sim_time_profiles.append(sim.mean(axis=(0, 2)))
        sim_neuron_means.append(sim.mean(axis=(0, 1)))
        sim_autocorrs.append(autocorr_by_lag(sim, max_lag))
        sim_corr_rmses.append(rmse(obs_corr, neuron_corr(sim)))

        sim_traj = pca_transform(sim, obs_mean, obs_components)
        sim_cond_traj, _ = condition_average(sim_traj, labels)
        sim_cond_sum += sim_cond_traj
        sim_traj_rmses.append(rmse(obs_cond_traj, sim_cond_traj))
        sim_traj_corrs.append(corr_flat(obs_cond_traj, sim_cond_traj))

        sim_rate_basis_traj = pca_transform(sim, rate_mean, rate_components)
        sim_rate_basis_cond, _ = condition_average(sim_rate_basis_traj, labels)
        sim_rate_basis_cond_sum += sim_rate_basis_cond

    sim_dists = np.stack(sim_dists)
    sim_time_profiles = np.stack(sim_time_profiles)
    sim_neuron_means = np.stack(sim_neuron_means)
    sim_autocorrs = np.stack(sim_autocorrs)
    sim_cond_mean = sim_cond_sum / n_simulations
    sim_rate_basis_cond_mean = sim_rate_basis_cond_sum / n_simulations

    summary = {
        "split": split,
        "n_trials": int(observed.shape[0]),
        "n_time_bins": int(observed.shape[1]),
        "n_neurons": int(observed.shape[2]),
        "n_simulations": int(n_simulations),
        "observed": obs_stats,
        "lfads_rates": rate_stats,
        "mc_global_mean": interval([s["global_mean"] for s in sim_stats]),
        "mc_global_var": interval([s["global_var"] for s in sim_stats]),
        "mc_mean_neuron_fano": interval([s["mean_neuron_fano"] for s in sim_stats]),
        "time_profile_rmse_rate": rmse(
            observed.mean(axis=(0, 2)), rates_safe.mean(axis=(0, 2))
        ),
        "time_profile_rmse_mc_mean": rmse(
            observed.mean(axis=(0, 2)), sim_time_profiles.mean(axis=0)
        ),
        "neuron_mean_rmse_rate": rmse(
            observed.mean(axis=(0, 1)), rates_safe.mean(axis=(0, 1))
        ),
        "neuron_mean_rmse_mc_mean": rmse(
            observed.mean(axis=(0, 1)), sim_neuron_means.mean(axis=0)
        ),
        "neuron_corr_rmse_mc": interval(sim_corr_rmses),
        "observed_pca_explained": [float(v) for v in obs_explained],
        "lfads_rate_pca_explained": [float(v) for v in rate_explained],
        "factor_pca_explained": [float(v) for v in factor_explained],
        "trajectory_rmse_rate": rmse(obs_cond_traj, rate_cond_traj),
        "trajectory_corr_rate": corr_flat(obs_cond_traj, rate_cond_traj),
        "trajectory_rmse_mc": interval(sim_traj_rmses),
        "trajectory_corr_mc": interval(sim_traj_corrs),
    }

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    np.savez_compressed(
        output_dir / "mc_validation_arrays.npz",
        observed_count_distribution=obs_dist,
        simulated_count_distributions=sim_dists,
        observed_autocorr=obs_autocorr,
        simulated_autocorrs=sim_autocorrs,
        observed_condition_trajectories=obs_cond_traj,
        rate_condition_trajectories=rate_cond_traj,
        simulated_condition_trajectory_mean=sim_cond_mean,
        observed_rate_basis_condition_trajectories=obs_rate_basis_cond,
        rate_basis_condition_trajectories=rate_basis_cond,
        simulated_rate_basis_condition_trajectory_mean=sim_rate_basis_cond_mean,
        factor_condition_trajectories=factor_cond_traj,
        condition_ids=np.asarray(cond_ids),
    )

    save_count_distribution_plot(obs_dist, sim_dists, output_dir / "count_distribution.png")
    save_time_profile_plot(
        observed, rates_safe, sim_time_profiles, output_dir / "time_profile.png"
    )
    save_neuron_mean_plot(
        observed, rates_safe, sim_neuron_means, output_dir / "neuron_means.png"
    )
    save_autocorr_plot(obs_autocorr, sim_autocorrs, output_dir / "autocorrelation.png")
    save_trajectory_rmse_plot(
        np.asarray(sim_traj_rmses),
        summary["trajectory_rmse_rate"],
        output_dir / "trajectory_rmse.png",
    )
    save_trajectory_examples(
        obs_cond_traj,
        sim_cond_mean,
        cond_ids,
        output_dir / "pca_trajectory_examples.png",
        max_plot_conditions,
    )
    save_rate_basis_trajectory_examples(
        obs_rate_basis_cond,
        rate_basis_cond,
        sim_rate_basis_cond_mean,
        cond_ids,
        output_dir / "rate_basis_trajectory_examples.png",
        max_plot_conditions,
    )
    save_factor_trajectory_examples(
        factor_cond_traj,
        cond_ids,
        output_dir / "factor_trajectory_examples.png",
        max_plot_conditions,
    )

    return summary


def main():
    parser = ArgumentParser()
    parser.add_argument(
        "--h5-path",
        type=Path,
        default=Path("lfads_output") / "mc_maze-20ms-val.h5",
    )
    parser.add_argument("--split", default="valid", choices=("train", "valid", "test"))
    parser.add_argument("--output-dir", type=Path, default=Path("mc_validation"))
    parser.add_argument("--n-simulations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-lag", type=int, default=10)
    parser.add_argument("--pca-components", type=int, default=3)
    parser.add_argument("--max-plot-conditions", type=int, default=12)
    args = parser.parse_args()

    split_output_dir = args.output_dir / args.split
    summary = run_validation(
        args.h5_path,
        args.split,
        split_output_dir,
        args.n_simulations,
        args.seed,
        args.max_lag,
        args.pca_components,
        args.max_plot_conditions,
    )
    print(f"Saved MC validation to {split_output_dir}")
    print(
        "trajectory RMSE rate={trajectory_rmse_rate:.4f}, "
        "MC mean={mean:.4f}, MC 95%=[{lower_95:.4f}, {upper_95:.4f}]".format(
            mean=summary["trajectory_rmse_mc"]["mean"],
            lower_95=summary["trajectory_rmse_mc"]["lower_95"],
            upper_95=summary["trajectory_rmse_mc"]["upper_95"],
            **summary,
        )
    )


if __name__ == "__main__":
    main()
