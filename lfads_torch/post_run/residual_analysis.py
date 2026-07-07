"""Residual diagnostics for LFADS posterior outputs.

This script compares observed spike counts with LFADS inferred rates and saves
first-pass diagnostics for treating the residual as an empirical noise signal.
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


def load_split_arrays(h5_path, split):
    with h5py.File(h5_path, "r") as h5file:
        observed_key = f"{split}_recon_data"
        inferred_key = f"{split}_output_params"
        missing = [key for key in (observed_key, inferred_key) if key not in h5file]
        if missing:
            raise KeyError(
                f"Missing required dataset(s) in {h5_path}: {', '.join(missing)}"
            )
        observed = h5file[observed_key][()].astype(np.float32)
        inferred = h5file[inferred_key][()].astype(np.float32)
    return observed, inferred


def load_optional_split_arrays(h5_path, split):
    optional = {}
    with h5py.File(h5_path, "r") as h5file:
        for name in ("behavior", "decode_mask", "cond_idx"):
            key = f"{split}_{name}"
            if key in h5file:
                optional[name] = h5file[key][()]
    return optional


def summarize_residuals(observed, inferred, residual, pearson):
    return {
        "n_trials": int(observed.shape[0]),
        "n_time_bins": int(observed.shape[1]),
        "n_neurons": int(observed.shape[2]),
        "observed_mean": float(np.mean(observed)),
        "inferred_mean": float(np.mean(inferred)),
        "residual_mean": float(np.mean(residual)),
        "residual_std": float(np.std(residual)),
        "residual_mae": float(np.mean(np.abs(residual))),
        "residual_rmse": float(np.sqrt(np.mean(residual**2))),
        "pearson_mean": float(np.mean(pearson)),
        "pearson_std": float(np.std(pearson)),
        "pearson_abs_mean": float(np.mean(np.abs(pearson))),
        "observed_inferred_corr": float(
            np.corrcoef(observed.ravel(), inferred.ravel())[0, 1]
        ),
    }


def autocorrelation_by_lag(residual, max_lag):
    flat = residual.reshape(-1, residual.shape[1], residual.shape[2])
    lag_corrs = []
    for lag in range(1, max_lag + 1):
        x = flat[:, :-lag, :].ravel()
        y = flat[:, lag:, :].ravel()
        if np.std(x) < EPS or np.std(y) < EPS:
            lag_corrs.append(np.nan)
        else:
            lag_corrs.append(np.corrcoef(x, y)[0, 1])
    return np.array(lag_corrs)


def autocorrelation_shuffle_baseline(residual, max_lag, n_shuffles=20):
    rng = np.random.default_rng(0)
    shuffled_corrs = []
    for _ in range(n_shuffles):
        shuffled = residual.copy()
        for trial_idx in range(shuffled.shape[0]):
            shuffled[trial_idx] = shuffled[trial_idx, rng.permutation(shuffled.shape[1])]
        shuffled_corrs.append(autocorrelation_by_lag(shuffled, max_lag))
    shuffled_corrs = np.stack(shuffled_corrs)
    return {
        "mean": shuffled_corrs.mean(axis=0),
        "lower": np.percentile(shuffled_corrs, 2.5, axis=0),
        "upper": np.percentile(shuffled_corrs, 97.5, axis=0),
    }


def neuron_correlation_summary(residual):
    matrix = residual.reshape(-1, residual.shape[2])
    corr = np.corrcoef(matrix, rowvar=False)
    offdiag = corr[~np.eye(corr.shape[0], dtype=bool)]
    return corr, {
        "mean_abs_noise_corr": float(np.mean(np.abs(offdiag))),
        "mean_noise_corr": float(np.mean(offdiag)),
        "max_abs_noise_corr": float(np.max(np.abs(offdiag))),
    }


def residual_pca_summary(residual, n_components=20, max_rows=30_000):
    matrix = residual.reshape(-1, residual.shape[2])
    if matrix.shape[0] > max_rows:
        rng = np.random.default_rng(0)
        matrix = matrix[rng.choice(matrix.shape[0], size=max_rows, replace=False)]
    matrix = matrix - matrix.mean(axis=0, keepdims=True)
    _, singular_values, _ = np.linalg.svd(matrix, full_matrices=False)
    eigvals = singular_values**2 / max(matrix.shape[0] - 1, 1)
    explained = eigvals / eigvals.sum()
    return explained[:n_components]


def condition_labels_from_indices(cond_idx, n_trials):
    labels = np.full(n_trials, -1, dtype=int)
    if cond_idx is None:
        return labels
    for cond_id, trial_indices in enumerate(cond_idx):
        labels[np.asarray(trial_indices, dtype=int)] = cond_id
    return labels


def condition_eta_squared(values, labels):
    valid = labels >= 0
    if not np.any(valid):
        return np.nan
    valid_values = values[valid]
    valid_labels = labels[valid]
    overall = np.mean(valid_values)
    ss_total = np.sum((valid_values - overall) ** 2)
    if ss_total <= EPS:
        return np.nan
    ss_between = 0.0
    for cond_id in np.unique(valid_labels):
        cond_values = valid_values[valid_labels == cond_id]
        cond_mean = np.mean(cond_values)
        ss_between += len(cond_values) * (cond_mean - overall) ** 2
    return ss_between / ss_total


def condition_permutation_test(values, labels, n_permutations=1000, seed=0):
    observed_eta = condition_eta_squared(values, labels)
    if np.isnan(observed_eta):
        return observed_eta, np.array([]), np.nan

    rng = np.random.default_rng(seed)
    valid = labels >= 0
    valid_labels = labels[valid]
    permuted_etas = np.empty(n_permutations, dtype=np.float32)
    for i in range(n_permutations):
        shuffled_labels = labels.copy()
        shuffled_labels[valid] = rng.permutation(valid_labels)
        permuted_etas[i] = condition_eta_squared(values, shuffled_labels)

    p_value = (np.sum(permuted_etas >= observed_eta) + 1) / (n_permutations + 1)
    return observed_eta, permuted_etas, float(p_value)


def trial_structure_summary(values, cond_idx=None):
    trial_rmse = np.sqrt(np.mean(values**2, axis=(1, 2)))
    labels = condition_labels_from_indices(cond_idx, values.shape[0])
    valid = labels >= 0
    summary = {
        "trial_rmse_mean": float(np.mean(trial_rmse)),
        "trial_rmse_std": float(np.std(trial_rmse)),
    }
    if np.any(valid):
        condition_rmse = []
        for cond_id in sorted(np.unique(labels[valid])):
            values = trial_rmse[labels == cond_id]
            if len(values) == 0:
                continue
            cond_mean = float(np.mean(values))
            condition_rmse.append((int(cond_id), cond_mean, int(len(values))))
        summary["condition_eta_squared_trial_rmse"] = float(
            condition_eta_squared(trial_rmse, labels)
        )
        summary["condition_rmse"] = condition_rmse
    return trial_rmse, labels, summary


def behavior_residual_summary(values, behavior):
    if behavior is None:
        return {}
    values_aligned = values[:, -behavior.shape[1] :, :]
    residual_energy = np.sqrt(np.mean(values_aligned**2, axis=2))
    speed = np.linalg.norm(behavior, axis=2)
    return {
        "residual_energy_speed_corr": float(
            np.corrcoef(residual_energy.ravel(), speed.ravel())[0, 1]
        ),
        "mean_speed": float(np.mean(speed)),
        "mean_residual_energy_aligned": float(np.mean(residual_energy)),
    }


def save_observed_vs_inferred(observed, inferred, path, max_points=100_000):
    x = observed.ravel()
    y = inferred.ravel()
    if x.size > max_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(x.size, size=max_points, replace=False)
        x = x[idx]
        y = y[idx]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(x, y, s=2, alpha=0.08, linewidths=0)
    upper = float(max(np.percentile(x, 99.5), np.percentile(y, 99.5)))
    ax.plot([0, upper], [0, upper], color="black", linewidth=1)
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_xlabel("observed spike count")
    ax.set_ylabel("LFADS inferred rate")
    ax.set_title("Observed vs inferred")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_histograms(residual, pearson, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(residual.ravel(), bins=100, color="#4c78a8", alpha=0.9)
    axes[0].axvline(0, color="black", linewidth=1)
    axes[0].set_title("Raw residuals")
    axes[0].set_xlabel("observed - inferred")
    axes[0].set_ylabel("count")

    axes[1].hist(pearson.ravel(), bins=100, color="#f58518", alpha=0.9)
    axes[1].axvline(0, color="black", linewidth=1)
    axes[1].set_title("Poisson/Pearson residuals")
    axes[1].set_xlabel("(observed - inferred) / sqrt(inferred)")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_time_diagnostics(residual, pearson, path):
    time_mean = residual.mean(axis=(0, 2))
    time_std = residual.std(axis=(0, 2))
    pearson_abs = np.abs(pearson).mean(axis=(0, 2))

    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    axes[0].plot(time_mean, color="#4c78a8")
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_ylabel("mean residual")
    axes[0].set_title("Residual structure over time")

    axes[1].plot(time_std, color="#54a24b")
    axes[1].set_ylabel("residual std")

    axes[2].plot(pearson_abs, color="#f58518")
    axes[2].set_ylabel("mean |Pearson|")
    axes[2].set_xlabel("time bin")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_neuron_diagnostics(residual, path):
    neuron_mean = residual.mean(axis=(0, 1))
    neuron_std = residual.std(axis=(0, 1))

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].bar(np.arange(len(neuron_mean)), neuron_mean, color="#4c78a8")
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_ylabel("mean residual")
    axes[0].set_title("Residual structure by neuron")

    axes[1].bar(np.arange(len(neuron_std)), neuron_std, color="#54a24b")
    axes[1].set_ylabel("residual std")
    axes[1].set_xlabel("neuron")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_autocorrelation(lag_corrs, path, shuffle_baseline=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    lags = np.arange(1, len(lag_corrs) + 1)
    if shuffle_baseline is not None:
        ax.fill_between(
            lags,
            shuffle_baseline["lower"],
            shuffle_baseline["upper"],
            color="#bab0ac",
            alpha=0.5,
            label="time-shuffle 95% interval",
        )
        ax.plot(
            lags,
            shuffle_baseline["mean"],
            color="#79706e",
            linewidth=1,
            label="time-shuffle mean",
        )
    ax.plot(lags, lag_corrs, marker="o", color="#4c78a8")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xlabel("lag")
    ax.set_ylabel("residual autocorrelation")
    ax.set_title("Temporal residual autocorrelation")
    if shuffle_baseline is not None:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_noise_correlation(corr, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, vmin=-0.25, vmax=0.25, cmap="coolwarm", aspect="auto")
    ax.set_title("Cross-neuron residual correlation")
    ax.set_xlabel("neuron")
    ax.set_ylabel("neuron")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_pca_spectrum(explained, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(explained) + 1), explained, marker="o", color="#4c78a8")
    ax.set_xlabel("principal component")
    ax.set_ylabel("variance explained")
    ax.set_title("Residual PCA spectrum")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_trial_structure(trial_rmse, labels, path):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    axes[0].hist(trial_rmse, bins=50, color="#4c78a8", alpha=0.9)
    axes[0].set_title("Trial-level residual energy")
    axes[0].set_xlabel("trial RMSE")
    axes[0].set_ylabel("count")

    valid = labels >= 0
    if np.any(valid):
        cond_ids = sorted(np.unique(labels[valid]))
        cond_means = [np.mean(trial_rmse[labels == cond_id]) for cond_id in cond_ids]
        axes[1].bar(cond_ids, cond_means, color="#54a24b")
        axes[1].set_title("Mean residual energy by condition")
        axes[1].set_xlabel("condition")
        axes[1].set_ylabel("mean trial RMSE")
    else:
        axes[1].text(0.5, 0.5, "No condition labels found", ha="center", va="center")
        axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_condition_permutation(permuted_etas, observed_eta, p_value, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(permuted_etas, bins=40, color="#bab0ac", alpha=0.9)
    ax.axvline(observed_eta, color="#e45756", linewidth=2, label="observed")
    ax.set_xlabel("condition eta-squared")
    ax.set_ylabel("permutations")
    ax.set_title(f"Condition permutation test (p={p_value:.4f})")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_residual_example(observed, inferred, residual, path, trial_idx=0, max_neurons=60):
    n_neurons = min(max_neurons, observed.shape[2])
    arrays = [
        ("observed", observed[trial_idx, :, :n_neurons]),
        ("inferred", inferred[trial_idx, :, :n_neurons]),
        ("residual", residual[trial_idx, :, :n_neurons]),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, (title, array) in zip(axes, arrays):
        im = ax.imshow(array.T, interpolation="none", aspect="auto")
        ax.set_ylabel("neuron")
        ax.set_title(f"Trial {trial_idx}: {title}")
        fig.colorbar(im, ax=ax, fraction=0.018, pad=0.02)
    axes[-1].set_xlabel("time bin")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_analysis(h5_path, split, output_dir, max_lag, n_permutations):
    output_dir.mkdir(parents=True, exist_ok=True)
    observed, inferred = load_split_arrays(h5_path, split)
    optional = load_optional_split_arrays(h5_path, split)
    if observed.shape != inferred.shape:
        raise ValueError(
            f"Shape mismatch for split '{split}': observed {observed.shape}, "
            f"inferred {inferred.shape}"
        )

    inferred_safe = np.clip(inferred, EPS, None)
    residual = observed - inferred
    pearson = residual / np.sqrt(inferred_safe)

    summary = summarize_residuals(observed, inferred_safe, residual, pearson)
    lag_corrs = autocorrelation_by_lag(residual, max_lag=max_lag)
    lag_shuffle = autocorrelation_shuffle_baseline(residual, max_lag=max_lag)
    summary["residual_autocorr"] = {
        f"lag_{lag}": float(value)
        for lag, value in zip(range(1, max_lag + 1), lag_corrs)
    }
    summary["residual_autocorr_shuffle_mean"] = {
        f"lag_{lag}": float(value)
        for lag, value in zip(range(1, max_lag + 1), lag_shuffle["mean"])
    }

    noise_corr, noise_corr_summary = neuron_correlation_summary(residual)
    summary.update(noise_corr_summary)
    pearson_noise_corr, pearson_noise_corr_summary = neuron_correlation_summary(
        pearson
    )
    summary.update(
        {
            f"pearson_{key}": value
            for key, value in pearson_noise_corr_summary.items()
        }
    )

    pca_explained = residual_pca_summary(residual)
    summary["residual_pca_explained_first_10"] = [
        float(value) for value in pca_explained[:10]
    ]
    summary["residual_pca_first_10_total"] = float(np.sum(pca_explained[:10]))
    pearson_pca_explained = residual_pca_summary(pearson)
    summary["pearson_pca_explained_first_10"] = [
        float(value) for value in pearson_pca_explained[:10]
    ]
    summary["pearson_pca_first_10_total"] = float(
        np.sum(pearson_pca_explained[:10])
    )

    trial_rmse, condition_labels, trial_summary = trial_structure_summary(
        residual, optional.get("cond_idx")
    )
    summary.update(
        {key: value for key, value in trial_summary.items() if key != "condition_rmse"}
    )
    pearson_trial_rmse, _, pearson_trial_summary = trial_structure_summary(
        pearson, optional.get("cond_idx")
    )
    summary.update(
        {
            f"pearson_{key}": value
            for key, value in pearson_trial_summary.items()
            if key != "condition_rmse"
        }
    )
    raw_eta, raw_permuted_etas, raw_condition_p = condition_permutation_test(
        trial_rmse, condition_labels, n_permutations=n_permutations
    )
    pearson_eta, pearson_permuted_etas, pearson_condition_p = (
        condition_permutation_test(
            pearson_trial_rmse,
            condition_labels,
            n_permutations=n_permutations,
        )
    )
    summary["condition_permutation_p"] = raw_condition_p
    summary["condition_permutation_eta"] = float(raw_eta)
    summary["condition_permutation_null_mean"] = float(np.mean(raw_permuted_etas))
    summary["condition_permutation_null_95"] = [
        float(v) for v in np.percentile(raw_permuted_etas, [2.5, 97.5])
    ]
    summary["pearson_condition_permutation_p"] = pearson_condition_p
    summary["pearson_condition_permutation_eta"] = float(pearson_eta)
    summary["pearson_condition_permutation_null_mean"] = float(
        np.mean(pearson_permuted_etas)
    )
    summary["pearson_condition_permutation_null_95"] = [
        float(v) for v in np.percentile(pearson_permuted_etas, [2.5, 97.5])
    ]

    summary.update(behavior_residual_summary(residual, optional.get("behavior")))
    summary.update(
        {
            f"pearson_{key}": value
            for key, value in behavior_residual_summary(
                pearson, optional.get("behavior")
            ).items()
        }
    )

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    np.savez_compressed(
        output_dir / "residual_arrays.npz",
        residual=residual,
        pearson_residual=pearson,
        observed=observed,
        inferred=inferred,
    )

    save_observed_vs_inferred(
        observed, inferred_safe, output_dir / "observed_vs_inferred.png"
    )
    save_histograms(residual, pearson, output_dir / "residual_histograms.png")
    save_time_diagnostics(residual, pearson, output_dir / "time_diagnostics.png")
    save_neuron_diagnostics(residual, output_dir / "neuron_diagnostics.png")
    save_autocorrelation(
        lag_corrs, output_dir / "autocorrelation.png", shuffle_baseline=lag_shuffle
    )
    save_noise_correlation(noise_corr, output_dir / "noise_correlation.png")
    save_noise_correlation(
        pearson_noise_corr, output_dir / "pearson_noise_correlation.png"
    )
    save_pca_spectrum(pca_explained, output_dir / "pca_spectrum.png")
    save_pca_spectrum(pearson_pca_explained, output_dir / "pearson_pca_spectrum.png")
    save_trial_structure(
        trial_rmse, condition_labels, output_dir / "trial_structure.png"
    )
    save_trial_structure(
        pearson_trial_rmse,
        condition_labels,
        output_dir / "pearson_trial_structure.png",
    )
    save_condition_permutation(
        raw_permuted_etas,
        raw_eta,
        raw_condition_p,
        output_dir / "condition_permutation.png",
    )
    save_condition_permutation(
        pearson_permuted_etas,
        pearson_eta,
        pearson_condition_p,
        output_dir / "pearson_condition_permutation.png",
    )
    save_residual_example(observed, inferred_safe, residual, output_dir / "trial_0.png")

    return summary


def main():
    parser = ArgumentParser()
    parser.add_argument(
        "--h5-path",
        type=Path,
        default=Path("lfads_output") / "mc_maze-20ms-val.h5",
    )
    parser.add_argument("--split", default="valid", choices=("train", "valid", "test"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("residual_evaluation"),
    )
    parser.add_argument("--max-lag", type=int, default=10)
    parser.add_argument("--n-permutations", type=int, default=1000)
    args = parser.parse_args()

    split_output_dir = args.output_dir / args.split
    summary = run_analysis(
        args.h5_path,
        args.split,
        split_output_dir,
        args.max_lag,
        args.n_permutations,
    )
    print(f"Saved residual diagnostics to {split_output_dir}")
    print(
        "RMSE={residual_rmse:.4f}, MAE={residual_mae:.4f}, "
        "corr={observed_inferred_corr:.4f}".format(**summary)
    )


if __name__ == "__main__":
    main()
