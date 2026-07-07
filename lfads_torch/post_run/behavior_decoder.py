"""Train and evaluate time-resolved behavior decoders from LFADS factors.

Two ridge-regression decoders are fitted:

1. shared decoder:
   one factor-to-behavior mapping fitted across every observed time bin.
   This is the primary decoder for future perturbed trajectories.
2. time-specific decoders:
   one mapping per time bin, used to measure when behavior is represented most
   strongly in the LFADS factors.

All model fitting uses train trials; all reported performance uses held-out
validation trials.
"""

from argparse import ArgumentParser
from pathlib import Path
import json

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler


def load_data(h5_path):
    with h5py.File(h5_path, "r") as h5file:
        data = {
            split: {
                "factors": h5file[f"{split}_factors"][()].astype(np.float32),
                "behavior": h5file[f"{split}_behavior"][()].astype(np.float32),
                "decode_mask": h5file[f"{split}_decode_mask"][()].astype(bool).ravel(),
            }
            for split in ("train", "valid")
        }
    for split in data:
        n_behavior_steps = data[split]["behavior"].shape[1]
        data[split]["factors"] = data[split]["factors"][:, :n_behavior_steps]
    return data


def masked_arrays(data):
    mask = data["decode_mask"]
    return data["factors"][mask], data["behavior"][mask]


def fit_shared_decoder(train_factors, train_behavior, alphas):
    x = train_factors.reshape(-1, train_factors.shape[-1])
    y = train_behavior.reshape(-1, train_behavior.shape[-1])
    scaler = StandardScaler().fit(x)
    x_scaled = scaler.transform(x)
    decoder = RidgeCV(alphas=alphas).fit(x_scaled, y)
    return scaler, decoder


def fit_time_specific_decoders(train_factors, train_behavior, alpha):
    scalers = []
    decoders = []
    for time_idx in range(train_factors.shape[1]):
        scaler = StandardScaler().fit(train_factors[:, time_idx])
        decoder = Ridge(alpha=alpha).fit(
            scaler.transform(train_factors[:, time_idx]),
            train_behavior[:, time_idx],
        )
        scalers.append(scaler)
        decoders.append(decoder)
    return scalers, decoders


def predict_shared(scaler, decoder, factors):
    flat = factors.reshape(-1, factors.shape[-1])
    predictions = decoder.predict(scaler.transform(flat))
    return predictions.reshape(factors.shape[0], factors.shape[1], -1)


def predict_time_specific(scalers, decoders, factors):
    predictions = []
    for time_idx, (scaler, decoder) in enumerate(zip(scalers, decoders)):
        predictions.append(
            decoder.predict(scaler.transform(factors[:, time_idx]))
        )
    return np.stack(predictions, axis=1)


def time_resolved_r2(target, prediction):
    overall = []
    dimensions = []
    for time_idx in range(target.shape[1]):
        overall.append(
            r2_score(
                target[:, time_idx],
                prediction[:, time_idx],
                multioutput="variance_weighted",
            )
        )
        dimensions.append(
            r2_score(
                target[:, time_idx],
                prediction[:, time_idx],
                multioutput="raw_values",
            )
        )
    return np.asarray(overall), np.asarray(dimensions)


def save_decoder_parameters(path, shared_scaler, shared_decoder, time_scalers, time_decoders):
    np.savez_compressed(
        path,
        shared_scaler_mean=shared_scaler.mean_,
        shared_scaler_scale=shared_scaler.scale_,
        shared_coef=shared_decoder.coef_,
        shared_intercept=shared_decoder.intercept_,
        shared_alpha=np.asarray(shared_decoder.alpha_),
        time_scaler_mean=np.stack([scaler.mean_ for scaler in time_scalers]),
        time_scaler_scale=np.stack([scaler.scale_ for scaler in time_scalers]),
        time_coef=np.stack([decoder.coef_ for decoder in time_decoders]),
        time_intercept=np.stack([decoder.intercept_ for decoder in time_decoders]),
    )


def save_r2_plot(shared_r2, time_r2, behavior_variance, active_mask, path):
    time = np.arange(len(shared_r2))
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(
        time,
        np.maximum(shared_r2, -0.1),
        label="shared decoder",
        color="#4c78a8",
    )
    axes[0].plot(
        time,
        np.maximum(time_r2, -0.1),
        label="time-specific decoder",
        color="#f58518",
    )
    axes[0].fill_between(
        time,
        -0.1,
        1.0,
        where=active_mask,
        color="#bab0ac",
        alpha=0.15,
        label="behaviorally active bins",
    )
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_ylabel("validation R²")
    axes[0].set_title("Time-resolved behavior decoding from LFADS factors")
    axes[0].set_ylim(-0.1, 1.0)
    axes[0].legend(frameon=False)

    axes[1].plot(time, behavior_variance[:, 0], color="#54a24b", label="dimension 0")
    axes[1].plot(time, behavior_variance[:, 1], color="#e45756", label="dimension 1")
    axes[1].set_xlabel("time bin")
    axes[1].set_ylabel("validation behavior variance")
    axes[1].set_title("Behavior variance used to interpret time-resolved R²")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_example_predictions(target, shared_prediction, time_prediction, path, n_trials=6):
    n_trials = min(n_trials, len(target))
    fig, axes = plt.subplots(n_trials, 2, figsize=(12, 2.4 * n_trials), sharex=True)
    if n_trials == 1:
        axes = axes[None, :]
    for trial_idx in range(n_trials):
        for dim_idx in range(2):
            ax = axes[trial_idx, dim_idx]
            ax.plot(target[trial_idx, :, dim_idx], color="black", label="observed")
            ax.plot(
                shared_prediction[trial_idx, :, dim_idx],
                color="#4c78a8",
                label="shared",
            )
            ax.plot(
                time_prediction[trial_idx, :, dim_idx],
                color="#f58518",
                linestyle="--",
                label="time-specific",
            )
            if trial_idx == 0:
                ax.set_title(f"behavior dimension {dim_idx}")
            if dim_idx == 0:
                ax.set_ylabel(f"trial {trial_idx}")
    axes[-1, 0].set_xlabel("time bin")
    axes[-1, 1].set_xlabel("time bin")
    axes[0, 0].legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_prediction_scatter(target, shared_prediction, time_prediction, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, prediction, title, color in (
        (axes[0], shared_prediction, "Shared decoder", "#4c78a8"),
        (axes[1], time_prediction, "Time-specific decoders", "#f58518"),
    ):
        ax.scatter(target.ravel(), prediction.ravel(), s=2, alpha=0.08, color=color)
        lower = min(float(target.min()), float(prediction.min()))
        upper = max(float(target.max()), float(prediction.max()))
        ax.plot([lower, upper], [lower, upper], color="black", linewidth=1)
        ax.set_xlabel("observed behavior")
        ax.set_ylabel("decoded behavior")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(args):
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_data(args.h5_path)
    train_factors, train_behavior = masked_arrays(data["train"])
    valid_factors, valid_behavior = masked_arrays(data["valid"])

    alphas = np.logspace(args.alpha_min_exp, args.alpha_max_exp, args.n_alphas)
    shared_scaler, shared_decoder = fit_shared_decoder(
        train_factors, train_behavior, alphas
    )
    time_scalers, time_decoders = fit_time_specific_decoders(
        train_factors, train_behavior, shared_decoder.alpha_
    )

    shared_prediction = predict_shared(shared_scaler, shared_decoder, valid_factors)
    time_prediction = predict_time_specific(time_scalers, time_decoders, valid_factors)
    shared_r2, shared_dim_r2 = time_resolved_r2(valid_behavior, shared_prediction)
    time_r2, time_dim_r2 = time_resolved_r2(valid_behavior, time_prediction)
    behavior_variance = np.var(valid_behavior, axis=0)
    total_behavior_variance = behavior_variance.sum(axis=1)
    active_mask = total_behavior_variance >= 0.01 * np.max(total_behavior_variance)

    summary = {
        "representation": "LFADS factors",
        "behavior_dimensions": int(valid_behavior.shape[-1]),
        "n_train_trials": int(len(train_factors)),
        "n_valid_trials": int(len(valid_factors)),
        "n_time_bins": int(valid_behavior.shape[1]),
        "shared_decoder_alpha": float(shared_decoder.alpha_),
        "shared_decoder_global_r2": float(
            r2_score(
                valid_behavior.reshape(-1, valid_behavior.shape[-1]),
                shared_prediction.reshape(-1, shared_prediction.shape[-1]),
                multioutput="variance_weighted",
            )
        ),
        "time_specific_global_r2": float(
            r2_score(
                valid_behavior.reshape(-1, valid_behavior.shape[-1]),
                time_prediction.reshape(-1, time_prediction.shape[-1]),
                multioutput="variance_weighted",
            )
        ),
        "shared_time_r2": [float(value) for value in shared_r2],
        "time_specific_time_r2": [float(value) for value in time_r2],
        "shared_time_r2_mean": float(np.mean(shared_r2)),
        "time_specific_time_r2_mean": float(np.mean(time_r2)),
        "active_time_bins": [int(value) for value in np.flatnonzero(active_mask)],
        "shared_active_time_r2_mean": float(np.mean(shared_r2[active_mask])),
        "time_specific_active_time_r2_mean": float(np.mean(time_r2[active_mask])),
        "shared_best_time_bin": int(np.argmax(shared_r2)),
        "shared_best_time_r2": float(np.max(shared_r2)),
        "time_specific_best_time_bin": int(np.argmax(time_r2)),
        "time_specific_best_time_r2": float(np.max(time_r2)),
    }

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_decoder_parameters(
        output_dir / "decoder_parameters.npz",
        shared_scaler,
        shared_decoder,
        time_scalers,
        time_decoders,
    )
    np.savez_compressed(
        output_dir / "validation_predictions.npz",
        observed_behavior=valid_behavior,
        shared_prediction=shared_prediction,
        time_specific_prediction=time_prediction,
        shared_time_r2=shared_r2,
        time_specific_time_r2=time_r2,
    )
    save_r2_plot(
        shared_r2,
        time_r2,
        behavior_variance,
        active_mask,
        output_dir / "time_resolved_r2.png",
    )
    save_example_predictions(
        valid_behavior,
        shared_prediction,
        time_prediction,
        output_dir / "example_predictions.png",
        n_trials=args.plot_trials,
    )
    save_prediction_scatter(
        valid_behavior,
        shared_prediction,
        time_prediction,
        output_dir / "prediction_scatter.png",
    )

    print(f"Saved behavior-decoder results to {output_dir}")
    print(
        "shared global R²={shared_decoder_global_r2:.3f}, "
        "time-specific global R²={time_specific_global_r2:.3f}, "
        "best time-specific R²={time_specific_best_time_r2:.3f} at bin "
        "{time_specific_best_time_bin}".format(**summary)
    )


def main():
    parser = ArgumentParser()
    parser.add_argument(
        "--h5-path",
        type=Path,
        default=Path("lfads_output") / "mc_maze-20ms-val.h5",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("behavior_decoder"))
    parser.add_argument("--alpha-min-exp", type=float, default=-4)
    parser.add_argument("--alpha-max-exp", type=float, default=4)
    parser.add_argument("--n-alphas", type=int, default=17)
    parser.add_argument("--plot-trials", type=int, default=6)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
