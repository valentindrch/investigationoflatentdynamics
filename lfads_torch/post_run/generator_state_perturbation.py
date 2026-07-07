"""Monte Carlo interventions on LFADS generator states.

At one time bin, perturb each trial's generator state along a randomly selected
empirical state-PC direction. The original generator-input sequence is kept
fixed, isolating how the learned recurrent dynamics propagate the state change.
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
from sklearn.neighbors import NearestNeighbors
from torch import nn

from lfads_torch.model import LFADS
from lfads_torch.modules.priors import MultivariateNormal
from lfads_torch.modules.readin_readout import FanInLinear
from lfads_torch.modules.recons import Poisson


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


def load_lfads_outputs(h5_path):
    names = ("gen_init", "gen_inputs", "gen_states", "factors")
    with h5py.File(h5_path, "r") as h5file:
        return {
            split: {
                name: h5file[f"{split}_{name}"][()].astype(np.float32)
                for name in names
            }
            for split in ("train", "valid")
        }


def load_shared_decoder(path):
    params = np.load(path)
    return {
        "mean": params["shared_scaler_mean"].astype(np.float32),
        "scale": params["shared_scaler_scale"].astype(np.float32),
        "coef": params["shared_coef"].astype(np.float32),
        "intercept": params["shared_intercept"].astype(np.float32),
    }


def decode_behavior(factors, decoder):
    n_steps = min(35, factors.shape[1])
    scaled = (factors[:, :n_steps] - decoder["mean"]) / decoder["scale"]
    return scaled @ decoder["coef"].T + decoder["intercept"]


def rollout(model, gen_init, gen_inputs, device, batch_size, intervention_bin=None, deltas=None):
    state_batches = []
    factor_batches = []
    rate_batches = []
    gen_cell = model.decoder.rnn.cell.gen_cell
    factor_map = model.decoder.rnn.cell.fac_linear

    with torch.no_grad():
        for start in range(0, len(gen_init), batch_size):
            stop = min(start + batch_size, len(gen_init))
            state = torch.as_tensor(gen_init[start:stop], device=device)
            inputs = torch.as_tensor(gen_inputs[start:stop], device=device)
            delta = None if deltas is None else torch.as_tensor(deltas[start:stop], device=device)
            states = []
            factors = []
            for time_idx in range(inputs.shape[1]):
                state = gen_cell(inputs[:, time_idx], state)
                if time_idx == intervention_bin:
                    state = state + delta
                states.append(state)
                factors.append(factor_map(state))
            states = torch.stack(states, dim=1)
            factors = torch.stack(factors, dim=1)
            raw_output = model.readout[0](factors)
            output_params = model.recon[0].reshape_output_params(raw_output)
            rates = model.recon[0].compute_means(output_params)
            state_batches.append(states.cpu().numpy().astype(np.float32))
            factor_batches.append(factors.cpu().numpy().astype(np.float32))
            rate_batches.append(rates.cpu().numpy().astype(np.float32))

    return {
        "states": np.concatenate(state_batches),
        "factors": np.concatenate(factor_batches),
        "rates": np.concatenate(rate_batches),
    }


def rms_over_features(values):
    return np.sqrt(np.mean(values**2, axis=-1))


def fit_state_manifold(train_states, n_components):
    flat = train_states.reshape(-1, train_states.shape[-1])
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=0).fit(flat)
    models = []
    thresholds = []
    for time_idx in range(train_states.shape[1]):
        projected = pca.transform(train_states[:, time_idx])
        model = NearestNeighbors(n_neighbors=2).fit(projected)
        distances = model.kneighbors(projected, return_distance=True)[0][:, 1]
        models.append(model)
        thresholds.append(np.percentile(distances, 95))
    return pca, models, np.asarray(thresholds)


def manifold_fraction(states, pca, models, thresholds, start_bin):
    fractions = []
    distances = []
    for time_idx in range(start_bin, states.shape[1]):
        projected = pca.transform(states[:, time_idx])
        nearest = models[time_idx].kneighbors(
            projected, n_neighbors=1, return_distance=True
        )[0][:, 0]
        fractions.append(np.mean(nearest <= thresholds[time_idx]))
        distances.append(np.mean(nearest))
    return float(np.mean(fractions)), float(np.mean(distances))


def factor_pca_projection(train_factors, baseline, perturbed, n_trials):
    pca = PCA(n_components=2, svd_solver="randomized", random_state=0).fit(
        train_factors.reshape(-1, train_factors.shape[-1])
    )
    return (
        pca.transform(baseline[:n_trials].reshape(-1, baseline.shape[-1])).reshape(
            n_trials, baseline.shape[1], 2
        ),
        pca.transform(perturbed[:n_trials].reshape(-1, perturbed.shape[-1])).reshape(
            n_trials, perturbed.shape[1], 2
        ),
    )


def save_effect_plot(curves, doses, intervention_bin, path):
    time = np.arange(curves["factor"].shape[-1])
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(doses)))
    for dose_idx, (dose, color) in enumerate(zip(doses, colors)):
        for ax, key, label in zip(
            axes,
            ("factor", "rate", "behavior"),
            ("factor RMSE", "rate RMSE", "decoded velocity RMSE"),
        ):
            values = curves[key][dose_idx]
            curve_time = np.arange(values.shape[-1])
            ax.plot(curve_time, values.mean(axis=0), color=color, label=f"{dose:g} SD")
            ax.fill_between(
                curve_time,
                values.mean(axis=0) - values.std(axis=0),
                values.mean(axis=0) + values.std(axis=0),
                color=color,
                alpha=0.15,
            )
            ax.set_ylabel(label)
            ax.axvline(intervention_bin, color="black", linestyle=":", linewidth=1)
    axes[0].set_title("Propagation of generator-state perturbations")
    axes[-1].set_xlabel("time bin")
    axes[0].legend(frameon=False, ncol=len(doses))
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_dose_plot(summary_by_dose, path):
    doses = np.asarray([entry["dose_sd"] for entry in summary_by_dose])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, key, title in zip(
        axes,
        ("post_factor_rmse", "post_behavior_rmse", "post_on_manifold_fraction"),
        ("Latent effect", "Decoded behavioral effect", "State-manifold plausibility"),
    ):
        values = np.asarray([entry[key] for entry in summary_by_dose])
        ax.plot(doses, values, marker="o", color="#4c78a8")
        ax.set_xlabel("perturbation dose (empirical SD)")
        ax.set_title(title)
    axes[0].set_ylabel("post-intervention factor RMSE")
    axes[1].set_ylabel("post-intervention velocity RMSE")
    axes[2].set_ylabel("fraction within train 95% NN radius")
    axes[2].set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_example_plot(train_factors, baseline, perturbed, baseline_behavior, perturbed_behavior, intervention_bin, path, n_trials):
    baseline_pca, perturbed_pca = factor_pca_projection(
        train_factors, baseline, perturbed, n_trials
    )
    colors = plt.cm.tab10(np.linspace(0, 1, n_trials))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for trial_idx, color in enumerate(colors):
        axes[0].plot(
            baseline_pca[trial_idx, :, 0],
            baseline_pca[trial_idx, :, 1],
            color=color,
            alpha=0.35,
        )
        axes[0].plot(
            perturbed_pca[trial_idx, :, 0],
            perturbed_pca[trial_idx, :, 1],
            color=color,
            linestyle="--",
        )
        axes[0].scatter(
            perturbed_pca[trial_idx, intervention_bin, 0],
            perturbed_pca[trial_idx, intervention_bin, 1],
            color=color,
            s=18,
        )
        axes[1].plot(
            np.linalg.norm(baseline_behavior[trial_idx], axis=-1),
            color=color,
            alpha=0.35,
        )
        axes[1].plot(
            np.linalg.norm(perturbed_behavior[trial_idx], axis=-1),
            color=color,
            linestyle="--",
        )
    axes[0].set_title("Factor trajectories: baseline faint, perturbed dashed")
    axes[0].set_xlabel("factor PC1")
    axes[0].set_ylabel("factor PC2")
    axes[1].set_title("Decoded speed: baseline faint, perturbed dashed")
    axes[1].set_xlabel("time bin")
    axes[1].set_ylabel("decoded speed")
    axes[1].axvline(intervention_bin, color="black", linestyle=":", linewidth=1)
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

    state_flat = data["train"]["gen_states"].reshape(-1, data["train"]["gen_states"].shape[-1])
    direction_pca = PCA(
        n_components=args.direction_components,
        svd_solver="randomized",
        random_state=args.seed,
    ).fit(state_flat)
    state_pca, manifold_models, manifold_thresholds = fit_state_manifold(
        data["train"]["gen_states"], args.manifold_components
    )

    rng = np.random.default_rng(args.seed)
    n_trials = len(valid["gen_init"])
    doses = np.asarray(args.doses, dtype=np.float32)
    curves = {
        "factor": np.zeros((len(doses), args.n_samples, valid["factors"].shape[1]), dtype=np.float32),
        "rate": np.zeros((len(doses), args.n_samples, valid["factors"].shape[1]), dtype=np.float32),
        "behavior": np.zeros((len(doses), args.n_samples, baseline_behavior.shape[1]), dtype=np.float32),
    }
    manifold = np.zeros((len(doses), args.n_samples, 2), dtype=np.float32)
    example = None

    for sample_idx in range(args.n_samples):
        component_idx = rng.integers(0, args.direction_components, size=n_trials)
        signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=n_trials)
        unit_deltas = (
            direction_pca.components_[component_idx]
            * direction_pca.explained_variance_[component_idx, None] ** 0.5
            * signs[:, None]
        ).astype(np.float32)
        for dose_idx, dose in enumerate(doses):
            perturbed = rollout(
                model,
                valid["gen_init"],
                valid["gen_inputs"],
                device,
                args.batch_size,
                intervention_bin=args.intervention_bin,
                deltas=dose * unit_deltas,
            )
            perturbed_behavior = decode_behavior(perturbed["factors"], decoder)
            curves["factor"][dose_idx, sample_idx] = rms_over_features(
                perturbed["factors"] - baseline["factors"]
            ).mean(axis=0)
            curves["rate"][dose_idx, sample_idx] = rms_over_features(
                perturbed["rates"] - baseline["rates"]
            ).mean(axis=0)
            curves["behavior"][dose_idx, sample_idx] = rms_over_features(
                perturbed_behavior - baseline_behavior
            ).mean(axis=0)
            manifold[dose_idx, sample_idx] = manifold_fraction(
                perturbed["states"],
                state_pca,
                manifold_models,
                manifold_thresholds,
                args.intervention_bin,
            )
            if sample_idx == 0 and dose_idx == len(doses) - 1:
                example = (perturbed, perturbed_behavior)

    post = slice(args.intervention_bin, None)
    pre = slice(0, args.intervention_bin)
    behavior_post_scale = float(np.std(baseline_behavior[:, post]))
    summary_by_dose = []
    for dose_idx, dose in enumerate(doses):
        summary_by_dose.append(
            {
                "dose_sd": float(dose),
                "pre_factor_rmse": float(curves["factor"][dose_idx, :, pre].mean()),
                "post_factor_rmse": float(curves["factor"][dose_idx, :, post].mean()),
                "final_factor_rmse": float(curves["factor"][dose_idx, :, -1].mean()),
                "post_rate_rmse": float(curves["rate"][dose_idx, :, post].mean()),
                "post_behavior_rmse": float(curves["behavior"][dose_idx, :, post].mean()),
                "post_behavior_rmse_over_baseline_sd": float(
                    curves["behavior"][dose_idx, :, post].mean() / behavior_post_scale
                ),
                "final_behavior_rmse": float(curves["behavior"][dose_idx, :, -1].mean()),
                "post_on_manifold_fraction": float(manifold[dose_idx, :, 0].mean()),
                "post_nn_distance_mean": float(manifold[dose_idx, :, 1].mean()),
            }
        )

    factor_effects = np.asarray([entry["post_factor_rmse"] for entry in summary_by_dose])
    behavior_effects = np.asarray([entry["post_behavior_rmse"] for entry in summary_by_dose])
    summary = {
        "intervention": (
            "Add a signed empirical generator-state PC direction at one time bin; "
            "keep the original trial generator-input sequence fixed."
        ),
        "intervention_bin": args.intervention_bin,
        "n_trials": n_trials,
        "n_monte_carlo_samples": args.n_samples,
        "direction_components": args.direction_components,
        "dose_units": "standard deviations along the selected empirical state PC",
        "baseline_saved_factor_rmse": float(
            np.sqrt(np.mean((baseline["factors"] - valid["factors"]) ** 2))
        ),
        "baseline_decoded_behavior_post_sd": behavior_post_scale,
        "dose_response_factor_pearson": float(
            np.corrcoef(doses, factor_effects)[0, 1]
        ),
        "dose_response_behavior_pearson": float(
            np.corrcoef(doses, behavior_effects)[0, 1]
        ),
        "by_dose": summary_by_dose,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    np.savez_compressed(
        output_dir / "effect_curves.npz",
        doses=doses,
        factor_rmse=curves["factor"],
        rate_rmse=curves["rate"],
        behavior_rmse=curves["behavior"],
        manifold=manifold,
    )
    save_effect_plot(curves, doses, args.intervention_bin, output_dir / "effects_over_time.png")
    save_dose_plot(summary_by_dose, output_dir / "dose_response.png")
    save_example_plot(
        data["train"]["factors"],
        baseline["factors"],
        example[0]["factors"],
        baseline_behavior,
        example[1],
        args.intervention_bin,
        output_dir / "example_trajectories.png",
        min(args.plot_trials, n_trials),
    )
    print(f"Saved generator-state perturbation results to {output_dir}")
    print(json.dumps(summary_by_dose, indent=2))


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
        "--output-dir", type=Path, default=Path("generator_state_perturbation")
    )
    parser.add_argument("--intervention-bin", type=int, default=15)
    parser.add_argument("--doses", type=float, nargs="+", default=(0.25, 0.5, 1.0))
    parser.add_argument("--n-samples", type=int, default=8)
    parser.add_argument("--direction-components", type=int, default=20)
    parser.add_argument("--manifold-components", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--plot-trials", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
