"""Map condition-dependent LFADS intervention responses to observed behavior."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from matplotlib.colors import ListedColormap, BoundaryNorm


INTERVENTION_BINS = np.asarray([5, 10, 15, 20, 25])
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")


def load_inputs(dataset_path, effects_path):
    with h5py.File(dataset_path, "r") as h5file:
        behavior = h5file["valid_behavior"][()].astype(np.float32)
        condition_indices = [
            np.asarray(indices, dtype=int) for indices in h5file["valid_cond_idx"][()]
        ]
    effects = np.load(effects_path)
    return behavior, condition_indices, effects


def condition_behavior_summaries(behavior, condition_indices):
    mean_velocity = np.stack(
        [np.mean(behavior[indices], axis=0) for indices in condition_indices]
    )
    paths = np.cumsum(mean_velocity, axis=1)
    speed = np.linalg.norm(mean_velocity, axis=-1)
    endpoints = paths[:, -1]
    displacement = np.linalg.norm(endpoints, axis=-1)
    endpoint_angle = np.degrees(np.arctan2(endpoints[:, 1], endpoints[:, 0]))
    path_length = np.sum(speed, axis=1)
    peak_speed_bin = np.argmax(speed, axis=1)
    summaries = {
        "endpoint_x": endpoints[:, 0],
        "endpoint_y": endpoints[:, 1],
        "endpoint_angle_deg": endpoint_angle,
        "displacement": displacement,
        "path_length": path_length,
        "peak_speed": np.max(speed, axis=1),
        "peak_speed_bin": peak_speed_bin,
        "mean_speed": np.mean(speed, axis=1),
    }
    return mean_velocity, paths, speed, summaries


def intervention_signatures(effects):
    by_dimension = []
    for dimension in (0, 1):
        decrease = effects[f"condition_matrix_dim{dimension}_sign-1"]
        increase = effects[f"condition_matrix_dim{dimension}_sign1"]
        by_dimension.append((decrease + increase) / 2)
    return np.concatenate(by_dimension, axis=1), by_dimension


def intervention_features(signatures):
    by_time = signatures.reshape(len(signatures), 2, len(INTERVENTION_BINS)).mean(axis=1)
    by_dimension = signatures.reshape(len(signatures), 2, len(INTERVENTION_BINS)).mean(axis=2)
    peak_idx = np.argmax(by_time, axis=1)
    return {
        "mean_effect_strength": np.mean(by_time, axis=1),
        "peak_effect_strength": np.max(by_time, axis=1),
        "peak_intervention_bin": INTERVENTION_BINS[peak_idx],
        "dim1_minus_dim0_effect": by_dimension[:, 1] - by_dimension[:, 0],
        "effect_by_time": by_time,
    }


def choose_clusters(scaled_signatures, seed):
    scores = {}
    models = {}
    for n_clusters in range(2, 7):
        model = KMeans(n_clusters=n_clusters, random_state=seed, n_init=50)
        labels = model.fit_predict(scaled_signatures)
        scores[n_clusters] = float(silhouette_score(scaled_signatures, labels))
        models[n_clusters] = (model, labels)
    best_n = max(scores, key=scores.get)
    return best_n, scores, models[best_n][1]


def order_clusters(labels, signatures):
    cluster_ids = np.unique(labels)
    peak_times = []
    for cluster_id in cluster_ids:
        profile = np.mean(signatures[labels == cluster_id], axis=0)
        profile = profile.reshape(2, len(INTERVENTION_BINS)).mean(axis=0)
        peak_times.append(INTERVENTION_BINS[np.argmax(profile)])
    ordered = [cluster for _, cluster in sorted(zip(peak_times, cluster_ids))]
    mapping = {old: new for new, old in enumerate(ordered)}
    return np.asarray([mapping[label] for label in labels])


def cluster_names(labels, signatures):
    names = {}
    overall = np.mean(signatures, axis=1)
    for cluster_id in np.unique(labels):
        profile = np.mean(signatures[labels == cluster_id], axis=0)
        temporal = profile.reshape(2, len(INTERVENTION_BINS)).mean(axis=0)
        peak = INTERVENTION_BINS[np.argmax(temporal)]
        strength = np.mean(overall[labels == cluster_id])
        names[int(cluster_id)] = f"Peak bin {peak}, mean effect {strength:.1f}"
    return names


def multivariate_group_eta(values, labels):
    centered = values - np.mean(values, axis=0, keepdims=True)
    total = np.sum(centered**2)
    between = 0.0
    for cluster_id in np.unique(labels):
        cluster = values[labels == cluster_id]
        between += len(cluster) * np.sum(
            (np.mean(cluster, axis=0) - np.mean(values, axis=0)) ** 2
        )
    return float(between / (total + 1e-8))


def permutation_group_association(values, labels, seed, n_permutations=5000):
    standardized = StandardScaler().fit_transform(values)
    observed = multivariate_group_eta(standardized, labels)
    rng = np.random.default_rng(seed)
    null = np.asarray(
        [
            multivariate_group_eta(standardized, rng.permutation(labels))
            for _ in range(n_permutations)
        ]
    )
    p_value = float((1 + np.sum(null >= observed)) / (n_permutations + 1))
    return observed, p_value


def save_condition_table(path, summaries, labels, response_pca, signatures):
    columns = [
        "condition_id",
        "response_regime",
        "response_pc1",
        "response_pc2",
        *summaries.keys(),
        *[
            f"dim{dimension}_effect_bin{time_bin}"
            for dimension in (0, 1)
            for time_bin in INTERVENTION_BINS
        ],
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for condition_id in range(len(labels)):
            row = {
                "condition_id": condition_id,
                "response_regime": int(labels[condition_id]) + 1,
                "response_pc1": response_pca[condition_id, 0],
                "response_pc2": response_pca[condition_id, 1],
            }
            row.update(
                {name: values[condition_id] for name, values in summaries.items()}
            )
            for feature_idx, value in enumerate(signatures[condition_id]):
                dimension = feature_idx // len(INTERVENTION_BINS)
                time_bin = INTERVENTION_BINS[feature_idx % len(INTERVENTION_BINS)]
                row[f"dim{dimension}_effect_bin{time_bin}"] = value
            writer.writerow(row)


def save_intervention_feature_table(path, summaries, labels, response_pca, features):
    columns = [
        "condition_id",
        "response_regime",
        "response_pc1",
        "response_pc2",
        "endpoint_angle_deg",
        "displacement",
        "path_length",
        "peak_speed",
        "peak_speed_bin",
        "mean_effect_strength",
        "peak_effect_strength",
        "peak_intervention_bin",
        "dim1_minus_dim0_effect",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for condition_id in range(len(labels)):
            writer.writerow(
                {
                    "condition_id": condition_id,
                    "response_regime": int(labels[condition_id]) + 1,
                    "response_pc1": response_pca[condition_id, 0],
                    "response_pc2": response_pca[condition_id, 1],
                    "endpoint_angle_deg": summaries["endpoint_angle_deg"][condition_id],
                    "displacement": summaries["displacement"][condition_id],
                    "path_length": summaries["path_length"][condition_id],
                    "peak_speed": summaries["peak_speed"][condition_id],
                    "peak_speed_bin": summaries["peak_speed_bin"][condition_id],
                    "mean_effect_strength": features["mean_effect_strength"][condition_id],
                    "peak_effect_strength": features["peak_effect_strength"][condition_id],
                    "peak_intervention_bin": features["peak_intervention_bin"][condition_id],
                    "dim1_minus_dim0_effect": features["dim1_minus_dim0_effect"][condition_id],
                }
            )


def style_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=9)


def save_response_map(response_pca, labels, paths, output_path):
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for cluster_id in np.unique(labels):
        mask = labels == cluster_id
        color = COLORS[cluster_id]
        axes[0].scatter(
            response_pca[mask, 0],
            response_pca[mask, 1],
            s=38,
            color=color,
            alpha=0.85,
            label=f"Regime {cluster_id + 1} (n={np.sum(mask)})",
        )
        for path in paths[mask]:
            axes[1].plot(path[:, 0], path[:, 1], color=color, alpha=0.25, linewidth=1)
        mean_path = np.mean(paths[mask], axis=0)
        axes[1].plot(
            mean_path[:, 0],
            mean_path[:, 1],
            color=color,
            linewidth=3,
            label=f"Regime {cluster_id + 1}",
        )
        axes[1].scatter(
            mean_path[-1, 0], mean_path[-1, 1], s=45, color=color, zorder=3
        )
    axes[0].set(
        title="Descriptive intervention-response regimes",
        xlabel="Response map axis 1",
        ylabel="Response map axis 2",
    )
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].scatter(0, 0, marker="+", color="#222222", s=75, zorder=4)
    axes[1].set(
        title="Response regimes align with recorded movement patterns",
        xlabel="Relative horizontal displacement",
        ylabel="Relative vertical displacement",
    )
    axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].legend(frameon=False, fontsize=8)
    for axis in axes:
        style_axis(axis)
    figure.suptitle(
        "The same LFADS intervention has context-dependent strength",
        fontsize=15,
        fontweight="bold",
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(figure)


def save_final_intervention_map(paths, summaries, features, by_dimension, output_path):
    endpoints = np.column_stack((summaries["endpoint_x"], summaries["endpoint_y"]))
    effect_by_time = features["effect_by_time"]
    strength = features["mean_effect_strength"]
    peak_bins = features["peak_intervention_bin"]
    angle_order = np.argsort(summaries["endpoint_angle_deg"])

    peak_colors = ListedColormap(["#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7"])
    peak_norm = BoundaryNorm([2.5, 7.5, 12.5, 17.5, 22.5, 27.5], peak_colors.N)

    figure, axes = plt.subplots(2, 2, figsize=(13, 9.2))

    for path in paths:
        axes[0, 0].plot(path[:, 0], path[:, 1], color="#999999", alpha=0.18, linewidth=0.8)
    strength_scatter = axes[0, 0].scatter(
        endpoints[:, 0],
        endpoints[:, 1],
        c=strength,
        s=42,
        cmap="viridis",
        edgecolor="white",
        linewidth=0.45,
        zorder=3,
    )
    axes[0, 0].scatter(0, 0, marker="+", color="#222222", s=75, zorder=4)
    axes[0, 0].set_title("Where interventions are strongest")
    axes[0, 0].set_xlabel("Relative horizontal displacement")
    axes[0, 0].set_ylabel("Relative vertical displacement")
    axes[0, 0].set_aspect("equal", adjustable="datalim")
    figure.colorbar(strength_scatter, ax=axes[0, 0], label="Mean effect strength")

    for path in paths:
        axes[0, 1].plot(path[:, 0], path[:, 1], color="#999999", alpha=0.13, linewidth=0.8)
    peak_scatter = axes[0, 1].scatter(
        endpoints[:, 0],
        endpoints[:, 1],
        c=peak_bins,
        s=42,
        cmap=peak_colors,
        norm=peak_norm,
        edgecolor="white",
        linewidth=0.45,
        zorder=3,
    )
    axes[0, 1].scatter(0, 0, marker="+", color="#222222", s=75, zorder=4)
    axes[0, 1].set_title("When interventions peak")
    axes[0, 1].set_xlabel("Relative horizontal displacement")
    axes[0, 1].set_ylabel("Relative vertical displacement")
    axes[0, 1].set_aspect("equal", adjustable="datalim")
    peak_colorbar = figure.colorbar(peak_scatter, ax=axes[0, 1], ticks=INTERVENTION_BINS)
    peak_colorbar.set_label("Peak intervention bin")

    heatmap = axes[1, 0].imshow(
        effect_by_time[angle_order],
        aspect="auto",
        cmap="magma",
        interpolation="nearest",
    )
    axes[1, 0].set_title("Condition response profile, sorted by movement angle")
    axes[1, 0].set_xlabel("Intervention time bin")
    axes[1, 0].set_ylabel("Conditions sorted by relative movement angle")
    axes[1, 0].set_xticks(np.arange(len(INTERVENTION_BINS)), INTERVENTION_BINS)
    figure.colorbar(heatmap, ax=axes[1, 0], label="Effect strength")

    for dimension, color, label in zip((0, 1), ("#0072B2", "#D55E00"), ("decoded dim 1", "decoded dim 2")):
        values = by_dimension[dimension]
        mean = np.mean(values, axis=0)
        sem = np.std(values, axis=0) / np.sqrt(len(values))
        axes[1, 1].plot(INTERVENTION_BINS, mean, color=color, linewidth=2.6, label=label)
        axes[1, 1].fill_between(INTERVENTION_BINS, mean - sem, mean + sem, color=color, alpha=0.18)
    global_peak = INTERVENTION_BINS[np.argmax(effect_by_time.mean(axis=0))]
    axes[1, 1].axvline(global_peak, color="#222222", linestyle=":", linewidth=1.4)
    axes[1, 1].text(
        global_peak,
        axes[1, 1].get_ylim()[1],
        f" global peak bin {global_peak}",
        ha="left",
        va="top",
        fontsize=9,
    )
    axes[1, 1].set_title("Population-average temporal sensitivity")
    axes[1, 1].set_xlabel("Intervention time bin")
    axes[1, 1].set_ylabel("Effect strength")
    axes[1, 1].legend(frameon=False, fontsize=9)

    for axis in axes.ravel():
        style_axis(axis)
    figure.suptitle(
        "Intervention map: movement context gates LFADS perturbation strength and timing",
        fontsize=15,
        fontweight="bold",
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(figure)


def save_compact_intervention_map(paths, summaries, features, by_dimension, output_path):
    endpoints = np.column_stack((summaries["endpoint_x"], summaries["endpoint_y"]))
    strength = features["mean_effect_strength"]
    effect_by_time = features["effect_by_time"]

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.7))

    for path in paths:
        axes[0].plot(path[:, 0], path[:, 1], color="#999999", alpha=0.16, linewidth=0.8)
    scatter = axes[0].scatter(
        endpoints[:, 0],
        endpoints[:, 1],
        c=strength,
        s=46,
        cmap="viridis",
        edgecolor="white",
        linewidth=0.45,
        zorder=3,
    )
    axes[0].scatter(0, 0, marker="+", color="#222222", s=75, zorder=4)
    axes[0].set_title("Movement context gates effect strength")
    axes[0].set_xlabel("Relative horizontal displacement")
    axes[0].set_ylabel("Relative vertical displacement")
    axes[0].set_aspect("equal", adjustable="datalim")
    figure.colorbar(scatter, ax=axes[0], label="Mean effect strength")

    for dimension, color, label in zip(
        (0, 1), ("#0072B2", "#D55E00"), ("decoded dim 1", "decoded dim 2")
    ):
        values = by_dimension[dimension]
        mean = np.mean(values, axis=0)
        sem = np.std(values, axis=0) / np.sqrt(len(values))
        axes[1].plot(INTERVENTION_BINS, mean, color=color, linewidth=2.8, label=label)
        axes[1].fill_between(
            INTERVENTION_BINS, mean - sem, mean + sem, color=color, alpha=0.18
        )
    global_peak = INTERVENTION_BINS[np.argmax(effect_by_time.mean(axis=0))]
    axes[1].axvline(global_peak, color="#222222", linestyle=":", linewidth=1.4)
    axes[1].set_title("Timing gates average sensitivity")
    axes[1].set_xlabel("Intervention time bin")
    axes[1].set_ylabel("Effect strength")
    axes[1].legend(frameon=False, fontsize=9)

    for axis in axes:
        style_axis(axis)
    figure.suptitle(
        "LFADS perturbation effects depend on movement context and timing",
        fontsize=14,
        fontweight="bold",
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(figure)


def save_cluster_profiles(labels, by_dimension, speed, output_path):
    cluster_ids = np.unique(labels)
    figure, axes = plt.subplots(
        len(cluster_ids), 2, figsize=(11, 2.4 * len(cluster_ids)), squeeze=False
    )
    behavior_time = np.arange(speed.shape[1])
    for row, cluster_id in enumerate(cluster_ids):
        mask = labels == cluster_id
        color = COLORS[cluster_id]
        for dimension, linestyle in zip((0, 1), ("-", "--")):
            values = by_dimension[dimension][mask]
            mean = np.mean(values, axis=0)
            sem = np.std(values, axis=0) / np.sqrt(np.sum(mask))
            axes[row, 0].plot(
                INTERVENTION_BINS,
                mean,
                color=color,
                linestyle=linestyle,
                linewidth=2.2,
                label=f"Behavior dimension {dimension + 1}",
            )
            axes[row, 0].fill_between(
                INTERVENTION_BINS, mean - sem, mean + sem, color=color, alpha=0.15
            )
        mean_speed = np.mean(speed[mask], axis=0)
        sem_speed = np.std(speed[mask], axis=0) / np.sqrt(np.sum(mask))
        axes[row, 1].plot(behavior_time, mean_speed, color=color, linewidth=2.5)
        axes[row, 1].fill_between(
            behavior_time,
            mean_speed - sem_speed,
            mean_speed + sem_speed,
            color=color,
            alpha=0.2,
        )
        axes[row, 0].set_ylabel(f"Regime {cluster_id + 1}\nEffect strength")
        axes[row, 1].set_ylabel("Recorded speed")
        for axis in axes[row]:
            style_axis(axis)
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[-1, 0].set_xlabel("Intervention time bin")
    axes[-1, 1].set_xlabel("Recorded behavior time bin")
    axes[0, 0].set_title("Intervention-response profile")
    axes[0, 1].set_title("Observed movement-speed profile")
    figure.suptitle(
        "Dynamical response regimes have different timing and movement context",
        fontsize=14,
        fontweight="bold",
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(figure)


def save_poster_summary(summary_path, context_summary_path, output_path):
    with context_summary_path.open(encoding="utf-8") as file:
        context = json.load(file)
    entries = context["results"]
    trial_fraction = np.asarray(
        [entry["horizon_effect"]["trial_intended_fraction"] for entry in entries]
    )
    condition_fraction = np.asarray(
        [
            entry["horizon_effect"]["condition_mean_intended_fraction"]
            for entry in entries
        ]
    )
    eta = np.asarray(
        [entry["horizon_effect"]["condition_eta_squared"] for entry in entries]
    )
    manifold = np.asarray([entry["manifold_fraction_mean"] for entry in entries])

    figure, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    axes[0].bar(
        ["Trials", "Conditions"],
        [100 * np.min(trial_fraction), 100 * np.min(condition_fraction)],
        color=("#0072B2", "#009E73"),
    )
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Minimum intended-direction response (%)")
    axes[0].set_title("Direction is highly reliable")

    axes[1].bar(
        ["Minimum", "Maximum"],
        [100 * np.min(eta), 100 * np.max(eta)],
        color=("#E69F00", "#D55E00"),
    )
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Effect variability explained by condition (%)")
    axes[1].set_title("Strength depends on context")

    axes[2].bar(
        ["Minimum", "Mean"],
        [100 * np.min(manifold), 100 * np.mean(manifold)],
        color=("#56B4E9", "#CC79A7"),
    )
    axes[2].set_ylim(0, 105)
    axes[2].set_ylabel("Perturbed states on empirical manifold (%)")
    axes[2].set_title("Responses remain plausible")
    for axis in axes:
        style_axis(axis)
        for patch in axis.patches:
            axis.text(
                patch.get_x() + patch.get_width() / 2,
                patch.get_height() + 0.5,
                f"{patch.get_height():.1f}%",
                ha="center",
                fontsize=10,
                fontweight="bold",
            )
    figure.suptitle(
        "Real-data intervention result: robust direction, context-gated magnitude",
        fontsize=14,
        fontweight="bold",
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(figure)

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "minimum_trial_intended_fraction": float(np.min(trial_fraction)),
                "minimum_condition_intended_fraction": float(
                    np.min(condition_fraction)
                ),
                "condition_eta_squared_range": [
                    float(np.min(eta)),
                    float(np.max(eta)),
                ],
                "manifold_fraction_range": [
                    float(np.min(manifold)),
                    float(np.max(manifold)),
                ],
            },
            file,
            indent=2,
        )


def main():
    parser = ArgumentParser()
    parser.add_argument(
        "--dataset-path", type=Path, default=Path("datasets/mc_maze-20ms-val.h5")
    )
    parser.add_argument(
        "--effects-path",
        type=Path,
        default=Path("context_robustness_analysis/trial_and_condition_effects.npz"),
    )
    parser.add_argument(
        "--context-summary-path",
        type=Path,
        default=Path("context_robustness_analysis/summary.json"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("intervention_response_map")
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    behavior, condition_indices, effects = load_inputs(
        args.dataset_path, args.effects_path
    )
    mean_velocity, paths, speed, behavior_summaries = condition_behavior_summaries(
        behavior, condition_indices
    )
    signatures, by_dimension = intervention_signatures(effects)
    features = intervention_features(signatures)
    scaled = StandardScaler().fit_transform(signatures)
    pca = PCA(n_components=2).fit(scaled)
    response_pca = pca.transform(scaled)
    n_clusters, silhouette_scores, labels = choose_clusters(scaled, args.seed)
    labels = order_clusters(labels, signatures)
    names = cluster_names(labels, signatures)

    save_condition_table(
        args.output_dir / "condition_response_and_behavior.csv",
        behavior_summaries,
        labels,
        response_pca,
        signatures,
    )
    save_intervention_feature_table(
        args.output_dir / "condition_intervention_features.csv",
        behavior_summaries,
        labels,
        response_pca,
        features,
    )
    np.savez_compressed(
        args.output_dir / "response_map_data.npz",
        condition_response_signatures=signatures,
        response_pca=response_pca,
        response_regime=labels,
        condition_mean_velocity=mean_velocity,
        condition_relative_paths=paths,
        condition_speed=speed,
        condition_mean_effect_strength=features["mean_effect_strength"],
        condition_peak_effect_strength=features["peak_effect_strength"],
        condition_peak_intervention_bin=features["peak_intervention_bin"],
        condition_effect_by_time=features["effect_by_time"],
        condition_dim1_minus_dim0_effect=features["dim1_minus_dim0_effect"],
    )
    save_response_map(
        response_pca, labels, paths, args.output_dir / "poster_response_map.png"
    )
    save_cluster_profiles(
        labels,
        by_dimension,
        speed,
        args.output_dir / "poster_regime_profiles.png",
    )
    save_final_intervention_map(
        paths,
        behavior_summaries,
        features,
        by_dimension,
        args.output_dir / "final_intervention_map.png",
    )
    save_compact_intervention_map(
        paths,
        behavior_summaries,
        features,
        by_dimension,
        args.output_dir / "compact_intervention_map.png",
    )
    save_poster_summary(
        args.output_dir / "poster_summary_metrics.json",
        args.context_summary_path,
        args.output_dir / "poster_key_result.png",
    )

    summary = {
        "metadata_status": (
            "The current HDF5 files contain numeric condition membership and "
            "recorded 2D behavior, but no literal target-position or reach-label metadata."
        ),
        "movement_summary_status": (
            "Relative paths and movement descriptors were inferred from each condition's "
            "recorded mean 2D velocity; they are not literal target positions."
        ),
        "n_conditions": len(condition_indices),
        "selected_response_regimes": int(n_clusters),
        "silhouette_scores": {str(key): value for key, value in silhouette_scores.items()},
        "response_pca_explained_variance": [
            float(value) for value in pca.explained_variance_ratio_
        ],
        "regime_names": names,
        "regime_sizes": {
            str(int(cluster_id) + 1): int(np.sum(labels == cluster_id))
            for cluster_id in np.unique(labels)
        },
    }
    trajectory_eta, trajectory_p = permutation_group_association(
        mean_velocity.reshape(len(mean_velocity), -1), labels, args.seed
    )
    descriptor_values = np.column_stack(list(behavior_summaries.values()))
    descriptor_eta, descriptor_p = permutation_group_association(
        descriptor_values, labels, args.seed + 1
    )
    summary.update(
        {
            "recorded_velocity_trajectory_association_eta_squared": trajectory_eta,
            "recorded_velocity_trajectory_association_permutation_p": trajectory_p,
            "movement_descriptor_association_eta_squared": descriptor_eta,
            "movement_descriptor_association_permutation_p": descriptor_p,
            "clustering_caveat": (
                "The response regimes are a descriptive poster summary. Their modest "
                "silhouette score does not establish discrete biological categories."
            ),
            "intervention_map": {
                "mean_condition_effect_strength_range": [
                    float(np.min(features["mean_effect_strength"])),
                    float(np.max(features["mean_effect_strength"])),
                ],
                "peak_intervention_bin_counts": {
                    str(int(time_bin)): int(np.sum(features["peak_intervention_bin"] == time_bin))
                    for time_bin in INTERVENTION_BINS
                },
                "global_peak_intervention_bin": int(
                    INTERVENTION_BINS[np.argmax(features["effect_by_time"].mean(axis=0))]
                ),
                "definition": (
                    "Effect strength is the condition-level average five-bin propagated "
                    "response across both decoded behavioral dimensions and both signed "
                    "targeted interventions."
                ),
            },
        }
    )
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
