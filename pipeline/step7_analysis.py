from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import PercentFormatter
from sklearn.ensemble import RandomForestClassifier

from pipeline import config
from pipeline.step1_preprocessing import (
    clean_responses,
    load_responses,
    map_to_tracks,
    split_train_test,
)
from pipeline.step2_features import SCORE_COLS, add_interest_scores, build_preprocessor


def analyze_feature_signal(X_train, y_train):
    features = add_interest_scores(X_train)[config.RATING_COLS + SCORE_COLS].astype(float)
    correlation = pd.DataFrame(
        {track: features.corrwith((y_train == track).astype(float)) for track in config.TRACKS}
    )
    correlation.index.name = "feature"

    prep = build_preprocessor("ratings+scenarios")
    columns = prep.fit_transform(X_train)
    names = prep.named_steps["columns"].get_feature_names_out()   # e.g. "ratings__q4", "scenarios__q15_..."
    forest = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=config.SEED)
    forest.fit(columns, y_train)
    question_of = [name.split("__")[1].split("_")[0] for name in names]
    importance = (
        pd.Series(forest.feature_importances_, index=question_of)
        .groupby(level=0).sum()
        .sort_values(ascending=False)
        .rename("importance")
        .to_frame()
    )
    importance.index.name = "question"
    return {"correlation": correlation, "importance": importance}


# Colors for the model-comparison chart: three palette colors (checked for color-blind
# readers) and grays for text and lines.
_METRICS = [("accuracy", "Accuracy", "#2a78d6"),
            ("macro_f1", "Macro F1", "#eb6834"),
            ("top2", "Top-2 accuracy", "#1baf7a")]
_INK, _INK_2, _GRID, _AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"


def _draw_bar(ax, left, width, height, color, radius_in=0.03):
    """Draw one bar with square bottom corners and rounded top corners."""
    fig_w, fig_h = ax.figure.get_size_inches()
    box = ax.get_position()
    x_span = ax.get_xlim()[1] - ax.get_xlim()[0]
    y_span = ax.get_ylim()[1] - ax.get_ylim()[0]
    rx = min(radius_in * x_span / (box.width * fig_w), width / 2)   # the radius in data units
    ry = min(radius_in * y_span / (box.height * fig_h), height)
    right_corner = [(left + width - rx + rx * np.cos(a), height - ry + ry * np.sin(a))
                    for a in np.linspace(0, np.pi / 2, 8)]
    left_corner = [(left + rx + rx * np.cos(a), height - ry + ry * np.sin(a))
                   for a in np.linspace(np.pi / 2, np.pi, 8)]
    ax.add_patch(Polygon([(left, 0), (left + width, 0)] + right_corner + left_corner,
                         closed=True, facecolor=color, edgecolor="none", zorder=2))


def _plot_model_comparison(cv, path):
    n_models, n_metrics = len(cv), len(_METRICS)
    width, pitch = 0.17, 0.19          # bar width and distance between bars of one group
    names = {"Baseline": "Baseline\n(most common track)"}
    fonts = {"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"]}
    with plt.rc_context(fonts):
        fig, ax = plt.subplots(figsize=(10, 5.4))
        fig.subplots_adjust(left=0.08, right=0.98, bottom=0.14, top=0.76)
        ax.set_xlim(-0.6, n_models - 0.4)
        ax.set_ylim(0, 1.1)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=_GRID, linewidth=1)
        ax.axvline(0.5, color=_GRID, linewidth=1)    # the baseline on the left, the three models on the right
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(_AXIS)

        for j, (key, _, color) in enumerate(_METRICS):
            centers = np.arange(n_models) + (j - (n_metrics - 1) / 2) * pitch
            for x, mean, std in zip(centers, cv[f"{key}_mean"], cv[f"{key}_std"]):
                _draw_bar(ax, x - width / 2, width, mean, color)
                ax.errorbar(x, mean, yerr=std, color=_INK_2, capsize=2.5, linewidth=1, capthick=1, zorder=3)
                ax.text(x, mean + std + 0.012, f"{mean:.0%}", ha="center", va="bottom", fontsize=8.5,
                        color=_INK_2, zorder=4, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})

        ax.set_xticks(range(n_models), [names.get(model, model) for model in cv.index])
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.tick_params(length=0, labelsize=10, labelcolor=_INK_2)
        ax.set_ylabel("Score (average of 5 folds)", color=_INK_2, fontsize=10)
        ax.legend(handles=[Patch(facecolor=color, label=name) for _, name, color in _METRICS],
                  loc="lower left", bbox_to_anchor=(0, 1.01), ncol=n_metrics, frameon=False,
                  handlelength=1, handleheight=1, fontsize=10, labelcolor=_INK_2)
        fig.text(0.08, 0.955, "Three models perform alike, far above the baseline",
                 fontsize=14, fontweight="bold", color=_INK, va="top")
        fig.text(0.08, 0.895, "5-fold cross-validation on the 205 training students. "
                 "Bars are fold averages; whiskers are one standard deviation.",
                 fontsize=10, color=_INK_2, va="top")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def plot_results(figures_dir=None):
    results = config.RESULTS_DIR
    figures = results / "figures" if figures_dir is None else Path(figures_dir)
    figures.mkdir(parents=True, exist_ok=True)
    paths = []

    # 1. how many students in each track
    balance = pd.read_csv(results / "class_balance.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(balance["track"], balance["students"], color="#4C72B0")
    share = balance["students"] / balance["students"].sum()
    ax.bar_label(bars, labels=[f"{n} ({s:.0%})" for n, s in zip(balance["students"], share)], padding=3)
    ax.set_ylim(0, balance["students"].max() * 1.15)   # room above the bars for the labels
    ax.set_ylabel("Students")
    ax.set_title("Students per track (257 usable survey responses)")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    paths.append(figures / "class_balance.png")
    fig.savefig(paths[-1], dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. model comparison: grouped bars, accuracy / macro F1 / top-2 of each model and the baseline
    cv = pd.read_csv(results / "cv_results.csv", index_col=0)
    paths.append(figures / "model_comparison.png")
    _plot_model_comparison(cv, paths[-1])

    # 3. confusion matrix: rows = real track, columns = predicted track
    confusion = pd.read_csv(results / "confusion_matrix.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(confusion.to_numpy(), cmap="Blues")
    ax.set_xticks(range(len(confusion.columns)), confusion.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(confusion.index)), confusion.index)
    row_totals = confusion.sum(axis=1)
    darkest = confusion.to_numpy().max()
    for row in range(confusion.shape[0]):
        for col in range(confusion.shape[1]):
            count = int(confusion.iat[row, col])
            share = count / row_totals.iloc[row] if row_totals.iloc[row] else 0
            ax.text(col, row, f"{count}\n{share:.0%}", ha="center", va="center",
                    color="white" if count > darkest / 2 else "black")   # white text on the dark cells
    ax.set_xlabel("Predicted track")
    ax.set_ylabel("Real track")
    ax.set_title("Confusion matrix on the hidden test students\n(number of students, and % of each real track)")
    paths.append(figures / "confusion_matrix.png")
    fig.savefig(paths[-1], dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. correlation heatmap: answers vs tracks
    correlation = pd.read_csv(results / "correlation.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(6, 7))
    image = ax.imshow(correlation.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(correlation.columns)), correlation.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(correlation.index)), correlation.index)
    fig.colorbar(image, ax=ax, label="Correlation")
    for row in range(correlation.shape[0]):
        for col in range(correlation.shape[1]):
            value = correlation.iat[row, col]
            ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(value) > 0.6 else "black")
    ax.set_title("Which answers go with which track")
    paths.append(figures / "correlation_heatmap.png")
    fig.savefig(paths[-1], dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. which questions the Random Forest relies on most
    importance = pd.read_csv(results / "feature_importance.csv", index_col=0)["importance"]
    fig, ax = plt.subplots(figsize=(6, 6))
    values = importance.to_numpy()[::-1]
    bars = ax.barh(importance.index[::-1], values, color="#C44E52")
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=3, fontsize=8)
    ax.set_xlim(0, values.max() * 1.18)   # room right of the longest bar for its label
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Importance (adds up to 100%)")
    ax.set_title("Random Forest: importance of each question")
    paths.append(figures / "feature_importance.png")
    fig.savefig(paths[-1], dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 6. ablation: macro F1 for each model with each group of questions
    ablation = pd.read_csv(results / "ablation.csv")
    table = ablation.pivot(index="feature_set", columns="model", values="macro_f1_mean")
    table = table.reindex(list(config.FEATURE_SETS))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.8 / len(table.columns)
    for i, model in enumerate(table.columns):
        bars = ax.bar(np.arange(len(table)) + i * width, table[model], width, label=model)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in table[model]], padding=2, fontsize=8)
    ax.set_xticks(np.arange(len(table)) + width, table.index)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("Macro F1 (5-fold cross-validation)")
    ax.set_ylim(0, 1.15)   # space above the bars for the legend
    ax.set_title("Ablation: which groups of questions help")
    ax.legend(loc="upper center", ncol=3)
    paths.append(figures / "ablation.png")
    fig.savefig(paths[-1], dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 7. final exam, track by track: precision, recall and F1 for each of the 4 tracks
    per_track = pd.read_csv(results / "per_track.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    width = 0.25
    for i, (column, name) in enumerate([("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]):
        bars = ax.bar(np.arange(len(per_track)) + i * width, per_track[column], width, label=name)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in per_track[column]], padding=2, fontsize=8)
    ax.set_xticks(np.arange(len(per_track)) + width, per_track.index, rotation=15, ha="right")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("Score on the hidden test students")
    ax.set_ylim(0, 1.15)   # room above the bars for the legend
    ax.set_title("Final exam by track: precision, recall and F1")
    ax.legend(loc="upper center", ncol=3)
    paths.append(figures / "per_track_scores.png")
    fig.savefig(paths[-1], dpi=150, bbox_inches="tight")
    plt.close(fig)

    return paths


if __name__ == "__main__":
    data = map_to_tracks(clean_responses(load_responses(config.DATA_PATH)))
    X_train, X_test, y_train, y_test = split_train_test(data)

    analysis = analyze_feature_signal(X_train, y_train)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    analysis["correlation"].to_csv(config.RESULTS_DIR / "correlation.csv")
    analysis["importance"].to_csv(config.RESULTS_DIR / "feature_importance.csv")
    print("Most important questions:")
    print(analysis["importance"].head(8).round(3).to_string())

    for path in plot_results():
        print("saved", path)
