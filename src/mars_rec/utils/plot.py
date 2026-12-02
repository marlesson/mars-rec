"""Matplotlib helpers that render training-time diagnostics.

Every function returns a ``matplotlib.figure.Figure`` so the caller
can either save it (``fig.savefig(...)``) or render inline. The
training task uses :func:`plot_history`, :func:`plot_scores`,
:func:`plot_ranking_metrics`, :func:`plot_roc_curve`,
:func:`plot_precision_recall_curve` and :func:`plot_confusion_matrix`
to write ``plot_history.png``, ``plots/scores.png`` etc. into the run's
output directory.

All figures share one layout and the tokens of :mod:`mars_rec.utils.style`:
a header (``<model> · <chart>`` plus a gray line with the run id and its
main parameters), left-aligned panel titles, blue for train / the model,
red for validation, gray for every reference line, and text in ink colors.
"""

import functools
import math
import re
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

from mars_rec.utils.style import (
    FONT_STACK,
    GRID_COLOR,
    INK,
    INK_MUTED,
    MODEL_COLOR,
    PALETTE,
    REFERENCE_COLOR,
    SPINE_COLOR,
    SURFACE,
    TRAIN_COLOR,
    VALIDATION_COLOR,
)

# Applied only while our figures are drawn, so importing mars_rec never
# changes the caller's global matplotlib settings.
_STYLE = {
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": SPINE_COLOR,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 8,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
    "grid.color": GRID_COLOR,
    "grid.linestyle": "-",
    "grid.linewidth": 0.8,
    "xtick.color": SPINE_COLOR,
    "ytick.color": SPINE_COLOR,
    "xtick.labelcolor": INK_MUTED,
    "ytick.labelcolor": INK_MUTED,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "lines.linewidth": 2,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "legend.labelcolor": INK,
    "text.color": INK,
    "font.size": 10,
    "font.family": ["sans-serif"],
    "font.sans-serif": FONT_STACK,
}

_HEADER_TITLE_IN = 0.34
_HEADER_LINE_IN = 0.2
_BOX = dict(boxstyle="round,pad=0.4", facecolor=SURFACE, edgecolor=SPINE_COLOR)
_ACRONYMS = {
    "ndcg": "NDCG",
    "mrr": "MRR",
    "map": "MAP",
    "auc": "AUC",
    "roc": "ROC",
    "mse": "MSE",
    "f1": "F1",
    "tv": "TV",
}


def _styled(fn):
    """Render ``fn``'s figure under :data:`_STYLE`."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with plt.rc_context(_STYLE):
            return fn(*args, **kwargs)

    return wrapper


def _despine(ax) -> None:
    """Hide the top and right spines."""
    ax.spines[["top", "right"]].set_visible(False)


def _short_id(task_id: str) -> str:
    return task_id.split("____")[-1][:10] if "____" in task_id else task_id[:10]


def _subtitle(task_id: Optional[str], extra_info: Optional[dict]) -> str:
    """``<hash> · key value · ...``; parameters without a value are left out."""
    parts = [_short_id(task_id)] if task_id else []
    for key, value in (extra_info or {}).items():
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        parts.append(f"{key} {value}")
    return "  ·  ".join(parts)


def _figure(
    n_panels: int = 1,
    ncols: Optional[int] = None,
    panel_size: Tuple[float, float] = (5.2, 3.6),
    header_lines: int = 1,
):
    """A figure with a header strip on top and ``n_panels`` axes below it.

    Returns ``(fig, header, axes)``; ``header`` is the sub-figure that
    :func:`_draw_header` writes into, so titles never overlap the panels.
    """
    ncols = max(1, min(n_panels, ncols or 3))
    nrows = math.ceil(n_panels / ncols)
    body_h = panel_size[1] * nrows
    header_h = _HEADER_TITLE_IN + _HEADER_LINE_IN * header_lines
    fig = plt.figure(figsize=(panel_size[0] * ncols, body_h + header_h), layout="constrained")
    header, body = fig.subfigures(2, 1, height_ratios=[header_h, body_h])
    axes = list(body.subplots(nrows, ncols, squeeze=False).ravel())
    for ax in axes[n_panels:]:
        ax.remove()
    return fig, header, axes[:n_panels]


def _draw_header(header, chart: str, model_name: Optional[str], lines: Sequence[str]) -> None:
    """Title ``<model> · <chart>`` and gray detail lines, left-aligned."""
    title = f"{model_name}  ·  {chart}" if model_name else chart
    header.text(0.0, 1.0, title, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    height = _HEADER_TITLE_IN + _HEADER_LINE_IN * max(1, len(lines))
    for i, line in enumerate(line for line in lines if line):
        y = 1.0 - (_HEADER_TITLE_IN + _HEADER_LINE_IN * i) / height
        header.text(0.0, y, line, ha="left", va="top", fontsize=9, color=INK_MUTED)


def _display_name(metric: str) -> str:
    """``val_ndcg@10`` → ``NDCG@10``; ``binary_accuracy`` → ``Binary accuracy``."""
    name = metric[4:] if metric.startswith("val_") else metric
    base, _, k = name.partition("@")
    words = [_ACRONYMS.get(w, w) for w in base.split("_") if w]
    text = " ".join(words) or name
    if text[:1].islower():
        text = text[0].upper() + text[1:]
    return f"{text}@{k}" if k else text


def selected_epoch_row(
    history_df: pd.DataFrame, monitor_metric: str = "val_loss", monitor_mode: str = "min", constraint: str = ""
) -> Optional[int]:
    """Row of ``history_df`` that ``ModelCheckpoint`` kept: best ``monitor_metric`` for ``monitor_mode``.

    Same rule as ``metadata.json``'s ``history.best_epoch``, including the
    ``monitor_constraint`` selection (:func:`mars_rec.selection.select_epoch`).
    ``None`` when the column is missing or empty.
    """
    if monitor_metric not in history_df.columns:
        return None
    values = history_df[monitor_metric].dropna()
    if values.empty:
        return None
    if constraint:
        from mars_rec.selection import parse_constraints, select_epoch

        label, _ = select_epoch(history_df, monitor_metric, monitor_mode, parse_constraints(constraint))
        return None if label is None else int(history_df.index.get_loc(label))
    label = values.idxmax() if monitor_mode == "max" else values.idxmin()
    return int(history_df.index.get_loc(label))


def _density_histogram(ax, values: np.ndarray, color, max_kde_points: int = 10_000) -> None:
    """Density histogram plus a Gaussian KDE line (Scott's bandwidth)."""
    ax.hist(values, bins="auto", density=True, color=color, edgecolor=SURFACE, linewidth=0.5, alpha=0.55)
    std = values.std()
    if len(values) < 2 or std == 0:
        return  # a KDE is undefined for a single or constant value
    # Subsample for the KDE: its cost is O(n * grid) and the curve is a summary.
    if len(values) > max_kde_points:
        values = np.random.default_rng(0).choice(values, size=max_kde_points, replace=False)
    bandwidth = std * len(values) ** (-1 / 5)
    grid = np.linspace(values.min(), values.max(), 200)
    z = (grid[:, None] - values[None, :]) / bandwidth
    density = np.exp(-0.5 * z**2).sum(axis=1) / (len(values) * bandwidth * np.sqrt(2 * np.pi))
    ax.plot(grid, density, color=color, linewidth=2)


def _operating_point_label(threshold: float, threshold_source: Optional[str]) -> str:
    source = f" ({threshold_source})" if threshold_source else ""
    return f"p ≥ {threshold:.3g}{source}"


def _annotate_point(ax, x: float, y: float, text: str) -> None:
    """Ink ring on the curve plus a boxed label, placed away from the nearest edge."""
    ax.plot(x, y, "o", markersize=10, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.5, zorder=5)
    dx = -16 if x > 0.55 else 16
    dy = -36 if y > 0.45 else 24
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha="right" if dx < 0 else "left",
        multialignment="left",
        fontsize=8.5,
        color=INK,
        arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=0.8),
        bbox=_BOX,
        zorder=6,
    )


# =============================================================================
# Training history
# =============================================================================


@_styled
def plot_history(
    history_df: pd.DataFrame,
    model_name: Optional[str] = None,
    task_id: Optional[str] = None,
    extra_info: Optional[dict] = None,
    monitor_metric: Optional[str] = None,
    monitor_mode: Optional[str] = None,
    constraint: str = "",
) -> Figure:
    """Plot training history curves (train vs validation) for each metric.

    One panel per training metric (with its ``val_`` counterpart). When the
    monitored metric only exists on validation (e.g. ``val_ndcg@10`` from
    ranking validation) it gets its own panel, drawn first. Every panel marks
    the epoch the checkpoint kept, i.e. the best ``monitor_metric`` for
    ``monitor_mode`` (default ``val_loss`` / ``min``, as in training).

    Args:
        history_df: DataFrame with columns epoch, metric, val_metric, ...
        model_name: Model class name for the title.
        task_id: Task ID hash for identification.
        extra_info: Dict of extra metadata to show (e.g. lr, batch_size).
        monitor_metric: Metric that selected the checkpoint (default ``val_loss``).
        monitor_mode: ``"min"`` or ``"max"`` (default ``"min"``).
        constraint: ``monitor_constraint`` of the run. The kept epoch follows the
            constrained rule, and every constrained validation-only metric gets a
            panel with its bound as a dotted line.
    """
    from mars_rec.selection import parse_constraints

    bounds = parse_constraints(constraint)
    monitor_metric = monitor_metric or "val_loss"
    monitor_mode = monitor_mode or "min"
    columns = list(history_df.columns)
    epochs = (
        history_df["epoch"].to_numpy() if "epoch" in history_df.columns else np.arange(len(history_df), dtype=float)
    )
    train_metrics = [c for c in columns if c != "epoch" and not c.startswith(("val_", "running_"))]

    panels: List[Tuple[str, List[Tuple[str, str, str]]]] = []
    if monitor_metric in columns and monitor_metric.startswith("val_") and monitor_metric[4:] not in train_metrics:
        panels.append((monitor_metric, [("Validation", monitor_metric, VALIDATION_COLOR)]))
    for bound in bounds:
        name = bound.metric
        if name in columns and name.startswith("val_") and name[4:] not in train_metrics and name != monitor_metric:
            if name not in [p for p, _ in panels]:
                panels.append((name, [("Validation", name, VALIDATION_COLOR)]))
    for metric in train_metrics:
        series = [("Train", metric, TRAIN_COLOR)]
        if f"val_{metric}" in columns:
            series.append(("Validation", f"val_{metric}", VALIDATION_COLOR))
        panels.append((metric, series))

    row = selected_epoch_row(history_df, monitor_metric, monitor_mode, constraint)
    selected = None if row is None else epochs[row]
    lines = [_subtitle(task_id, extra_info)]
    if selected is not None:
        rule = f"the {monitor_mode} of {monitor_metric}"
        if bounds:
            rule += " subject to " + ", ".join(str(b) for b in bounds)
        lines.append(f"Checkpoint: epoch {selected:g}, {rule} (dashed line)")

    fig, header, axes = _figure(max(1, len(panels)), panel_size=(5.0, 3.5), header_lines=len(lines))
    _draw_header(header, "Training history", model_name, lines)

    if not panels:
        axes[0].text(0.5, 0.5, "No metrics recorded", ha="center", va="center", color=INK_MUTED)
        axes[0].set_axis_off()
        return fig

    for ax, (metric, series) in zip(axes, panels):
        for label, column, color in series:
            ax.plot(
                epochs,
                history_df[column].to_numpy(dtype=float),
                color=color,
                label=label,
                marker="o",
                markersize=5,
                markeredgecolor=SURFACE,
                markeredgewidth=1,
            )
        if selected is not None:
            ax.axvline(selected, color=INK_MUTED, linestyle="--", linewidth=1, zorder=1)
            monitored = [column for _, column, _ in series if column == monitor_metric]
            if monitored:
                value = float(history_df[monitor_metric].iloc[row])
                ax.plot(
                    selected,
                    value,
                    "o",
                    markersize=11,
                    markerfacecolor="none",
                    markeredgecolor=INK,
                    markeredgewidth=1.5,
                    zorder=5,
                )
                ax.annotate(
                    f"{value:.4g}",
                    xy=(selected, value),
                    xytext=(8, 8),
                    textcoords="offset points",
                    fontsize=8.5,
                    color=INK,
                    fontweight="bold",
                )

        for bound in bounds:
            if any(column == bound.metric for _, column, _ in series):
                ax.axhline(bound.bound, color=INK_MUTED, linestyle=":", linewidth=1.2, zorder=1)
        title = _display_name(metric)
        if metric == monitor_metric or f"val_{metric}" == monitor_metric:
            title += "  ·  monitored"
        elif any(b.metric in (metric, f"val_{metric}") for b in bounds):
            title += "  ·  constrained"
        ax.set_title(title)
        ax.set_xlabel("Epoch", color=INK_MUTED, fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if len(series) > 1:
            ax.legend(loc="best")
        _despine(ax)

    return fig


# =============================================================================
# Score distribution
# =============================================================================


@_styled
def plot_scores(
    scores: np.ndarray,
    model_name: Optional[str] = None,
    task_id: Optional[str] = None,
    extra_info: Optional[dict] = None,
    score_label: str = "Model score",
    relevant: Optional[np.ndarray] = None,
) -> Figure:
    """Plot the distribution of prediction scores on the test set.

    With ``relevant``, two densities share the axis: the scores of the relevant
    candidates (blue) and ``scores`` as the other candidates (gray), each with
    its median, plus the share of (relevant, other) pairs the model orders
    correctly. Without it, one density of ``scores`` with its mean and median.

    Args:
        scores: Array of prediction scores (the other candidates when ``relevant`` is given).
        model_name: Model class name for the title.
        task_id: Task ID hash for identification.
        extra_info: Dict of extra metadata to show.
        score_label: x-axis label; say what the score is (e.g. ``"Model score (logit)"``).
        relevant: Scores of the relevant candidates (optional).
    """
    scores = np.asarray(scores, dtype=float).ravel()
    relevant = None if relevant is None else np.asarray(relevant, dtype=float).ravel()
    split = relevant is not None and len(relevant) > 0 and len(scores) > 0

    fig, header, (ax,) = _figure(1, panel_size=(7.0, 4.0))
    _draw_header(header, "Score distribution", model_name, [_subtitle(task_id, extra_info)])

    if not split:
        _density_histogram(ax, scores, MODEL_COLOR)
        mean_val = float(np.mean(scores))
        median_val = float(np.median(scores))
        ax.axvline(mean_val, color=INK, linestyle="--", linewidth=1.2, label=f"Mean {mean_val:.4g}")
        ax.axvline(median_val, color=INK_MUTED, linestyle=":", linewidth=1.5, label=f"Median {median_val:.4g}")
        stats_text = (
            f"N    {len(scores):,}\nStd  {np.std(scores):.4g}\nMin  {scores.min():.4g}\nMax  {scores.max():.4g}"
        )
    else:
        _density_histogram(ax, scores, REFERENCE_COLOR)
        _density_histogram(ax, relevant, MODEL_COLOR)
        for values, color, label in (
            (relevant, MODEL_COLOR, "Relevant items"),
            (scores, REFERENCE_COLOR, "Other candidates"),
        ):
            median = float(np.median(values))
            ax.axvline(median, color=color, linestyle="--", linewidth=1.5, label=f"{label} (median {median:.3g})")
        from sklearn.metrics import roc_auc_score

        labels = np.concatenate([np.ones(len(relevant)), np.zeros(len(scores))])
        ordered = roc_auc_score(labels, np.concatenate([relevant, scores]))
        stats_text = (
            f"{'':<15}{'relevant':>9}{'other':>9}\n"
            f"{'N':<15}{len(relevant):>9,}{len(scores):>9,}\n"
            f"{'Median':<15}{np.median(relevant):>9.3g}{np.median(scores):>9.3g}\n"
            f"{'P(rel > other)':<15}{ordered:>9.3f}"
        )

    # Split view: the relevant density peaks high on the right, so the box goes
    # under the legend on the left, where the low-score tail leaves room.
    ax.text(
        0.02 if split else 0.98,
        0.78 if split else 0.96,
        stats_text,
        transform=ax.transAxes,
        fontsize=8.5,
        va="top",
        ha="left" if split else "right",
        bbox=_BOX,
        family="monospace",
        color=INK,
    )

    ax.set_xlabel(score_label, color=INK_MUTED, fontsize=9)
    ax.set_ylabel("Density", color=INK_MUTED, fontsize=9)
    ax.legend(loc="upper left")
    _despine(ax)
    return fig


# =============================================================================
# Ranking metrics vs. the popularity baseline
# =============================================================================

_ACCURACY_FAMILIES = ["ndcg", "hit_rate", "recall", "precision", "mrr", "map"]
_BEYOND_ACCURACY_FAMILIES = ["coverage", "novelty", "gini", "avg_popularity"]
_FAMILY_NOTES = {
    "coverage": "share of the catalog recommended",
    "novelty": "higher = less popular items",
    "gini": "lower = exposure spread more evenly",
    "avg_popularity": "lower = less popular items",
}
_METRIC_KEY = re.compile(r"^(?P<family>.+)@(?P<k>\d+)$")


def _metric_families(metrics: Mapping[str, float]) -> Dict[str, Dict[int, float]]:
    families: Dict[str, Dict[int, float]] = {}
    for key, value in metrics.items():
        match = _METRIC_KEY.match(key)
        if match and value is not None and np.isfinite(value):
            families.setdefault(match["family"], {})[int(match["k"])] = float(value)
    return families


@_styled
def plot_ranking_metrics(
    metrics: Mapping[str, float],
    baseline: Optional[Mapping[str, float]] = None,
    model_name: Optional[str] = None,
    task_id: Optional[str] = None,
    extra_info: Optional[dict] = None,
    baseline_label: str = "Popularity",
    intervals: Optional[Mapping[str, Mapping[str, Sequence[float]]]] = None,
) -> Optional[Figure]:
    """Grouped bars of the model's ``<metric>@k`` values next to a baseline.

    One panel per metric family (accuracy first, then beyond-accuracy), one
    bar pair per cut-off ``k``. Accuracy panels label each model bar with
    its relative difference to the baseline. A family whose values equal an
    earlier one's at every ``k`` (``recall`` and ``hit_rate`` with one relevant
    item per query, ``map`` and ``mrr``) is drawn once. Returns ``None`` when
    ``metrics`` holds no ``<metric>@k`` entries.

    With ``intervals`` (:func:`mars_rec.evaluation.paired_bootstrap_ci`), bars get
    error bars and the relative difference gets its interval below it; the
    label is bold when that interval excludes 0.

    Args:
        metrics: Model metrics, e.g. ``{"ndcg@10": 0.37, ...}``.
        baseline: Baseline metrics with the same keys (optional).
        model_name: Model class name for the title.
        task_id: Task ID hash for identification.
        extra_info: Dict of extra metadata to show.
        baseline_label: Legend name of the baseline.
        intervals: Confidence intervals per ``<metric>@k`` (``model``, ``baseline``,
            ``relative_difference`` as ``[lo, hi]``), optional.
    """
    intervals = intervals or {}
    model = _metric_families(metrics)
    base = _metric_families(baseline or {})
    if not model:
        return None

    ordered = [f for f in _ACCURACY_FAMILIES + _BEYOND_ACCURACY_FAMILIES if f in model]
    ordered += sorted(f for f in model if f not in ordered)
    families: List[str] = []
    for family in ordered:
        duplicate = any(model[family] == model[f] and base.get(family) == base.get(f) for f in families)
        if not duplicate:
            families.append(family)

    lines = [_subtitle(task_id, extra_info)]
    if intervals:
        lines.append(
            "Error bars: 95% bootstrap interval over users. Labels: model vs "
            f"{baseline_label.lower()}, bold when the interval of the difference excludes 0."
        )
    fig, header, axes = _figure(len(families), ncols=4, panel_size=(3.4, 3.0), header_lines=len(lines))
    _draw_header(header, "Ranking metrics", model_name, lines)

    def error_bars(ax, xs, values, keys, side):
        spans = [intervals.get(key, {}).get(side) for key in keys]
        if not all(spans):
            return max(values)
        low = [v - lo for v, (lo, _) in zip(values, spans)]
        high = [hi - v for v, (_, hi) in zip(values, spans)]
        ax.errorbar(xs, values, yerr=[low, high], fmt="none", ecolor=INK, elinewidth=1, capsize=2.5, zorder=4)
        return max(hi for _, hi in spans)

    width = 0.38
    for ax, family in zip(axes, families):
        ks = sorted(model[family])
        x = np.arange(len(ks))
        has_base = all(k in base.get(family, {}) for k in ks)
        model_vals = [model[family][k] for k in ks]
        offset = width / 2 if has_base else 0
        keys = [f"{family}@{k}" for k in ks]
        ax.bar(x - offset, model_vals, width, color=MODEL_COLOR, edgecolor=SURFACE, linewidth=1, label="Model")
        top = error_bars(ax, x - offset, model_vals, keys, "model")
        if has_base:
            base_vals = [base[family][k] for k in ks]
            ax.bar(
                x + offset,
                base_vals,
                width,
                color=REFERENCE_COLOR,
                edgecolor=SURFACE,
                linewidth=1,
                label=baseline_label,
            )
            top = max(top, error_bars(ax, x + offset, base_vals, keys, "baseline"))
            if family not in _BEYOND_ACCURACY_FAMILIES:
                for xi, key, m, b in zip(x, keys, model_vals, base_vals):
                    if b <= 0:
                        continue
                    text, strong = f"{(m - b) / b:+.0%}", False
                    span = intervals.get(key, {}).get("relative_difference")
                    if span:
                        lo, hi = span
                        text += f"\n[{lo:+.0%}, {hi:+.0%}]"
                        strong = lo > 0 or hi < 0
                    pair_top = max(
                        [m, b] + [intervals.get(key, {}).get(side, [0, 0])[1] for side in ("model", "baseline")]
                    )
                    ax.annotate(
                        text,
                        xy=(xi, pair_top),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        linespacing=1.1,
                        color=INK if strong else INK_MUTED,
                        fontweight="bold" if strong else "normal",
                    )
        headroom = 1.35 if intervals and has_base and family not in _BEYOND_ACCURACY_FAMILIES else 1.18
        ax.set_ylim(0, top * headroom if top > 0 else 1)
        ax.set_xticks(x, [f"@{k}" for k in ks])
        ax.grid(axis="x", visible=False)
        ax.set_title(_display_name(family))
        note = _FAMILY_NOTES.get(family)
        if note:
            ax.text(0.0, 1.0, note, transform=ax.transAxes, fontsize=7.5, color=INK_MUTED, va="bottom")
            ax.set_title(_display_name(family), pad=16)
        _despine(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    if len(handles) > 1:
        header.legend(handles, labels, loc="upper right", ncols=len(handles), frameon=False)
    return fig


# =============================================================================
# Binary classification: confusion matrix, ROC, precision-recall
# =============================================================================


@_styled
def plot_group_exposure(
    metrics: Mapping[str, float],
    target: Mapping[str, float],
    baseline: Optional[Mapping[str, float]] = None,
    k: int = 10,
    model_name: Optional[str] = None,
    task_id: Optional[str] = None,
    extra_info: Optional[dict] = None,
    baseline_label: str = "Popularity",
) -> Optional[Figure]:
    """Item-group exposure at ``k``: each group's share vs its target, and its recall.

    Left: ``group_share_<g>@k`` of the model (and the baseline) as horizontal
    bars, the target share as a tick. Right: ``recall_g<g>@k``, when any group
    has relevant items. The header lists ``exposure_tv``, ``min_share_ratio``,
    ``rsp`` and ``reo`` at ``k``. Returns ``None`` without group shares at ``k``.

    Args:
        metrics: Model metrics (:func:`mars_rec.evaluation.compute_group_exposure_metrics`).
        target: ``{label: target share}``.
        baseline: Baseline metrics with the same keys (optional).
        k: Cut-off to draw.
        model_name: Model class name for the title.
        task_id: Task ID hash for identification.
        extra_info: Dict of extra metadata to show.
        baseline_label: Legend name of the baseline.
    """
    baseline = baseline or {}
    labels = list(target)
    if not labels or not all(f"group_share_{g}@{k}" in metrics for g in labels):
        return None
    recall = [metrics.get(f"recall_g{g}@{k}", float("nan")) for g in labels]
    has_recall = any(np.isfinite(recall))
    summary = [
        f"{name} {metrics[f'{key}@{k}']:.3f}"
        for key, name in (
            ("exposure_tv", "TV"),
            ("min_share_ratio", "min share/target"),
            ("rsp", "RSP"),
            ("reo", "REO"),
        )
        if f"{key}@{k}" in metrics and np.isfinite(metrics[f"{key}@{k}"])
    ]
    lines = [_subtitle(task_id, extra_info), f"@{k}: " + "  ·  ".join(summary) if summary else ""]
    height = max(2.6, 0.32 * len(labels) + 1.2)
    fig, header, axes = _figure(2 if has_recall else 1, ncols=2, panel_size=(5.0, height), header_lines=len(lines))
    _draw_header(header, f"Item-group exposure @{k}", model_name, lines)

    y = np.arange(len(labels))[::-1]
    with_base = all(f"group_share_{g}@{k}" in baseline for g in labels)
    height_bar = 0.38 if with_base else 0.6
    offset = height_bar / 2 if with_base else 0

    def bars(ax, key: str, title: str, with_target: bool) -> None:
        model_vals = [metrics.get(key.format(g=g), np.nan) for g in labels]
        ax.barh(y + offset, np.nan_to_num(model_vals), height_bar, color=MODEL_COLOR, label="Model")
        if with_base:
            base_vals = [baseline.get(key.format(g=g), np.nan) for g in labels]
            ax.barh(y - offset, np.nan_to_num(base_vals), height_bar, color=REFERENCE_COLOR, label=baseline_label)
        if with_target:
            ax.scatter(
                [target[g] for g in labels], y, marker="|", s=260, linewidths=2.2, color=INK, zorder=5, label="Target"
            )
        ax.set_yticks(y, labels)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        _despine(ax)

    bars(axes[0], "group_share_{g}@" + str(k), "Exposure share", with_target=True)
    axes[0].legend(loc="lower right")
    if has_recall:
        bars(axes[1], "recall_g{g}@" + str(k), "Recall per group", with_target=False)
        axes[1].set_xlim(0, 1)
    return fig


@_styled
def plot_confusion_matrix(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float = 0.5,
    model_name: Optional[str] = None,
    task_id: Optional[str] = None,
    extra_info: Optional[dict] = None,
    threshold_source: Optional[str] = None,
    reference_positive_rate: Optional[float] = None,
) -> Figure:
    """Plot a confusion matrix for binary classification.

    Args:
        y_true: Ground truth binary labels (0/1).
        y_scores: Model prediction scores (probabilities after sigmoid).
        threshold: Decision threshold for converting scores to labels.
        model_name: Model class name for the title.
        task_id: Task ID hash for identification.
        extra_info: Dict of extra metadata to show.
        threshold_source: Where ``threshold`` comes from (e.g. ``"validation"``), shown next to it.
        reference_positive_rate: Positive rate of the split the threshold was chosen on,
            shown next to this split's rate (probabilities follow the rate the model was trained on).
    """
    y_true = np.array(y_true).astype(int)
    y_pred = (np.array(y_scores) >= threshold).astype(int)

    # Force a 2x2 matrix even when one class is absent from the predictions
    # (or labels). Without ``labels=[0, 1]`` sklearn drops missing classes,
    # leaving cm shape (1, 1) and the downstream ``set_xticklabels`` call
    # for 2 labels raises ``FixedLocator (1) does not match labels (2)`` —
    # which kills ``_save_test_set_predictions`` mid-task.
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # avoid division-by-zero on empty rows
    cm_norm = cm.astype(float) / row_sums

    fig, header, (ax, side) = _figure(2, ncols=2, panel_size=(3.6, 3.9))
    _draw_header(header, "Confusion matrix", model_name, [_subtitle(task_id, extra_info)])
    side.set_axis_off()

    cmap = LinearSegmentedColormap.from_list("mars_rec_blue", [SURFACE, MODEL_COLOR], N=256)
    # Heatmap: cell (i, j) spans [j, j+1] x [i, i+1], row 0 at the top.
    ax.pcolormesh(cm_norm, cmap=cmap, vmin=0, vmax=1, edgecolors=SURFACE, linewidth=2)
    ax.set_xlim(0, cm.shape[1])
    ax.set_ylim(cm.shape[0], 0)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(cm.shape[1]) + 0.5)
    ax.set_yticks(np.arange(cm.shape[0]) + 0.5)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            share = cm_norm[i, j]
            text_color = SURFACE if share > 0.55 else INK
            ax.text(
                j + 0.5,
                i + 0.4,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                fontsize=18,
                fontweight="bold",
                color=text_color,
            )
            ax.text(j + 0.5, i + 0.66, f"{share:.1%} of row", ha="center", va="center", fontsize=8.5, color=text_color)

    ax.set_xlabel("Predicted", color=INK_MUTED, fontsize=9, labelpad=6)
    ax.set_ylabel("Actual", color=INK_MUTED, fontsize=9, labelpad=6)
    ax.set_xticklabels(["Negative (0)", "Positive (1)"])
    ax.set_yticklabels(["Negative (0)", "Positive (1)"], rotation=0)
    ax.tick_params(length=0)

    tn, fp, fn, tp = cm.ravel()
    total = max(1, tn + fp + fn + tp)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    rate_lines = f"Positives  {(tp + fn) / total:.1%} of rows"
    if reference_positive_rate is not None:
        rate_lines += f"\n           {reference_positive_rate:.1%} on {threshold_source or 'reference'}"
    metrics_text = (
        f"Threshold  {_operating_point_label(threshold, threshold_source)}\n"
        f"Accuracy   {(tp + tn) / total:.4f}\n"
        f"Precision  {precision:.4f}\n"
        f"Recall     {recall:.4f}\n"
        f"F1 score   {f1:.4f}\n"
        f"{rate_lines}"
    )
    side.text(0.0, 0.5, metrics_text, fontsize=8.5, va="center", ha="left", bbox=_BOX, family="monospace", color=INK)
    return fig


@_styled
def plot_roc_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    model_name: Optional[str] = None,
    task_id: Optional[str] = None,
    extra_info: Optional[dict] = None,
    threshold: Optional[float] = None,
    threshold_source: Optional[str] = None,
) -> Figure:
    """Plot ROC curve with AUC for binary classification.

    Args:
        y_true: Ground truth binary labels (0/1).
        y_scores: Model prediction scores (probabilities).
        model_name: Model class name for the title.
        task_id: Task ID hash for identification.
        extra_info: Dict of extra metadata to show.
        threshold: Operating threshold to mark on the curve (chosen elsewhere, e.g. on
            validation, so the plot does not pick it on the data it shows). ``None``: no marker.
        threshold_source: Where ``threshold`` comes from, shown in its label.
    """
    y_true = np.array(y_true).astype(int)
    y_scores = np.array(y_scores, dtype=float)

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    fig, header, (ax,) = _figure(1, panel_size=(5.4, 4.8))
    _draw_header(header, "ROC curve", model_name, [_subtitle(task_id, extra_info)])

    ax.plot([0, 1], [0, 1], color=REFERENCE_COLOR, linestyle="--", linewidth=1, label="Random (AUC 0.5)")
    ax.plot(fpr, tpr, color=MODEL_COLOR, label=f"Model (AUC {roc_auc:.4f})")

    if threshold is not None:
        predicted = y_scores >= threshold
        point_tpr = float(predicted[y_true == 1].mean()) if (y_true == 1).any() else 0.0
        point_fpr = float(predicted[y_true == 0].mean()) if (y_true == 0).any() else 0.0
        _annotate_point(
            ax,
            point_fpr,
            point_tpr,
            f"{_operating_point_label(threshold, threshold_source)}\nTPR {point_tpr:.3f}  ·  FPR {point_fpr:.3f}",
        )

    ax.set_xlabel("False positive rate", color=INK_MUTED, fontsize=9)
    ax.set_ylabel("True positive rate", color=INK_MUTED, fontsize=9)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_aspect("equal")
    ax.legend(loc="lower right")
    _despine(ax)
    return fig


@_styled
def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    model_name: Optional[str] = None,
    task_id: Optional[str] = None,
    extra_info: Optional[dict] = None,
    threshold: Optional[float] = None,
    threshold_source: Optional[str] = None,
) -> Figure:
    """Plot Precision-Recall curve for binary classification.

    Args:
        y_true: Ground truth binary labels (0/1).
        y_scores: Model prediction scores (probabilities).
        model_name: Model class name for the title.
        task_id: Task ID hash for identification.
        extra_info: Dict of extra metadata to show.
        threshold: Operating threshold to mark on the curve (chosen elsewhere, e.g. on
            validation). ``None``: no marker.
        threshold_source: Where ``threshold`` comes from, shown in its label.
    """
    y_true = np.array(y_true).astype(int)
    y_scores = np.array(y_scores, dtype=float)

    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    ap = average_precision_score(y_true, y_scores)
    positive_rate = y_true.sum() / len(y_true)

    fig, header, (ax,) = _figure(1, panel_size=(5.4, 4.8))
    _draw_header(header, "Precision-recall curve", model_name, [_subtitle(task_id, extra_info)])

    ax.axhline(
        positive_rate,
        color=REFERENCE_COLOR,
        linestyle="--",
        linewidth=1,
        label=f"Random (positive rate {positive_rate:.3f})",
    )
    ax.plot(recall, precision, color=MODEL_COLOR, label=f"Model (AP {ap:.4f})")

    if threshold is not None:
        predicted = y_scores >= threshold
        n_predicted = int(predicted.sum())
        point_precision = float(y_true[predicted].mean()) if n_predicted else 1.0
        point_recall = float(predicted[y_true == 1].mean()) if (y_true == 1).any() else 0.0
        _annotate_point(
            ax,
            point_recall,
            point_precision,
            f"{_operating_point_label(threshold, threshold_source)}\nP {point_precision:.3f}  ·  R {point_recall:.3f}",
        )

    ax.set_xlabel("Recall", color=INK_MUTED, fontsize=9)
    ax.set_ylabel("Precision", color=INK_MUTED, fontsize=9)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([0, 1.05])
    ax.legend(loc="lower left")
    _despine(ax)
    return fig


@_styled
def plot_pareto_front(
    runs: pd.DataFrame,
    front: pd.DataFrame,
    objectives: Sequence[Tuple[str, str]],
    select_on: str = "val",
    group_column: str = "group",
) -> Figure:
    """Runs on the first two objectives of the selection split, the Pareto front highlighted.

    ``runs`` and ``front`` have ``"<split>:<metric>"`` columns
    (:mod:`mars_rec.tradeoff`). Every run is a dot coloured by its group; the
    front's runs are ringed and joined in order of the first objective. The
    axes say whether higher or lower is better.

    Args:
        runs: All runs with both objectives on ``select_on``.
        front: The non-dominated runs (:func:`mars_rec.tradeoff.pareto_front`).
        objectives: ``[(metric, "min" | "max"), ...]``; the first two are drawn.
        select_on: The split the front was computed on.
        group_column: Column that colours the runs.
    """
    (x_metric, x_mode), (y_metric, y_mode) = objectives[:2]
    x_col, y_col = f"{select_on}:{x_metric}", f"{select_on}:{y_metric}"
    runs = runs.dropna(subset=[x_col, y_col])
    lines = [
        f"{len(front)} of {len(runs)} runs non-dominated on the {select_on} split"
        + (f"  ·  {len(objectives) - 2} more objective(s) not drawn" if len(objectives) > 2 else "")
    ]
    fig, header, axes = _figure(1, panel_size=(6.4, 4.4), header_lines=len(lines))
    _draw_header(header, "Pareto front", None, lines)
    ax = axes[0]
    groups = list(dict.fromkeys(runs[group_column].astype(str))) if group_column in runs else ["runs"]
    for i, group in enumerate(groups):
        part = runs[runs[group_column].astype(str) == group] if group_column in runs else runs
        ax.scatter(part[x_col], part[y_col], s=28, color=PALETTE[i % len(PALETTE)], alpha=0.75, label=group, zorder=3)
    ordered = front.dropna(subset=[x_col, y_col]).sort_values(x_col)
    ax.plot(ordered[x_col], ordered[y_col], color=INK, linewidth=1.2, drawstyle="steps-post", zorder=2)
    ax.scatter(
        ordered[x_col],
        ordered[y_col],
        s=90,
        facecolors="none",
        edgecolors=INK,
        linewidths=1.4,
        zorder=4,
        label="Pareto front",
    )
    arrow = {"max": "↑ better", "min": "↓ better"}
    ax.set_xlabel(f"{_display_name(x_metric)} ({select_on}, {'→' if x_mode == 'max' else '←'} better)")
    ax.set_ylabel(f"{_display_name(y_metric)} ({select_on}, {arrow[y_mode]})")
    ax.legend(loc="best", fontsize=8)
    _despine(ax)
    return fig
