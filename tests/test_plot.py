"""Smoke tests for ``mars_rec.utils.plot``: every figure renders and saves.

The training task writes these plots into each run's output directory, so a
rendering error would abort the run after training finished.
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from mars_rec.utils import plot

RNG = np.random.default_rng(0)
Y_TRUE = RNG.integers(0, 2, size=200)
Y_SCORES = np.clip(Y_TRUE * 0.4 + RNG.random(200) * 0.6, 0, 1)
INFO = dict(model_name="Model", task_id="Task____1____abc", extra_info={"epochs": 3})


def _save(fig, tmp_path, name):
    assert isinstance(fig, Figure)
    path = tmp_path / name
    fig.savefig(path)
    matplotlib.pyplot.close(fig)
    assert path.stat().st_size > 0


def test_plot_history(tmp_path):
    history = pd.DataFrame(
        {"epoch": [0, 1, 2], "loss": [0.9, 0.5, 0.3], "val_loss": [1.0, 0.6, 0.5], "acc": [0.5, 0.7, 0.8]}
    )
    _save(plot.plot_history(history, **INFO), tmp_path, "history.jpg")


@pytest.mark.parametrize(
    "scores",
    [Y_SCORES, np.full(50, 0.5), np.array([0.3]), RNG.random(25_000)],
    ids=["normal", "constant", "single", "large"],
)
def test_plot_scores(tmp_path, scores):
    _save(plot.plot_scores(scores, **INFO), tmp_path, "scores.png")


@pytest.mark.parametrize(
    "y_true,y_scores",
    [(Y_TRUE, Y_SCORES), (np.ones(20, dtype=int), np.full(20, 0.9))],
    ids=["both-classes", "one-class"],
)
def test_plot_confusion_matrix(tmp_path, y_true, y_scores):
    fig = plot.plot_confusion_matrix(y_true, y_scores, threshold=0.5, **INFO)
    ax = fig.axes[0]
    # Count annotations sit at the cell centres of a 2x2 grid, row 0 on top.
    texts = {(round(t.get_position()[0], 2), t.get_text()) for t in ax.texts}
    assert any(x == 0.5 for x, _ in texts) and any(x == 1.5 for x, _ in texts)
    assert [lbl.get_text() for lbl in ax.get_xticklabels()] == ["Negative (0)", "Positive (1)"]
    assert ax.get_ylim() == (2.0, 0.0)
    _save(fig, tmp_path, "confusion.png")


def test_plot_roc_curve(tmp_path):
    _save(plot.plot_roc_curve(Y_TRUE, Y_SCORES, **INFO), tmp_path, "roc.png")


def test_plot_precision_recall_curve(tmp_path):
    _save(plot.plot_precision_recall_curve(Y_TRUE, Y_SCORES, **INFO), tmp_path, "pr.png")


def test_importing_plot_does_not_change_global_matplotlib_style():
    import importlib

    before = dict(matplotlib.rcParams)
    importlib.reload(plot)
    plot.plot_scores(Y_SCORES)
    assert dict(matplotlib.rcParams) == before


# ---------------------------------------------------------------------------
# Shared layout, epoch selection, ranking metrics, operating point
# ---------------------------------------------------------------------------


def _all_texts(fig):
    """Every text drawn on ``fig``, including its header sub-figure."""
    return [t.get_text() for t in fig.findobj(matplotlib.text.Text)]


RANKING_HISTORY = pd.DataFrame(
    {
        "epoch": [0, 1, 2, 3],
        "loss": [0.30, 0.25, 0.22, 0.20],
        "val_loss": [0.28, 0.29, 0.30, 0.31],  # best at epoch 0 ...
        "val_ndcg@10": [0.30, 0.35, 0.40, 0.38],  # ... but the checkpoint is epoch 2
        "val_ndcg@5": [0.2, 0.25, 0.3, 0.29],
    }
)


@pytest.mark.parametrize(
    "metric,mode,expected",
    [("val_loss", "min", 0), ("val_ndcg@10", "max", 2), ("missing", "min", None)],
)
def test_selected_epoch_row_follows_the_monitor(metric, mode, expected):
    assert plot.selected_epoch_row(RANKING_HISTORY, metric, mode) == expected


def test_plot_history_draws_a_validation_only_monitor_first_and_marks_the_kept_epoch():
    fig = plot.plot_history(RANKING_HISTORY, **INFO, monitor_metric="val_ndcg@10", monitor_mode="max")
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    # The monitored metric has no train counterpart: it gets its own panel, first.
    assert titles == ["NDCG@10  ·  monitored", "Loss"]
    # Every panel marks epoch 2 (the max of val_ndcg@10), not epoch 0 (the min of val_loss).
    for ax in fig.axes:
        vlines = [line for line in ax.get_lines() if line.get_linestyle() == "--"]
        assert [list(line.get_xdata()) for line in vlines] == [[2, 2]]
    texts = _all_texts(fig)
    assert any("Checkpoint: epoch 2, the max of val_ndcg@10" in t for t in texts)
    matplotlib.pyplot.close(fig)


def test_plot_history_defaults_to_val_loss_and_uses_integer_epochs():
    fig = plot.plot_history(RANKING_HISTORY[["epoch", "loss", "val_loss"]], **INFO)
    (ax,) = fig.axes
    assert ax.get_title(loc="left") == "Loss  ·  monitored"
    assert all(float(t).is_integer() for t in ax.get_xticks())
    assert any("Checkpoint: epoch 0, the min of val_loss" in t for t in _all_texts(fig))
    matplotlib.pyplot.close(fig)


def test_header_leaves_out_empty_parameters():
    fig = plot.plot_scores(
        Y_SCORES, model_name="M", task_id="T____1____abc", extra_info={"lr": 0.1, "lr_scheduler": ""}
    )
    texts = _all_texts(fig)
    assert "M  ·  Score distribution" in texts
    assert "abc  ·  lr 0.1" in texts
    assert not any("lr_scheduler" in t for t in texts)
    matplotlib.pyplot.close(fig)


def test_plot_scores_names_the_score_axis():
    fig = plot.plot_scores(Y_SCORES, score_label="Model score (logit)")
    assert fig.axes[0].get_xlabel() == "Model score (logit)"
    matplotlib.pyplot.close(fig)


@pytest.mark.parametrize(
    "metric,expected",
    [("val_ndcg@10", "NDCG@10"), ("binary_accuracy", "Binary accuracy"), ("hit_rate", "Hit rate"), ("loss", "Loss")],
)
def test_display_name(metric, expected):
    assert plot._display_name(metric) == expected


RANKING = {
    "ndcg@5": 0.30,
    "ndcg@10": 0.40,
    "hit_rate@5": 0.5,
    "hit_rate@10": 0.7,
    "recall@5": 0.5,  # equal to hit_rate (one relevant item per query): drawn once
    "recall@10": 0.7,
    "coverage@5": 0.2,
    "coverage@10": 0.3,
}
BASELINE = {k: v * 0.5 for k, v in RANKING.items()}


def test_plot_ranking_metrics_one_panel_per_family_with_baseline(tmp_path):
    fig = plot.plot_ranking_metrics(RANKING, BASELINE, **INFO)
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["NDCG", "Hit rate", "Coverage"]
    ndcg = fig.axes[0]
    assert [t.get_text() for t in ndcg.get_xticklabels()] == ["@5", "@10"]
    assert len(ndcg.patches) == 4  # model + baseline bar per k
    # Accuracy panels label the relative difference to the baseline; beyond-accuracy ones do not.
    assert [t.get_text() for t in ndcg.texts] == ["+100%", "+100%"]
    assert not [t for t in fig.axes[2].texts if "%" in t.get_text()]
    assert {"Model", "Popularity"} <= set(_all_texts(fig))
    _save(fig, tmp_path, "ranking.png")


def test_plot_ranking_metrics_without_baseline_or_metrics():
    fig = plot.plot_ranking_metrics({"ndcg@10": 0.4})
    assert len(fig.axes[0].patches) == 1
    matplotlib.pyplot.close(fig)
    assert plot.plot_ranking_metrics({"roc_auc": 0.7}) is None


def test_roc_and_pr_mark_the_given_threshold_not_one_picked_on_the_data():
    y_true = np.array([0, 0, 1, 1])
    y_scores = np.array([0.1, 0.6, 0.4, 0.9])
    fig = plot.plot_roc_curve(y_true, y_scores, threshold=0.5, threshold_source="validation")
    ring = [line for line in fig.axes[0].get_lines() if line.get_marker() == "o"]
    # p >= 0.5: one of two positives (TPR 0.5), one of two negatives (FPR 0.5).
    assert [(float(r.get_xdata()[0]), float(r.get_ydata()[0])) for r in ring] == [(0.5, 0.5)]
    assert any("p ≥ 0.5 (validation)" in t for t in _all_texts(fig))
    matplotlib.pyplot.close(fig)

    fig = plot.plot_precision_recall_curve(y_true, y_scores, threshold=0.5, threshold_source="validation")
    ring = [line for line in fig.axes[0].get_lines() if line.get_marker() == "o"]
    assert [(float(r.get_xdata()[0]), float(r.get_ydata()[0])) for r in ring] == [(0.5, 0.5)]
    matplotlib.pyplot.close(fig)

    fig = plot.plot_roc_curve(y_true, y_scores)
    assert not [line for line in fig.axes[0].get_lines() if line.get_marker() == "o"]
    matplotlib.pyplot.close(fig)


def test_confusion_matrix_reports_threshold_source_and_positive_rates():
    fig = plot.plot_confusion_matrix(
        Y_TRUE, Y_SCORES, threshold=0.3, threshold_source="validation", reference_positive_rate=0.06
    )
    box = next(t for t in _all_texts(fig) if t.startswith("Threshold"))
    assert "p ≥ 0.3 (validation)" in box
    assert "6.0% on validation" in box
    matplotlib.pyplot.close(fig)


def test_plot_scores_splits_relevant_from_other_candidates():
    other = RNG.normal(-4, 1, 2000)
    relevant = RNG.normal(-1, 1, 100)
    fig = plot.plot_scores(other, relevant=relevant, score_label="Model score (logit)")
    texts = _all_texts(fig)
    assert any(t.startswith("Relevant items (median") for t in texts)
    assert any(t.startswith("Other candidates (median") for t in texts)
    box = next(t for t in texts if "P(rel > other)" in t)
    assert float(box.split()[-1]) > 0.9  # relevant scores sit well above the others
    matplotlib.pyplot.close(fig)


def test_plot_ranking_metrics_draws_intervals_and_bolds_clear_differences():
    intervals = {
        "ndcg@5": {"model": [0.25, 0.35], "baseline": [0.1, 0.2], "relative_difference": [0.5, 1.5]},
        "ndcg@10": {"model": [0.3, 0.5], "baseline": [0.1, 0.3], "relative_difference": [-0.1, 2.0]},
    }
    fig = plot.plot_ranking_metrics(RANKING, BASELINE, intervals=intervals)
    ndcg = fig.axes[0]
    labels = {t.get_text(): t.get_fontweight() for t in ndcg.texts}
    assert labels == {"+100%\n[+50%, +150%]": "bold", "+100%\n[-10%, +200%]": "normal"}
    assert len(ndcg.collections) == 2  # error bars on the model and baseline bars
    assert not fig.axes[1].collections  # no intervals for hit_rate: no error bars
    assert any("95% bootstrap interval over users" in t for t in _all_texts(fig))
    matplotlib.pyplot.close(fig)
