"""ROC-AUC is not defined for embedding losses: ``forward()`` returns ``[N, D]``
query embeddings, which the multiclass branch used to read as class logits
(an ``IndexError``, logged and swallowed)."""

import types

from mars_rec.simulation.training import SupervisedModelTraining


def test_roc_auc_skipped_for_embedding_losses():
    ns = types.SimpleNamespace(loss_function="infonce")
    assert SupervisedModelTraining._compute_roc_auc(ns) == {}


def test_roc_auc_uses_raw_scores_for_every_loss():
    """Ranking losses (bpr / ranknet / lambdarank) output raw logits. The
    training path used to clip them to [0, 1], tying every negative logit."""
    import torch

    for loss in ("bpr", "ranknet", "lambdarank", "bce_logits", "mse"):
        ns = types.SimpleNamespace(
            loss_function=loss,
            _get_roc_auc_dataset=lambda: None,
            _forward_dataset=lambda _ds: (torch.tensor([-3.0, -1.0, -0.5, 2.0]), torch.tensor([0, 0, 1, 1])),
        )
        assert SupervisedModelTraining._compute_roc_auc(ns) == {"roc_auc": 1.0}, loss
