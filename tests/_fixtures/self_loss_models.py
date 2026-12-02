"""Self-loss models (``loss_function="dummy"``) for the validation-loss tests.

Both score with a dot product and train with BPR against uniformly sampled
negatives. :class:`BPRSelfLoss` exposes the loss through ``compute_loss``;
:class:`LegacyDummyBPR` returns it from ``forward()`` in training mode, the
pre-hook pattern, so it has no validation loss.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mars_rec.model.abstract import RecommenderModule


class _DotProduct(RecommenderModule):
    def __init__(self, project_config, index_mapping, n_factors: int = 4):
        super().__init__(project_config, index_mapping)
        self.user_emb = nn.Embedding(self._n_users, n_factors)
        self.item_emb = nn.Embedding(self._n_items, n_factors)

    def score(self, user_ids, item_ids):
        return (self.user_emb(user_ids) * self.item_emb(item_ids)).sum(-1)

    def bpr(self, user_ids, item_ids, targets):
        # Negatives drawn from the real items (indices 0-2 are reserved slots).
        neg = torch.randint(3, self._n_items, item_ids.shape, device=item_ids.device)
        per_row = -F.logsigmoid(self.score(user_ids, item_ids) - self.score(user_ids, neg))
        weight = (targets > 0).float()
        return (per_row * weight).sum() / weight.sum().clamp(min=1.0)


class BPRSelfLoss(_DotProduct):
    def forward(self, user_ids, item_ids):
        return self.score(user_ids, item_ids)

    def compute_loss(self, inputs, targets):
        user_ids, item_ids = inputs
        return self.bpr(user_ids, item_ids, targets)


class LegacyDummyBPR(_DotProduct):
    def forward(self, user_ids, item_ids):
        if self.training:
            # The pre-hook pattern only sees the inputs: every row counts as a positive.
            return self.bpr(user_ids, item_ids, torch.ones_like(user_ids, dtype=torch.float32))
        return self.score(user_ids, item_ids)
