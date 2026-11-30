"""``architecture.svg`` must show every module of the model and where the score comes out.

A two-tower model (``user_tower`` / ``item_tower`` as ``nn.Sequential``) used to
lose both towers: their names match no role pattern, so they got the role
"other", which the layout never drew. The score itself, computed in
``forward()`` by a dot product rather than by a module, was not drawn either.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from mars_rec.utils.style import PALETTE
from mars_rec.visualization import ROLE_COLORS, extract_model_ir, render_svg_flow, trace_model_shapes

PARAMS = {"recommender_module_class": "tests.TwoTower", "loss_function": "bce_logits"}


class TwoTower(nn.Module):
    def __init__(self, extra_dim: int = 0):
        super().__init__()
        self.extra_dim = extra_dim
        self.user_emb = nn.Embedding(10, 4)
        self.item_emb = nn.Embedding(10, 4)
        self.user_tower = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4))
        self.item_tower = nn.Sequential(nn.Linear(4 + extra_dim, 8), nn.ReLU(), nn.Linear(8, 4))
        self.scale = nn.Identity()  # matches no role: must still be drawn

    def forward(self, user_ids, item_ids):
        item = self.item_emb(item_ids)
        if self.extra_dim:
            item = torch.cat([item, torch.ones(item.shape[0], self.extra_dim)], dim=-1)
        score = (self.user_tower(self.user_emb(user_ids)) * self.item_tower(item)).sum(-1)
        return self.scale(score)


def _blocks(model, config, mapping, **trace_kwargs):
    trace = trace_model_shapes(model, config, mapping, **trace_kwargs)
    return {b.name: b for b in extract_model_ir(model, config, PARAMS, trace=trace).blocks}, trace


def test_sequential_towers_are_mlp_blocks(minimal_project_config, index_mapping_small):
    blocks, _ = _blocks(TwoTower(), minimal_project_config, index_mapping_small)
    assert blocks["user_tower"].role == blocks["item_tower"].role == "mlp"
    assert blocks["user_tower"].details == "Sequential 4 → 8 → 4"
    assert blocks["scale"].role == "other"


def test_the_forward_output_is_drawn_with_its_traced_shape(minimal_project_config, index_mapping_small):
    blocks, trace = _blocks(TwoTower(), minimal_project_config, index_mapping_small)
    assert trace["output"] == [2]
    output = blocks["_forward_output"]
    assert (output.role, output.shape_out, output.details) == ("output", "[B]", "loss: bce_logits")


def test_every_block_reaches_the_svg(tmp_path, minimal_project_config, index_mapping_small):
    model = TwoTower()
    ir = extract_model_ir(model, minimal_project_config, PARAMS)
    svg = open(render_svg_flow(ir, str(tmp_path / "arch.svg"))).read()
    for label in ("user_tower", "item_tower", "scale", "forward() output", "Other modules"):
        assert label in svg, label


def test_real_inputs_replace_the_synthetic_batch(minimal_project_config, index_mapping_small):
    # The synthetic batch cannot know a model-specific input contract; real rows can.
    model = TwoTower()
    inputs = [torch.tensor([3, 4, 5]), torch.tensor([3, 4, 6])]
    trace = trace_model_shapes(model, minimal_project_config, index_mapping_small, inputs=inputs)
    assert trace["error"] is None
    assert trace["output"] == [3]
    assert trace["shapes"]["user_tower"]["out"] == [3, 4]


def test_role_colors_come_from_the_shared_palette():
    assert set(ROLE_COLORS.values()) <= set(PALETTE)
