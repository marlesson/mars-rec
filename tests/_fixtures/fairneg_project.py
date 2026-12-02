"""The dummy project trained with the group-fair negative sampler (FairNeg, issue #55).

``item_group`` is ``low`` for items i0-i5 and ``high`` for i6-i11.
"""

from __future__ import annotations

import pandas as pd

from mars_rec.data.dataset import InteractionsWithGroupFairNegativeSamplingDataset
from mars_rec.meta_config import ProjectConfig
from tests._fixtures.dummy_project import DummyPrep, dummy_project_config


class FairNegPrep(DummyPrep):
    def read_data_frame(self) -> pd.DataFrame:
        df = super().read_data_frame()
        df["item_group"] = ["low" if int(i[1:]) < 6 else "high" for i in df["item_id"]]
        return df


fairneg_project_config = ProjectConfig(
    **{
        **dummy_project_config.__dict__,
        "prepare_data_frames_task": FairNegPrep,
        "dataset_class": InteractionsWithGroupFairNegativeSamplingDataset,
        "dataset_extra_params": {"group_column": "item_group"},
    },
)
