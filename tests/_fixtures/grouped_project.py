"""The dummy project plus item-group columns, for the group exposure metrics (issue #52).

``item_group`` is single-label (``low`` for items i0-i3, ``mid`` i4-i7, ``high``
i8-i11); ``item_tags`` is multi-label (a Python list per row).
"""

from __future__ import annotations

import pandas as pd

from mars_rec.meta_config import ProjectConfig
from tests._fixtures.dummy_project import DummyPrep, dummy_project_config


class GroupedPrep(DummyPrep):
    def read_data_frame(self) -> pd.DataFrame:
        df = super().read_data_frame()
        number = df["item_id"].str[1:].astype(int)
        df["item_group"] = pd.cut(number, [-1, 3, 7, 11], labels=["low", "mid", "high"]).astype(str)
        df["item_tags"] = [str(["even" if n % 2 == 0 else "odd"] + (["top"] if n < 3 else [])) for n in number]
        return df


grouped_project_config = ProjectConfig(
    **{**dummy_project_config.__dict__, "prepare_data_frames_task": GroupedPrep},
)
