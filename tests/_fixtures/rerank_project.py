"""The dummy project plus item attribute columns, for the rerankers (issue #56).

``genre`` is categorical (``a`` for items i0-i5, ``b`` i6-i11); ``item_vec`` is a
2-d vector per item (a Python list, written to the CSV as a string). Neither is
a model input: the rerankers read them from the split CSVs.
"""

from __future__ import annotations

import pandas as pd

from mars_rec.meta_config import ProjectConfig
from tests._fixtures.dummy_project import DummyPrep, dummy_project_config


class RerankPrep(DummyPrep):
    def read_data_frame(self) -> pd.DataFrame:
        df = super().read_data_frame()
        number = df["item_id"].str[1:].astype(int)
        df["genre"] = ["a" if n < 6 else "b" for n in number]
        df["item_vec"] = [str([1.0, 0.0] if n % 2 == 0 else [0.0, 1.0]) for n in number]
        df["timestamp"] = range(len(df))
        return df


rerank_project_config = ProjectConfig(
    **{**dummy_project_config.__dict__, "prepare_data_frames_task": RerankPrep},
)
