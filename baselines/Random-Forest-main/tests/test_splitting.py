from __future__ import annotations

from src.data_loader import load_formulation_data
from src.splitting import scientific_groups


def test_same_source_records_receive_same_scientific_group(toy_json):
    data = load_formulation_data(toy_json)
    ids = list(data.X.index)
    groups = scientific_groups(data, ids)
    assert groups.loc[ids[0]] == groups.loc[ids[2]]
    assert groups.loc[ids[0]] != groups.loc[ids[1]]
