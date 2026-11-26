"""Group-aware splitting plus an auditable reconstruction of the MVRRAE split."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from .data_loader import FormulationData
from .utils import stable_json_hash


class _UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


@dataclass
class SplitData:
    assignments: pd.DataFrame
    train_ids: list[str]
    validation_ids: list[str]
    test_ids: list[str]

    @property
    def development_ids(self) -> list[str]:
        return self.train_ids + self.validation_ids


def scientific_groups(data: FormulationData, eligible_ids: list[str]) -> pd.Series:
    """Join samples sharing a source or an identical ingredient composition."""
    union = _UnionFind(eligible_ids)
    metadata = data.metadata.set_index("sample_id")
    by_source: dict[str, list[str]] = defaultdict(list)
    by_composition: dict[str, list[str]] = defaultdict(list)
    for sid in eligible_ids:
        source = str(metadata.loc[sid, "dataset_source"] or "").strip()
        if source:
            by_source[source].append(sid)
        row = data.X.loc[sid]
        composition = {
            name: None if pd.isna(value) else float(value)
            for name, value in row.items()
            if pd.isna(value) or float(value) != 0.0
        }
        by_composition[stable_json_hash(composition)].append(sid)
    for collections in (by_source, by_composition):
        for members in collections.values():
            for sid in members[1:]:
                union.union(members[0], sid)
    labels = {}
    for sid in eligible_ids:
        members = sorted(other for other in eligible_ids if union.find(other) == union.find(sid))
        labels[sid] = f"group_{stable_json_hash(members)[:12]}"
    return pd.Series(labels, name="group_id")


def recover_mvrrae_original_split(record_count: int, seed: int = 42) -> dict[int, str]:
    """Reproduce torch.random_split indices used by msc-project/train.py."""
    try:
        import torch

        generator = torch.Generator().manual_seed(seed)
        order = torch.randperm(record_count, generator=generator).tolist()
    except ImportError:
        order = np.random.default_rng(seed).permutation(record_count).tolist()
    n_test = max(5, int(0.1 * record_count))
    n_train = record_count - n_test
    return {
        index: ("train" if position < n_train else "test")
        for position, index in enumerate(order)
    }


def make_splits(data: FormulationData, config: dict, seed: int) -> SplitData:
    """Create a deterministic group-aware train/validation/test replacement.

    The exact MVRRAE random split is retained as an audit column. It is not the
    primary split because it separates records from shared sources and did not
    define a validation set.
    """
    metadata = data.metadata.copy()
    eligible = metadata.loc[
        metadata["component_count"].gt(0)
        & metadata["proliferation"].notna()
        & np.isfinite(metadata["proliferation"]),
        "sample_id",
    ].tolist()
    groups = scientific_groups(data, eligible)
    eligible_frame = metadata.set_index("sample_id").loc[eligible].copy()
    eligible_frame["group_id"] = groups.loc[eligible]

    first = GroupShuffleSplit(
        n_splits=1,
        test_size=float(config["split"]["test_fraction"]),
        random_state=seed,
    )
    development_index, test_index = next(
        first.split(eligible_frame, groups=eligible_frame["group_id"])
    )
    development = eligible_frame.iloc[development_index]
    test = eligible_frame.iloc[test_index]
    second = GroupShuffleSplit(
        n_splits=1,
        test_size=float(config["split"]["validation_fraction_of_remaining"]),
        random_state=seed + 1,
    )
    train_index, validation_index = next(
        second.split(development, groups=development["group_id"])
    )
    train = development.iloc[train_index]
    validation = development.iloc[validation_index]

    primary = {sid: "excluded" for sid in metadata["sample_id"]}
    primary.update({sid: "train" for sid in train.index})
    primary.update({sid: "validation" for sid in validation.index})
    primary.update({sid: "test" for sid in test.index})
    original = recover_mvrrae_original_split(len(data.records), 42)
    assignments = metadata[
        ["sample_id", "record_index", "dataset_source"]
    ].copy()
    assignments["split"] = assignments["sample_id"].map(primary)
    assignments["group_id"] = assignments["sample_id"].map(groups)
    assignments["random_seed"] = seed
    assignments["mvrrae_original_split"] = assignments["record_index"].map(original)
    assignments["split_strategy"] = (
        "group-aware replacement; MVRRAE original split retained for audit"
    )
    return SplitData(
        assignments=assignments,
        train_ids=list(train.index),
        validation_ids=list(validation.index),
        test_ids=list(test.index),
    )


def group_kfold(groups: pd.Series, requested_folds: int) -> GroupKFold:
    """Return a defensible GroupKFold count for the available groups."""
    unique = int(groups.nunique())
    folds = min(int(requested_folds), unique)
    if folds < 2:
        raise ValueError("At least two independent groups are required for cross-validation")
    return GroupKFold(n_splits=folds)


def assert_no_group_leakage(assignments: pd.DataFrame) -> None:
    """Raise if any scientific group appears in multiple primary partitions."""
    eligible = assignments.loc[assignments["split"].isin(["train", "validation", "test"])]
    counts = eligible.groupby("group_id")["split"].nunique()
    leaking = counts[counts > 1]
    if not leaking.empty:
        raise AssertionError(f"Group leakage detected for {len(leaking)} groups")
