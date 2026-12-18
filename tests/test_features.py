from __future__ import annotations

import pytest

from mlops_lab import features
from mlops_lab.errors import InvalidInputError
from mlops_lab.workspace import Workspace


def test_the_value_known_at_a_time_is_returned(workspace: Workspace) -> None:
    features.write_features(workspace, "customers", "c1", {"orders": 1}, "2024-01-01T00:00:00")
    features.write_features(workspace, "customers", "c1", {"orders": 5}, "2024-03-01T00:00:00")
    assert features.get_features(workspace, "customers", "c1", "2024-02-01T00:00:00") == {
        "orders": 1
    }
    assert features.get_features(workspace, "customers", "c1") == {"orders": 5}
    assert features.get_features(workspace, "customers", "c1", "2023-12-31T00:00:00") is None


def test_point_in_time_join_never_uses_the_future(workspace: Workspace) -> None:
    features.write_features(workspace, "customers", "c1", {"orders": 1}, "2024-01-01T00:00:00")
    features.write_features(workspace, "customers", "c1", {"orders": 5}, "2024-03-01T00:00:00")
    rows = features.point_in_time_join(
        workspace,
        "customers",
        [
            ("c1", "2024-02-01T00:00:00"),
            ("c1", "2024-04-01T00:00:00"),
            ("c2", "2024-02-01T00:00:00"),
        ],
    )
    assert rows == [{"orders": 1}, {"orders": 5}, None]


def test_naive_times_are_utc_and_bad_times_are_refused(workspace: Workspace) -> None:
    stamp = features.write_features(workspace, "g", "e", {"x": 1}, "2024-01-01T10:00:00")
    assert stamp.endswith("+00:00")
    with pytest.raises(InvalidInputError, match="ISO 8601"):
        features.write_features(workspace, "g", "e", {"x": 1}, "yesterday")


def test_feature_groups_are_listed(workspace: Workspace) -> None:
    features.write_features(workspace, "customers", "c1", {"orders": 1})
    features.write_features(workspace, "customers", "c2", {"orders": 2})
    groups = features.list_feature_groups(workspace)
    assert [(g["feature_group"], g["rows"], g["entities"]) for g in groups] == [("customers", 2, 2)]
