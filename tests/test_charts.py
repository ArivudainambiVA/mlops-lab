from __future__ import annotations

from mlops_lab.server.charts import line_chart


def test_empty_series_renders_a_placeholder() -> None:
    assert "No data" in line_chart([])
    assert "No data" in line_chart([("loss", [])])


def test_each_series_gets_its_own_colour_class() -> None:
    svg = line_chart([("a", [(0, 1), (1, 2)]), ("b", [(0, 2), (1, 1)])])
    assert svg.count("<polyline") == 2
    assert "line s0" in svg
    assert "line s1" in svg


def test_single_point_is_drawn_as_a_dot() -> None:
    assert "<circle" in line_chart([("loss", [(0, 0.5)])])


def test_flat_series_does_not_divide_by_zero() -> None:
    assert "<polyline" in line_chart([("loss", [(0, 1.0), (1, 1.0), (2, 1.0)])])
    assert "<polyline" in line_chart([("loss", [(0, 0.0), (1, 0.0)])])


def test_labels_are_escaped() -> None:
    svg = line_chart([("<script>alert(1)</script>", [(0, 1), (1, 2)])])
    assert "<script>" not in svg
    assert "&lt;script&gt;" in svg
