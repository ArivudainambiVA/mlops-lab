"""Server-side SVG line charts, so the UI needs no JavaScript."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape

from markupsafe import Markup

Series = tuple[str, Sequence[tuple[float, float]]]

_LEFT, _RIGHT, _TOP, _BOTTOM = 56, 12, 10, 26
_TICKS = 4


def line_chart(series: Sequence[Series], width: int = 560, height: int = 220) -> Markup:
    """Draw one polyline per ``(label, [(x, y), ...])`` series. Colours come from the CSS
    classes ``s0``, ``s1``... so the chart follows the page theme."""
    points = [p for _, pts in series for p in pts]
    if not points:
        return Markup('<p class="muted">No data.</p>')

    x_lo, x_hi = _span(min(x for x, _ in points), max(x for x, _ in points), 0.0)
    y_lo, y_hi = _span(min(y for _, y in points), max(y for _, y in points), 0.08)

    def sx(x: float) -> float:
        return _LEFT + (x - x_lo) / (x_hi - x_lo) * (width - _LEFT - _RIGHT)

    def sy(y: float) -> float:
        return height - _BOTTOM - (y - y_lo) / (y_hi - y_lo) * (height - _TOP - _BOTTOM)

    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        'preserveAspectRatio="xMidYMid meet">'
    ]
    for i in range(_TICKS + 1):
        y = y_lo + (y_hi - y_lo) * i / _TICKS
        parts.append(
            f'<line class="grid" x1="{_LEFT}" x2="{width - _RIGHT}" '
            f'y1="{sy(y):.1f}" y2="{sy(y):.1f}"/>'
            f'<text class="tick" x="{_LEFT - 6}" y="{sy(y) + 4:.1f}" '
            f'text-anchor="end">{_fmt(y)}</text>'
        )
        x = x_lo + (x_hi - x_lo) * i / _TICKS
        parts.append(
            f'<text class="tick" x="{sx(x):.1f}" y="{height - 8}" '
            f'text-anchor="middle">{x:.0f}</text>'
        )
    for index, (label, pts) in enumerate(series):
        css = f"s{index % 6}"
        coords = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        parts.append(
            f'<polyline class="line {css}" points="{coords}">'
            f"<title>{escape(label)}</title></polyline>"
        )
        if len(pts) == 1:  # a lone point would otherwise be invisible
            x, y = pts[0]
            parts.append(f'<circle class="dot {css}" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.5"/>')
    parts.append("</svg>")
    return Markup("".join(parts))


def _span(low: float, high: float, padding: float) -> tuple[float, float]:
    """Widen a range slightly, without crossing zero when the data does not. A flat range
    gets a visible height."""
    if low == high:
        pad = abs(low) * 0.1 or 1.0
        return low - pad, high + pad
    pad = (high - low) * padding
    new_low, new_high = low - pad, high + pad
    if low >= 0:
        new_low = max(new_low, 0.0)
    if high <= 0:
        new_high = min(new_high, 0.0)
    return new_low, new_high


def _fmt(value: float) -> str:
    return f"{value:.0f}" if abs(value - round(value)) < 1e-9 else f"{value:.3g}"
