"""Render the field figures directly from the committed, auditable estimates."""

from __future__ import annotations

import argparse
import csv
import json
import math
from html import escape
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree

STUDY = Path(__file__).resolve().parents[1] / "study"
BUDGETS = ("0.25", "1", "3", "9", "31")
INK, MID, GUIDE = "#12223d", "#495d7d", "#dce4f0"
BLUE, RUST = "#254ce5", "#b63b17"


def rows(name):
    with (STUDY / "estimates" / f"{name}.csv").open(encoding="utf-8") as file:
        yield from csv.DictReader(file)


def signed(x):
    return f"{x:+.2f}".replace("-", "−")


class Canvas:
    """Minimal SVG primitives, so evidence checks need no plotting package."""

    def __init__(self, title, desc, zh, height):
        lang = "zh-CN" if zh else "en"
        self.data = [
            f'<svg xmlns="http://www.w3.org/2000/svg" xml:lang="{lang}" role="img" '
            f'aria-labelledby="title desc" viewBox="0 0 1040 {height}" '
            f'width="1040" height="{height}">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(desc)}</desc>',
            '<style>text { font-family: Arial, "Microsoft YaHei", "Noto Sans CJK SC", '
            "sans-serif; font-variant-numeric: tabular-nums }</style>",
            f'<rect width="1040" height="{height}" fill="#fff" rx="12"/>',
        ]
        self.label(32, 46, title, INK, 26, bold=True)

    def label(self, x, y, value, color=MID, size=16, anchor="start", *, bold=False):
        self.data.append(
            f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="{size}" font-weight="{700 if bold else 400}">'
            f"{escape(str(value))}</text>"
        )

    def line(self, x, y, u, v, color=GUIDE, width=1):
        self.data.append(
            f'<path d="M{x:.2f} {y:.2f}L{u:.2f} {v:.2f}" stroke="{color}" '
            f'stroke-width="{width}" stroke-linecap="round"/>'
        )

    def point(self, x, y, color, *, diamond=False, r=7):
        if diamond:
            shape = f'path d="M{x:.2f} {y - r}l{r} {r} -{r} {r} -{r} -{r}z"'
        else:
            shape = f'circle cx="{x:.2f}" cy="{y}" r="{r}"'
        self.data.append(f'<{shape} fill="{color}" stroke="#fff" stroke-width="1.5"/>')

    def active(self, y):
        self.data.append(
            f'<rect x="18" y="{y - 23}" width="1004" height="46" fill="#edf2ff" rx="10"/>'
        )

    def render(self):
        value = "\n".join([*self.data, "</svg>", ""])
        ElementTree.fromstring(value)
        return value.encode()


def replay(zh):
    policies = {
        (r["arm"], r["campaign"]): float(r["dm"])
        for r in rows("policies")
        if r["population"] == "rows"
    }
    estimates = {
        r["contrast"]: r
        for r in rows("contrasts")
        if r["population"] == "rows" and r["minutes"] == "30"
    }
    title = "神经网络与汇总模型的点击差" if zh else "Neural scorer minus pooled model"
    desc = (
        "五档预算下，神经网络按自身预测得分较高。日志估计均略低于零，区间均跨过零。"
        if zh
        else "The neural forecast is positive at every budget. Each replay estimate is negative "
        "and its time-block interval contains zero."
    )
    c = Canvas(title, desc, zh, 466)
    c.label(32, 78, "每万次展示的点击数差值" if zh else "Clicks per 10,000 displays")
    c.line(340, 73, 380, 73, BLUE, 3)
    c.point(360, 73, BLUE)
    c.label(396, 78, "日志双重稳健估计与时间块区间" if zh else "Slot DR and 95% block interval")
    c.point(718, 73, RUST, diamond=True, r=9)
    c.label(737, 78, "神经模型直接预测" if zh else "Direct neural forecast")
    c.line(32, 99, 1008, 99)
    c.active(259)

    def pos(v):
        if not -5 <= v <= 9:
            raise ValueError("expand the click axis")
        return 137 + (v + 5) * 38

    for v in (-4, -2, 0, 2, 4, 6, 8):
        color = INK if v == 0 else GUIDE
        x = pos(v)
        c.line(x, 139, x, 382, color, 1.4 if not v else 1)
        c.label(x, 126, str(v).replace("-", "−"), MID, 15, "middle")
    c.label(32, 126, "预算" if zh else "Budget")
    c.label(808, 126, "日志估计与区间" if zh else "Replay and interval", MID, 15, "middle")
    c.label(1008, 126, "直接预测" if zh else "Forecast", MID, 15, "end")

    for j, budget in enumerate(BUDGETS):
        a, b = f"neural@{budget}", f"pooled@{budget}"
        row = estimates[a + "-" + b]
        forecast = mean(policies[a, k] - policies[b, k] for k in ("all", "men", "women"))
        mid, lo, hi = (float(row[k]) for k in ("estimate", "low", "high"))
        if not lo < mid < 0 < hi or not forecast > 0:
            raise ValueError("revise the description")
        y = 159 + j * 50
        c.label(32, y + 6, budget, INK, 18, bold=True)
        c.line(pos(lo), y, pos(hi), y, BLUE, 3)
        for edge in (lo, hi):
            c.line(pos(edge), y - 5, pos(edge), y + 5, BLUE, 2)
        c.point(pos(mid), y, BLUE)
        c.point(pos(forecast), y, RUST, diamond=True, r=9)
        c.label(754, y + 6, signed(mid), BLUE, 17, "end", bold=True)
        c.label(766, y + 6, f"[{signed(lo)}, {signed(hi)}]", INK, 16)
        c.label(1008, y + 6, signed(forecast), RUST, 17, "end", bold=True)
    c.line(32, 398, 1008, 398)
    c.label(
        32,
        425,
        "主比较固定在预算 3。三个活动等权，按 30 分钟时间块同步重采样 20,000 次。"
        if zh
        else "Primary budget 3  ·  Equal campaign weights  ·  20,000 paired draws of 30-minute blocks",
    )
    c.label(
        32,
        449,
        "数据来源  ZOZO, Inc.  ·  Open Bandit Dataset  ·  CC BY 4.0"
        if zh
        else "Open Bandit Dataset  ·  ZOZO, Inc.  ·  CC BY 4.0",
        MID,
        14,
    )
    return c.render()


def concentration(zh):
    details = [
        json.loads((STUDY / "results" / name / "diagnostics.json").read_bytes())["policies"]
        for name in ("all", "men", "women")
    ]
    title = (
        "二阶矩相同，峰值和单位置权重仍然不同"
        if zh
        else "Matched joint moment, different tails"
    )
    desc = (
        "同一组神经分数下，五档预算的 Gibbs 组合权重更极端，单位置的有效样本比例也更高。"
        if zh
        else "At all five budgets Gibbs has both a larger peak page ratio and "
        "a higher population effective sample fraction for individual slots."
    )
    c = Canvas(title, desc, zh, 488)
    c.label(
        32,
        78,
        "固定神经模型和 5% 均匀探索比例" if zh else "Same neural scores and 5% uniform floor",
    )
    for x, label, color in [
        (665, "二次约束策略" if zh else "Quadratic", BLUE),
        (862, "Gibbs", RUST),
    ]:
        c.point(x, 72, color, diamond=color == RUST, r=8)
        c.label(x + 17, 78, label, color, 17, bold=True)
    c.line(32, 99, 1008, 99)
    c.label(32, 132, "预算" if zh else "Budget", INK, 16, bold=True)
    c.label(
        332,
        132,
        "组合密度比峰值（对数轴）" if zh else "Maximum page ratio, log scale",
        INK,
        17,
        "middle",
        bold=True,
    )
    c.label(
        806,
        132,
        "单位置有效样本比例" if zh else "Population ESS fraction by slot",
        INK,
        17,
        "middle",
        bold=True,
    )

    def peak(v):
        return 132 + 114 * math.log10(v)

    def fraction(v):
        return 607 + 370 * v

    c.active(265)
    for axis, ticks in [(peak, [1, 10, 100, 1000]), (fraction, [0, 0.25, 0.5, 0.75, 1])]:
        for tick in ticks:
            x = axis(tick)
            c.line(x, 150, x, 384)
            text = tick if axis is peak else f"{tick:.0%}"
            c.label(x, 406, text, MID, 15, "middle")
    for j, budget in enumerate(BUDGETS):
        y = 165 + j * 50
        c.label(32, y + 6, budget, INK, 18, bold=True)
        for axis, field, reduce in (
            (peak, "max_joint_ratio", max),
            (fraction, "population_slot_ess", mean),
        ):
            a, b = [
                reduce(report[f"{law}@{budget}"][field] for report in details)
                for law in ("neural", "gibbs")
            ]
            if a >= b or a <= 0:
                raise ValueError("revise legend")
            x, z = axis(a), axis(b)
            offset = 9 if z - x < 20 else 0
            c.line(x, y - offset, z, y + offset, MID, 2)
            for pos, v, d, color in [(x, a, -1, BLUE), (z, b, 1, RUST)]:
                value = f"{v:.1f}" if axis is peak else f"{v:.1%}"
                c.point(pos, y + d * offset, color, diamond=d > 0, r=8)
                c.label(
                    pos + d * 15,
                    y + 5 + d * offset,
                    value,
                    color,
                    15,
                    "end" if d < 0 else "start",
                    bold=True,
                )
    c.line(32, 421, 1008, 421)
    c.label(
        32,
        448,
        "左图取全部测试上下文的最大值，右图为三个活动的等权均值。假设记录策略均匀且不放回。"
        if zh
        else "Maximum over test contexts at left, mean over campaigns at right. Assumes uniform distinct logging.",
        MID,
        15,
    )
    c.label(32, 471, "Open Bandit Dataset  ·  ZOZO, Inc.  ·  CC BY 4.0", MID, 14)
    return c.render()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    dest = STUDY / "figures"
    if not args.check:
        dest.mkdir(exist_ok=True)
    for chart in (replay, concentration):
        for language in ("en", "zh"):
            content = chart(language == "zh")
            path = dest / f"{chart.__name__}-{language}.svg"
            if args.check:
                if path.read_bytes() != content:
                    raise ValueError(f"stale {path.name}")
            else:
                path.write_bytes(content)
            print(path.name, len(content), "bytes")


if __name__ == "__main__":
    main()
