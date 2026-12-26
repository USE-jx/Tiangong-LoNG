"""Render a deterministic terrain atlas with checked paths. Does not launch RL."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .terrain import FAMILIES, make_tile, route_length

LABELS = (
    "金字塔上楼",
    "金字塔下楼",
    "直梯上楼",
    "直梯下楼",
    "开放踏板上楼",
    "开放踏板下楼",
    "独立楼梯",
    "随机方箱",
    "离散台阶",
    "细尺度起伏",
    "粗尺度起伏",
    "踏脚石",
    "同心沟槽",
    "平地障碍",
    "V 形挡墙",
    "U 形挡墙",
    "L 形挡墙",
    "交错挡墙",
    "迷宫",
)


def render(path, level=8, seed=27):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.font_manager import FontProperties, findSystemFonts

    cn = next((p for p in findSystemFonts() if p.endswith("NotoSansCJK-Regular.ttc")), None)
    font = FontProperties(fname=cn) if cn else FontProperties()
    ink, sub = "#122d44", "#476278"
    style = dict(fontproperties=font, color=ink)
    colors = LinearSegmentedColormap.from_list(
        "relief", ["#f2f4ef", "#c0dcd8", "#77b1b0", "#39858d", "#245d72"]
    )
    fig = plt.figure(figsize=(15.3, 13.6), facecolor="#f9faf7")
    fig.text(
        0.035,
        0.947,
        "LoNG   /   天工训练地形" if cn else "LoNG   /   Tiangong terrain",
        size=24,
        **style,
    )
    fig.text(
        0.965,
        0.955,
        f"19 FAMILIES    /    LEVEL {level}    /    8 × 8 m    /    SEED {seed} + INDEX",
        size=10,
        color=sub,
        ha="right",
    )
    grid = fig.add_gridspec(
        4, 5, left=0.035, right=0.965, bottom=0.052, top=0.904, hspace=0.205, wspace=0.115
    )
    line = "#ee7900"
    for k, family in enumerate(FAMILIES):
        tile = make_tile(family, level, seed + k)
        ax = fig.add_subplot(grid[k // 5, k % 5])
        h = tile.height
        scale = max(0.12, np.percentile(h[~tile.blocked], 98))
        rgba = colors(np.clip(h / scale, 0, 1))
        rgba[tile.blocked] = matplotlib.colors.to_rgba("#162e43")
        rgba[h < -0.2] = matplotlib.colors.to_rgba("#566481")
        ax.imshow(rgba, extent=(-4, 4, -4, 4), origin="lower", interpolation="nearest")
        r = tile.route
        ax.plot(
            *r.T,
            color=line,
            lw=1.8,
            solid_capstyle="round",
            path_effects=[pe.Stroke(linewidth=3.3, foreground="white"), pe.Normal()],
        )
        ax.scatter(*r[0], s=58, c=ink, edgecolors="white", linewidths=1.5, zorder=5)
        ax.scatter(*r[-1], s=75, marker="D", c=line, edgecolors="white", linewidths=1.3, zorder=5)
        ax.set(xlim=(-4, 4), ylim=(-4, 4), xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_color("#b7c8cc")
        ax.set_title(
            f"{k + 1:02d}  " + (LABELS[k] if cn else family), size=12, loc="left", pad=7, **style
        )
        ax.set_title(f"{route_length(r):.1f} m", size=10, color=sub, loc="right", pad=7)
    ax = fig.add_subplot(grid[3, 4])
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.text(0.02, 0.92, "读图" if cn else "Key", size=15, **style)
    labels = (
        ("起点", "目标点", "检查路径", "障碍物", "深坑与沟槽")
        if cn
        else ("Start", "Goal", "Checked path", "Obstacle", "Pit or gap")
    )
    for i, (label, symbol, color) in enumerate(
        zip(labels, ("o", "D", "-", "s", "s"), (ink, line, line, "#162e43", "#566481"))
    ):
        y = 0.78 - 0.131 * i
        if symbol == "-":
            ax.plot([0.02, 0.14], [y, y], color=color, lw=2)
        else:
            ax.scatter(0.08, y, s=80, marker=symbol, color=color)
        ax.text(0.21, y, label, va="center", size=11, **style)
    ax.imshow(np.linspace(0, 1, 256)[None], cmap=colors, extent=(0.02, 0.92, 0.08, 0.14), aspect="auto")
    ax.text(0.02, 0.01, "低" if cn else "Low", size=9, **style)
    ax.text(0.92, 0.01, "高" if cn else "High", size=9, ha="right", **style)
    fig.text(
        0.035,
        0.02,
        "各图独立缩放高度色阶。路径仅用于生成检查和计算预算，策略看不到路径。"
        if cn
        else "Height scaled per tile. Paths are withheld from the policy.",
        size=10,
        **style,
    )
    fig.savefig(path, dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("terrain_preview.png"))
    parser.add_argument("--level", type=int, default=8)
    parser.add_argument("--seed", type=int, default=27)
    args = parser.parse_args()
    render(args.out, args.level, args.seed)
    print(args.out)
