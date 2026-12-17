# -*- coding: utf-8 -*-
import os
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 1. 中文字体设置
# =========================
plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "Arial Unicode MS",
    "Noto Sans CJK SC"
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 8


# =========================
# 2. 通用配置
# =========================
ORDER = ["low", "medium", "high"]

LABEL_MAP = {
    "low": "低密度",
    "medium": "中密度",
    "high": "高密度",
}


def plot_candidate_results_cn(summary_stats: pd.DataFrame, out_dir: str):
    """
    图1：候选目标数量与平均候选目标尺寸
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.45))

    metrics = [
        ("candidate_count_mean", "候选目标数量"),
        ("avg_candidate_size_mean", "平均候选目标尺寸"),
    ]

    for ax, (col, title) in zip(axes, metrics):
        for ov in ORDER:
            sub = summary_stats[summary_stats["overlap_level"] == ov].sort_values("N")
            ax.plot(
                sub["N"],
                sub[col],
                marker="o",
                linewidth=1.0,
                markersize=3,
                label=LABEL_MAP[ov],
            )

        ax.set_title(title, fontsize=8)
        ax.set_xlabel("目标数量", fontsize=8)
        ax.set_ylabel("平均值", fontsize=8)
        ax.grid(alpha=0.3, linewidth=0.5)
        ax.tick_params(labelsize=7)

    axes[-1].legend(frameon=False, fontsize=7, ncol=1, handlelength=1.4)
    plt.tight_layout(pad=0.5, w_pad=0.8)

    save_path = os.path.join(out_dir, "figure_2a_candidate_results_cn.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存：{save_path}")


def plot_snapshot_results_cn(summary_stats: pd.DataFrame, out_dir: str):
    """
    图2：选定快照数量与快照减少率
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.45))

    metrics = [
        ("selected_snapshot_count_mean", "选定快照数量"),
        ("snapshot_reduction_ratio_mean", "快照减少率"),
    ]

    for ax, (col, title) in zip(axes, metrics):
        for ov in ORDER:
            sub = summary_stats[summary_stats["overlap_level"] == ov].sort_values("N")
            ax.plot(
                sub["N"],
                sub[col],
                marker="o",
                linewidth=1.0,
                markersize=3,
                label=LABEL_MAP[ov],
            )

        ax.set_title(title, fontsize=8)
        ax.set_xlabel("目标数量", fontsize=8)
        ax.set_ylabel("平均值", fontsize=8)
        ax.grid(alpha=0.3, linewidth=0.5)
        ax.tick_params(labelsize=7)

    axes[-1].legend(frameon=False, fontsize=7, ncol=1, handlelength=1.4)
    plt.tight_layout(pad=0.5, w_pad=0.8)

    save_path = os.path.join(out_dir, "figure_2b_snapshot_results_cn.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存：{save_path}")


def plot_timing_results_cn(summary_stats: pd.DataFrame, out_dir: str):
    """
    图3：不同阶段耗时
    """
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.45))

    metrics = [
        ("single_target_modeling_ms_mean", "单目标建模时间/ms"),
        ("candidate_generation_ms_mean", "候选生成时间/ms"),
        ("organization_ms_mean", "捕获集合组织时间/ms"),
    ]

    for ax, (col, title) in zip(axes, metrics):
        for ov in ORDER:
            sub = summary_stats[summary_stats["overlap_level"] == ov].sort_values("N")
            ax.plot(
                sub["N"],
                sub[col],
                marker="o",
                linewidth=1.0,
                markersize=3,
                label=LABEL_MAP[ov],
            )

        ax.set_title(title, fontsize=8)
        ax.set_xlabel("目标数量", fontsize=8)
        ax.set_ylabel("平均时间/ms", fontsize=8)
        ax.grid(alpha=0.3, linewidth=0.5)
        ax.tick_params(labelsize=7)

    axes[-1].legend(frameon=False, fontsize=7, ncol=1, handlelength=1.4)
    plt.tight_layout(pad=0.5, w_pad=0.8)

    save_path = os.path.join(out_dir, "figure_3_timing_results_cn.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存：{save_path}")


def main():
    summary_csv = "summary.csv"
    out_dir = "cn_figures"

    os.makedirs(out_dir, exist_ok=True)

    summary_stats = pd.read_csv(summary_csv)

    plot_candidate_results_cn(summary_stats, out_dir)
    plot_snapshot_results_cn(summary_stats, out_dir)
    plot_timing_results_cn(summary_stats, out_dir)

    print("三张中文图已全部生成。")


if __name__ == "__main__":
    main()