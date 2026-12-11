"""Plot the named GPU operations using the total kernel time of each workload."""

import argparse
import csv
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    root = args.root
    role_rows = list(csv.DictReader((root / "hotspots/workloads.csv").open()))
    names = {
        "lm_head": "词表输出头", "gdn.qkvz": "GDN QKVZ 投影",
        "gdn.prefill_recurrence": "GDN 预填充递推", "hc.down_inject": "HC 下投影与注入",
        "hc.up": "HC 上投影", "gdn.out": "GDN 输出投影", "gdn.ba_marlin": "GDN 窄 BA 投影",
        "shared.gate_up": "共享专家 gate/up 投影", "qsa-core": "QSA NVFP4 注意力",
        "grouped": "CUTLASS 分组矩阵乘", "hc-norm": "HC 合并与归一化",
    }
    values = {(r["workload"], r["role"]): float(r["pct_all_kernel_us"]) for r in role_rows if r["phase"] == "all"}
    denominators = {r["workload"].upper(): float(r["us"]) for r in role_rows
                    if r["role"] == "all_kernels" and r["phase"] == "all"}
    with (root / "summary/all-operations.csv").open() as f:
        for r in csv.DictReader(f):
            if r["category"] != "kernel":
                continue
            n = r["operation"]
            key = {"_qsa_nvfp4_splitk_kernel": "qsa-core", "_hc_combine_norm_kernel": "hc-norm"}.get(n)
            if "GroupProblemShape" in n:
                key = "grouped"
            if key is not None:
                idx = (r["workload"].lower(), key)
                values[idx] = values.get(idx, 0) + float(r["sum_ms"]) * 1000 / denominators[r["workload"]] * 100
    font_path = subprocess.check_output(["fc-match", "-f", "%{file}", "PingFang SC"], text=True).strip()
    fp = FontProperties(fname=font_path)
    selected = sorted(names, key=lambda k: -values["c4", k])
    fig, ax = plt.subplots(figsize=(9.2, 5.9))
    for run, label, color, offset in (("c1", "单并发", "#204f78", -.17), ("c4", "四并发", "#b65929", .17)):
        ys = [j + offset for j in range(len(selected))]
        xs = [values[run, k] for k in selected]
        ax.barh(ys, xs, height=.30, label=label, color=color)
        for x, y in zip(xs, ys, strict=True):
            ax.text(x + .16, y, f"{x:.1f}%", va="center", fontsize=8.5)
    ax.set_yticks(list(range(len(selected))), [names[k] for k in selected], fontproperties=fp)
    ax.invert_yaxis()
    ax.set_xlabel("占该并发下全部 GPU 内核时长之和（%）", fontproperties=fp)
    ax.set_title("RTX 5090 上的主要 agent 推理热点", fontproperties=fp, fontsize=17, loc="left", pad=13)
    ax.legend(prop=fp, loc="lower right", frameon=False)
    ax.set_xlim(0, max(values[run, k] for run in ("c1", "c4") for k in selected) + 2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, alpha=.18)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(root / "热点分布.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
