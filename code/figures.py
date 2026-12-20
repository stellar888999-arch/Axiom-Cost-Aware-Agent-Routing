"""Generate the study diagrams and plots using already computed result tables."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "mathtext.fontset": "stix",
})


def build_fig1_svg(figs_dir: Path) -> Path:
    """Print-legible vector Figure 1 using only symbols defined on Pages 1–2 (Eq. 1)."""
    svg = r"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 270" width="960" height="270">
  <defs>
    <marker id="arr" markerWidth="8" markerHeight="8" refX="6.5" refY="4" orient="auto">
      <path d="M0,1 L7,4 L0,7 Z" fill="#1F2937"/>
    </marker>
    <marker id="arrBlue" markerWidth="8" markerHeight="8" refX="6.5" refY="4" orient="auto">
      <path d="M0,1 L7,4 L0,7 Z" fill="#1D4ED8"/>
    </marker>
    <marker id="arrOrg" markerWidth="8" markerHeight="8" refX="6.5" refY="4" orient="auto">
      <path d="M0,1 L7,4 L0,7 Z" fill="#C2410C"/>
    </marker>
  </defs>

  <!-- Stage 1: Offline Parameter Estimation -->
  <rect x="6" y="20" width="286" height="242" rx="7" fill="#F8FAFC" stroke="#64748B" stroke-width="1.6" stroke-dasharray="6,4"/>
  <rect x="48" y="6" width="202" height="28" rx="5" fill="#334155"/>
  <text x="149" y="25" text-anchor="middle" font-family="SimHei, Microsoft YaHei" font-size="15.5" font-weight="700" fill="#FFFFFF">一、离线参数估计</text>

  <rect x="20" y="48" width="258" height="48" rx="5" fill="#FFFFFF" stroke="#475569" stroke-width="1.4"/>
  <text x="149" y="69" text-anchor="middle" font-family="SimHei, Microsoft YaHei" font-size="14.2" font-weight="700" fill="#111827">历史配对记录（40/50 题 × 4 架构）</text>
  <text x="149" y="88" text-anchor="middle" font-family="SimSun, Microsoft YaHei" font-size="12.5" fill="#475569">任务计划、通过标记、实测费用</text>

  <path d="M90,96 L90,118" stroke="#1D4ED8" stroke-width="1.8" marker-end="url(#arrBlue)"/>
  <path d="M208,96 L208,118" stroke="#C2410C" stroke-width="1.8" marker-end="url(#arrOrg)"/>

  <rect x="20" y="122" width="122" height="58" rx="5" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.5"/>
  <text x="81" y="145" text-anchor="middle" font-family="SimHei, Microsoft YaHei" font-size="14" font-weight="700" fill="#1E40AF">质量先验</text>
  <text x="81" y="166" text-anchor="middle" font-family="SimSun, Microsoft YaHei" font-size="12.3" fill="#1E3A8A">按类统计通过率</text>

  <rect x="156" y="122" width="122" height="58" rx="5" fill="#FFF7ED" stroke="#EA580C" stroke-width="1.5"/>
  <text x="217" y="145" text-anchor="middle" font-family="SimHei, Microsoft YaHei" font-size="14" font-weight="700" fill="#9A3412">成本模型</text>
  <text x="217" y="166" text-anchor="middle" font-family="SimSun, Microsoft YaHei" font-size="12.3" fill="#9A3412">PCA + 共享斜率</text>

  <path d="M81,180 L81,203" stroke="#1D4ED8" stroke-width="1.6" marker-end="url(#arrBlue)"/>
  <path d="M217,180 L217,203" stroke="#C2410C" stroke-width="1.6" marker-end="url(#arrOrg)"/>

  <rect x="20" y="207" width="258" height="42" rx="5" fill="#FFFFFF" stroke="#64748B" stroke-width="1.3"/>
  <text x="149" y="233" text-anchor="middle" font-family="SimHei, Microsoft YaHei" font-size="13.5" font-weight="700" fill="#1F2937">按任务类型冻结离线估计参数</text>

  <!-- Connectors 1 -> 2 -->
  <path d="M292,150 L328,150" stroke="#1D4ED8" stroke-width="2.1" marker-end="url(#arrBlue)"/>
  <path d="M292,228 L328,228" stroke="#C2410C" stroke-width="2.1" marker-end="url(#arrOrg)"/>

  <!-- Stage 2: Online Quality & Cost Estimation -->
  <rect x="332" y="20" width="290" height="242" rx="7" fill="#FFFFFF" stroke="#1D4ED8" stroke-width="1.8"/>
  <rect x="372" y="6" width="210" height="28" rx="5" fill="#1D4ED8"/>
  <text x="477" y="25" text-anchor="middle" font-family="SimHei, Microsoft YaHei" font-size="15.5" font-weight="700" fill="#FFFFFF">二、在线质量与成本估计</text>

  <rect x="346" y="48" width="262" height="48" rx="5" fill="#F1F5F9" stroke="#334155" stroke-width="1.5"/>
  <text x="477" y="69" text-anchor="middle" font-family="SimHei, Microsoft YaHei" font-size="14.2" font-weight="700" fill="#0F172A">新任务前置规划（仅规划 1 次）</text>
  <text x="477" y="88" text-anchor="middle" font-family="SimSun, Microsoft YaHei" font-size="12.5" fill="#334155">输入类型 tᵢ、计划 Pᵢ 与规划费 pᵢ</text>

  <path d="M412,96 L412,118" stroke="#1D4ED8" stroke-width="1.8" marker-end="url(#arrBlue)"/>
  <path d="M542,96 L542,118" stroke="#C2410C" stroke-width="1.8" marker-end="url(#arrOrg)"/>

  <rect x="346" y="122" width="124" height="58" rx="5" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.5"/>
  <text x="408" y="145" text-anchor="middle" font-family="SimHei, Microsoft YaHei" font-size="14" font-weight="700" fill="#1E40AF">质量估计</text>
  <text x="408" y="166" text-anchor="middle" font-family="SimSun, Microsoft YaHei" font-size="12.3" fill="#1E3A8A">按任务类型查表</text>

  <rect x="484" y="122" width="124" height="58" rx="5" fill="#FFF7ED" stroke="#EA580C" stroke-width="1.5"/>
  <text x="546" y="145" text-anchor="middle" font-family="SimHei, Microsoft YaHei" font-size="14" font-weight="700" fill="#9A3412">成本估计</text>
  <text x="546" y="166" text-anchor="middle" font-family="SimSun, Microsoft YaHei" font-size="12.3" fill="#9A3412">计划复杂度回归</text>

  <path d="M408,180 L408,197" stroke="#1D4ED8" stroke-width="1.6" marker-end="url(#arrBlue)"/>
  <path d="M546,180 L546,197" stroke="#C2410C" stroke-width="1.6" marker-end="url(#arrOrg)"/>

  <rect x="346" y="201" width="124" height="48" rx="5" fill="#DBEAFE" stroke="#1D4ED8" stroke-width="1.4"/>
  <text x="408" y="221" text-anchor="middle" font-family="SimHei, Microsoft YaHei" font-size="13.5" font-weight="700" fill="#1E3A8A">预计成功率</text>
  <text x="408" y="241" text-anchor="middle" font-family="Times New Roman, serif" font-size="13.5" font-style="italic" fill="#1D4ED8">Q̂ᵢ₀ … Q̂ᵢ₃</text>

  <rect x="484" y="201" width="124" height="48" rx="5" fill="#FFEDD5" stroke="#C2410C" stroke-width="1.4"/>
  <text x="546" y="221" text-anchor="middle" font-family="SimHei, Microsoft YaHei" font-size="13.5" font-weight="700" fill="#9A3412">预计总费用</text>
  <text x="546" y="241" text-anchor="middle" font-family="Times New Roman, serif" font-size="13.5" font-style="italic" fill="#C2410C">Ĉᵢ₀ … Ĉᵢ₃</text>

  <!-- Connector 2 -> 3 -->
  <path d="M622,175 L658,175" stroke="#111827" stroke-width="2.2" marker-end="url(#arr)"/>

  <!-- Stage 3: Utility Maximization & Execution (strictly Eq. 1 symbols!) -->
  <rect x="662" y="20" width="292" height="242" rx="7" fill="#FFFFFF" stroke="#0F172A" stroke-width="1.8"/>
  <rect x="708" y="6" width="200" height="28" rx="5" fill="#0F172A"/>
  <text x="808" y="25" text-anchor="middle" font-family="SimHei, Microsoft YaHei" font-size="15.5" font-weight="700" fill="#FFFFFF">三、效用最大化与执行</text>

  <rect x="712" y="48" width="192" height="36" rx="18" fill="#FEF3C7" stroke="#D97706" stroke-width="1.5"/>
  <text x="808" y="71" text-anchor="middle" font-family="SimHei, Microsoft YaHei" font-size="14" font-weight="700" fill="#92400E">用户成本偏好 λ ≥ 0</text>

  <path d="M808,84 L808,108" stroke="#111827" stroke-width="1.8" marker-end="url(#arr)"/>

  <rect x="676" y="112" width="264" height="58" rx="6" fill="#0F172A"/>
  <text x="808" y="135" text-anchor="middle" font-family="SimHei, Microsoft YaHei" font-size="14.2" font-weight="700" fill="#FFFFFF">四选一离散效用最大化</text>
  <text x="808" y="157" text-anchor="middle" font-family="Times New Roman, serif" font-size="13.8" font-weight="700" fill="#93C5FD">ĵᵢ = argmax [ Q̂ᵢⱼ − λĈᵢⱼ / s₀ ]</text>

  <path d="M808,170 L808,191" stroke="#111827" stroke-width="1.8" marker-end="url(#arr)"/>

  <rect x="676" y="195" width="58" height="40" rx="4" fill="#F8FAFC" stroke="#64748B" stroke-width="1.3"/>
  <text x="705" y="213" text-anchor="middle" font-family="Times New Roman" font-size="13.5" font-weight="700" fill="#334155">C0</text>
  <text x="705" y="229" text-anchor="middle" font-family="SimSun" font-size="11.5" fill="#475569">仅执行</text>

  <rect x="744" y="195" width="58" height="40" rx="4" fill="#EFF6FF" stroke="#3B82F6" stroke-width="1.3"/>
  <text x="773" y="213" text-anchor="middle" font-family="Times New Roman" font-size="13.5" font-weight="700" fill="#1D4ED8">C1</text>
  <text x="773" y="229" text-anchor="middle" font-family="SimSun" font-size="11.5" fill="#1E40AF">含调研</text>

  <rect x="812" y="195" width="58" height="40" rx="4" fill="#DBEAFE" stroke="#1D4ED8" stroke-width="1.8"/>
  <text x="841" y="213" text-anchor="middle" font-family="Times New Roman" font-size="13.5" font-weight="700" fill="#1E3A8A">C2</text>
  <text x="841" y="229" text-anchor="middle" font-family="SimSun" font-size="11.5" fill="#1E3A8A">含复审</text>

  <rect x="880" y="195" width="58" height="40" rx="4" fill="#F8FAFC" stroke="#64748B" stroke-width="1.3"/>
  <text x="909" y="213" text-anchor="middle" font-family="Times New Roman" font-size="13.5" font-weight="700" fill="#334155">C3</text>
  <text x="909" y="229" text-anchor="middle" font-family="SimSun" font-size="11.5" fill="#475569">全协作</text>

  <text x="808" y="254" text-anchor="middle" font-family="SimHei, Microsoft YaHei" font-size="12.5" font-weight="700" fill="#0F172A">在线仅运行选中的单一架构</text>
</svg>"""
    p = figs_dir / "fig1_framework.svg"
    p.write_text(svg, encoding="utf-8")
    return p


def build_fig2_and_figB1(data_dir: Path, figs_dir: Path) -> tuple[Path, Path]:
    """Generate ENLARGED, high-legibility 300-DPI Figure 2 and 4-case Figure B1."""
    cv = pd.read_csv(data_dir / "cv50.csv")
    paired = pd.read_csv(data_dir / "paired.csv")
    ho = pd.read_csv(data_dir / "heldout-lambda1.csv")

    all50 = cv[cv["track"].isin(["all", "all50"])].copy()
    lams = [0.0, 0.1, 0.25, 0.5, 1.0, 1.4, 2.0]
    lams_lbl = ["0", "0.1", "0.25", "0.5", "1", "1.4", "2"]

    # Enlarged aspect ratio (7.2 x 3.05 in) for spacious, crystal-clear Page 4 readability!
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.05), dpi=300, gridspec_kw={"width_ratios": [1.10, 1.0]})

    # --- Panel (a): 50-task OOF Quality vs Total Cost ---
    fixed_styles = {
        "C0": ("#64748B", "s", (9, -3)),
        "C1": ("#D97706", "s", (9, -2)),
        "C2": ("#0284C7", "s", (-58, -16)),
        "C3": ("#0F766E", "s", (-60, 8)),
    }
    for cfg, (col, mk, off) in fixed_styles.items():
        row = all50[(all50["method"] == cfg) & (all50["lambda_value"] == 1.0)].iloc[0]
        ax1.scatter(row["mean_total_usd"], row["mean_pass_pct"], s=52, color=col, marker=mk, zorder=5, edgecolors="#FFFFFF", lw=0.8)
        txt = f"{cfg} ({row['mean_pass_pct']:.0f}%, ${row['mean_total_usd']:.2f})"
        ax1.annotate(txt, (row["mean_total_usd"], row["mean_pass_pct"]), xytext=off, textcoords="offset points",
                     fontsize=7.6, color=col, fontweight="bold")

    gr = all50[all50["method"] == "group-rule"].set_index("lambda_value").loc[lams]
    st = all50[all50["method"] == "struct-lognormal"].set_index("lambda_value").loc[lams]
    ax1.plot(gr["mean_total_usd"], gr["mean_pass_pct"], color="#6B7280", ls="--", lw=1.35, marker="^", ms=4.8,
             markerfacecolor="#FFFFFF", markeredgecolor="#4B5563", label="类别规则 (7 档 λ)", zorder=4)
    ax1.plot(st["mean_total_usd"], st["mean_pass_pct"], color="#1D4ED8", ls="-", lw=1.85, marker="o", ms=5.3,
             markerfacecolor="#1D4ED8", markeredgecolor="#FFFFFF", markeredgewidth=0.7, label="完整结构化路由 (7 档 λ)", zorder=6)

    p025 = st.loc[0.25]
    p100 = st.loc[1.0]
    ax1.scatter([p025["mean_total_usd"]], [p025["mean_pass_pct"]], s=105, facecolors="none", edgecolors="#1D4ED8", lw=1.5, zorder=7)
    ax1.scatter([p100["mean_total_usd"]], [p100["mean_pass_pct"]], s=105, facecolors="none", edgecolors="#DC2626", lw=1.5, zorder=7)

    ax1.annotate(f"λ = 0.25\n({p025['mean_pass_pct']:.1f}%, ${p025['mean_total_usd']:.2f})", (p025["mean_total_usd"], p025["mean_pass_pct"]),
                 xytext=(12, 16), textcoords="offset points", fontsize=7.5, fontweight="bold", color="#1D4ED8",
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.95, shrinkA=0, shrinkB=5))
    ax1.annotate(f"λ = 1.0\n({p100['mean_pass_pct']:.1f}%, ${p100['mean_total_usd']:.2f})", (p100["mean_total_usd"], p100["mean_pass_pct"]),
                 xytext=(38, -10), textcoords="offset points", fontsize=7.5, fontweight="bold", color="#DC2626",
                 arrowprops=dict(arrowstyle="->", color="#DC2626", lw=0.95, shrinkA=0, shrinkB=5))

    c2_row = all50[(all50["method"] == "C2") & (all50["lambda_value"] == 1.0)].iloc[0]
    ax1.annotate("", xy=(p025["mean_total_usd"] + 0.14, 40.15), xytext=(c2_row["mean_total_usd"] - 0.14, 40.15),
                 arrowprops=dict(arrowstyle="<->", color="#B91C1C", lw=1.15, ls=":"))
    ax1.text(0.5 * (p025["mean_total_usd"] + c2_row["mean_total_usd"]), 40.95, f"较 C2 省费 {1 - p025['mean_total_usd']/c2_row['mean_total_usd']:.1%}",
             ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#B91C1C")

    ax1.set_title("(a) 50 题折外实测质量与总费用（按 λ 顺序）", fontsize=9.0, fontweight="bold", pad=6)
    ax1.set_xlabel("50 题总调用费用（美元）", fontsize=8.4)
    ax1.set_ylabel("折外平均通过率（%）", fontsize=8.4)
    ax1.set_xlim(2.60, 7.50)
    ax1.set_ylim(25.8, 46.5)
    ax1.grid(True, ls=":", lw=0.65, color="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(labelsize=7.9)
    ax1.legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.96, edgecolor="#CBD5E1")

    # --- Panel (b): Dual-Series Paired Utility Gain ---
    sub_gr = paired[(paired["full_minus"] == "group-rule") & (paired["lambda_value"] != "mean7")].copy()
    sub_gr["lam"] = sub_gr["lambda_value"].astype(float)
    sub_gr = sub_gr.set_index("lam").loc[lams]

    sub_sh = paired[(paired["full_minus"] == "shuffled") & (paired["lambda_value"] != "mean7")].copy()
    sub_sh["lam"] = sub_sh["lambda_value"].astype(float)
    sub_sh = sub_sh.set_index("lam").loc[lams]

    xs = np.arange(len(lams))
    w = 0.36
    m_gr, sd_gr = sub_gr["mean_delta_u"].values, sub_gr["sd_delta_u"].values
    m_sh, sd_sh = sub_sh["mean_delta_u"].values, sub_sh["sd_delta_u"].values

    ax2.axhline(0.0, color="#111827", lw=0.9, zorder=2)
    ax2.bar(xs - w / 2, m_gr, width=w, color="#2563EB", alpha=0.88, edgecolor="#FFFFFF", lw=0.5,
            label="相对类别规则", zorder=3)
    ax2.errorbar(xs - w / 2, m_gr, yerr=sd_gr, fmt="none", ecolor="#1E3A8A", elinewidth=1.0, capsize=2.2, zorder=4)

    ax2.bar(xs + w / 2, m_sh, width=w, color="#EA580C", alpha=0.90, edgecolor="#FFFFFF", lw=0.5,
            label="相对同次数随机分配", zorder=3)
    ax2.errorbar(xs + w / 2, m_sh, yerr=sd_sh, fmt="none", ecolor="#9A3412", elinewidth=1.0, capsize=2.2, zorder=4)

    ax2.annotate(f"{m_gr[4]:+.3f}", (4 - w / 2 - 0.08, m_gr[4] + sd_gr[4] + 0.006), ha="center", va="bottom",
                 fontsize=7.0, fontweight="bold", color="#1D4ED8")
    ax2.annotate(f"{m_sh[4]:+.3f}\n({int(sub_sh.loc[1.0,'wins'])}/{int(sub_sh.loc[1.0,['wins','ties','losses']].sum())})", (4 + w / 2 + 0.04, m_sh[4] + sd_sh[4] + 0.006), ha="left", va="bottom",
                 fontsize=6.8, fontweight="bold", color="#C2410C")
    ax2.annotate(f"{m_gr[6]:+.3f}", (6 - w / 2, m_gr[6] + sd_gr[6] + 0.005), ha="center", va="bottom",
                 fontsize=7.0, fontweight="bold", color="#1D4ED8")
    ax2.annotate(f"{m_gr[1]:+.3f}".replace("-", "−"), (1 - w / 2, m_gr[1] - sd_gr[1] - 0.006), ha="center", va="top",
                 fontsize=6.9, fontweight="bold", color="#DC2626")

    ax2.set_title("(b) 完整模型配对效用增量（均值 ± 1 SD）", fontsize=9.0, fontweight="bold", pad=6)
    ax2.set_xlabel("成本偏好权重 $\\lambda$", fontsize=8.4)
    ax2.set_ylabel("折外配对效用差 $\\Delta U$", fontsize=8.4)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(lams_lbl, fontsize=8.0)
    ax2.set_ylim(-0.062, 0.192)
    ax2.grid(True, axis="y", ls=":", lw=0.65, color="#CBD5E1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(labelsize=7.9)
    ax2.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.96, edgecolor="#CBD5E1")

    fig.tight_layout(pad=0.6, w_pad=1.15)
    f2_path = figs_dir / "fig2_results.png"
    fig.savefig(f2_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Appendix Figure B1: 12 Held-out HLE Tasks Predicted Delta C vs 1.365c Threshold ---
    fig, ax = plt.subplots(figsize=(6.8, 2.05), dpi=300)
    ho_s = ho.sort_values("extra_pred_cent").reset_index(drop=True)
    x = np.arange(len(ho_s))
    cols = []
    for _, row in ho_s.iterrows():
        idx = int(row["index"])
        if idx == 9:
            cols.append("#1D4ED8")
        elif idx == 1:
            cols.append("#7C3AED")
        elif idx == 7:
            cols.append("#D97706")
        elif idx == 11:
            cols.append("#DC2626")
        elif row["full"] == "C2":
            cols.append("#60A5FA")
        else:
            cols.append("#94A3B8")
    ax.bar(x, ho_s["extra_pred_cent"], width=0.56, color=cols, edgecolor="#FFFFFF", lw=0.6, zorder=3)
    threshold = ho["threshold_cent"].iloc[0]
    costs = pd.read_csv(data_dir / "observed.csv")
    hle = costs[costs["track"] == "hle"].set_index("config")["mean_cost_cent"]
    delta = hle.loc["C2"] - hle.loc["C0"]
    ax.axhline(threshold, color="#C2410C", lw=1.4, ls="--", zorder=4, label=f"复审临界增费 $s_0\\Delta\\hat{{Q}}/\\lambda = {threshold:.3f}$ 美分")
    ax.axhline(delta, color="#64748B", lw=1.1, ls=":", zorder=4, label=f"类别平均复审增费 {delta:.3f} 美分（类别规则全选 C0）")
    txt_map = {9: "#1D4ED8", 1: "#6D28D9", 7: "#B45309", 11: "#DC2626"}
    for i, row in ho_s.iterrows():
        idx = int(row["index"])
        mark = "通" if int(row["passed_C2"]) == 1 else "未"
        ax.text(i, row["extra_pred_cent"] + 0.05, f"{row['extra_pred_cent']:.2f}\n(C2:{mark})",
                ha="center", va="bottom", fontsize=6.4,
                fontweight="bold" if idx in txt_map else "normal",
                color=txt_map.get(idx, "#334155"))
    ax.set_xticks(x)
    ax.set_xticklabels([f"#{int(idx)}" for idx in ho_s["index"]], fontsize=7.4)
    ax.set_xlabel("独立留出集 HLE-Diamond 题号（按预计复审增费升序）", fontsize=7.6)
    ax.set_ylabel("预计复审增费 $\\Delta\\hat{C}_i$（美分）", fontsize=7.6)
    ax.set_ylim(0, 2.75)
    ax.grid(True, axis="y", ls=":", lw=0.6, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.95, edgecolor="#CBD5E1")
    fig.tight_layout(pad=0.4)
    fb1_path = figs_dir / "figB1_heldout.png"
    fig.savefig(fb1_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return f2_path, fb1_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=root / "reproduced")
    parser.add_argument("--output", type=Path, default=root / "reproduced/figures")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    build_fig1_svg(args.output)
    build_fig2_and_figB1(args.results, args.output)
