"""Step 6 - figures for the paper (results/figures/). Run after evaluate and robustness.

Run:  python -m src.figures
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#64748b", "axes.labelcolor": "#1e293b",
                     "xtick.color": "#334155", "ytick.color": "#334155"})
INK, GREY, ACCENT = "#0f172a", "#94a3b8", "#1d4ed8"
FAMILY_COLORS = {"Benchmark": "#64748b", "Statistical": "#1d4ed8", "ML": "#b45309",
                 "Hybrid": "#047857", "Combination": "#7c3aed"}
LINES = {"Random walk": ("#94a3b8", "--"), "Seasonal benchmark": ("#1d4ed8", "-"),
         "MoM-SARIMA": ("#0891b2", "-"), "SARIMA": ("#475569", "-"),
         "Hybrid (SARIMA+XGB)": ("#047857", "-")}


def shade_band(ax, s):
    lo, hi = config.TOLERANCE_BAND
    ax.axhspan(lo, hi, color="#e2e8f0", alpha=0.6, lw=0, label="RBI 2-6% band")


def data_overview(df):
    labels = {"cpi_inflation": "CPI inflation, YoY (%)", "cpi_mom": "CPI, month-on-month (%)",
              "food_inflation": "Food inflation (%)", "oil_yoy": "Brent crude, YoY (%)",
              "inr_usd_yoy": "INR/USD, YoY (%)", "iip_growth": "IIP growth, YoY (%), t-1",
              "repo_rate": "Repo rate (%)", "m3_growth": "M3 growth, YoY (%)"}
    cols = list(df.columns)
    fig, axes = plt.subplots(len(cols), 1, figsize=(9, 1.45 * len(cols)), sharex=True)
    for ax, c in zip(axes, cols):
        if c == config.TARGET:
            shade_band(ax, df[c])
        ax.plot(df.index, df[c], color=INK, lw=1.0)
        ax.set_ylabel(labels.get(c, c), fontsize=7.5)
        ax.axvline(pd.Timestamp(config.TEST_START), color=ACCENT, ls="--", lw=0.8)
        ax.grid(axis="y", lw=0.3, alpha=0.6)
    axes[0].legend(loc="upper right", fontsize=7, frameon=False)
    axes[0].set_title("India, May 2013 to December 2025 (dashed line: start of the evaluation period)",
                      fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "data_overview.png", dpi=220)
    plt.close(fig)


def forecasts_vs_actual(fc, overall):
    fig, axes = plt.subplots(len(config.HORIZONS), 1, figsize=(9, 2.6 * len(config.HORIZONS)), sharex=True)
    for ax, h in zip(axes, config.HORIZONS):
        sub = fc[fc["horizon"] == h]
        ov = overall[overall.horizon == h]
        best_ml = ov[ov.family == "ML"].sort_values("RMSE")["model"].iloc[0]
        act = sub.groupby("target_month")["actual"].first()
        shade_band(ax, act)
        ax.plot(act.index, act, color=INK, lw=1.8, label="Actual")
        for m in ["Random walk", "Seasonal benchmark", "MoM-SARIMA", best_ml]:
            s = sub[sub["model"] == m].set_index("target_month")["forecast"]
            col, ls = LINES.get(m, ("#b45309", "-"))
            ax.plot(s.index, s, color=col, ls=ls, lw=1.1, label=m if m in LINES else "Best ML model")
        ax.set_title(f"{h}-month-ahead forecasts (best ML model: {best_ml})", fontsize=9, loc="left")
        ax.set_ylabel("CPI inflation (%)")
        ax.grid(axis="y", lw=0.3, alpha=0.6)
        ax.set_ylim(-0.5, 9.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(config.FIG_DIR / "forecasts_vs_actual.png", dpi=220)
    plt.close(fig)


def relative_rmse(overall, mcs):
    fig, axes = plt.subplots(1, len(config.HORIZONS), figsize=(11, 5.8), sharey=True)
    order = (overall[overall.horizon == 1].sort_values("rel_RMSE_seasonal")["model"].tolist())
    for ax, h in zip(axes, config.HORIZONS):
        o = overall[overall.horizon == h].set_index("model").loc[order[::-1]]
        inset = mcs[(mcs.horizon == h)].set_index("model")["in_MCS_90"]
        vals = o["rel_RMSE_seasonal"].clip(upper=1.8)
        cols = [FAMILY_COLORS[f] for f in o["family"]]
        bars = ax.barh(o.index, vals, color=cols, height=0.7)
        for b, m in zip(bars, o.index):
            if inset.get(m, False):
                b.set_edgecolor(INK)
                b.set_linewidth(1.4)
        for y, (v, raw) in enumerate(zip(vals, o["rel_RMSE_seasonal"])):
            ax.text(min(v, 1.8) + 0.02, y, f"{raw:.2f}", va="center", fontsize=7)
        ax.axvline(1, color=INK, lw=0.8)
        ax.set_xlim(0, 2.0)
        ax.set_title(f"{h}-month ahead", fontsize=9, loc="left")
        ax.set_xlabel("RMSE relative to seasonal benchmark")
        ax.grid(axis="x", lw=0.3, alpha=0.6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLORS.values()]
    handles.append(plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, lw=1.4))
    fig.legend(handles, list(FAMILY_COLORS) + ["In 90% Model Confidence Set"], loc="lower center",
               ncol=6, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(config.FIG_DIR / "relative_rmse.png", dpi=220)
    plt.close(fig)


def ablation(abl):
    names = {"A": "A: earlier design\n(lags, level)", "D": "D: lags,\nchange target",
             "B": "B: + base effects,\nlevel target", "C": "C: + base effects,\nchange target"}
    variants = ["A", "D", "B", "C"]
    models = ["Ridge", "LASSO", "Random Forest", "XGBoost"]
    shades = ["#cbd5e1", "#94a3b8", "#60a5fa", "#1d4ed8"]
    fig, axes = plt.subplots(1, len(config.HORIZONS), figsize=(11, 3.4), sharey=False)
    w = 0.2
    for ax, h in zip(axes, config.HORIZONS):
        a = abl[abl.horizon == h]
        for j, v in enumerate(variants):
            vals = [a[(a.model_base == m) & (a.variant == v)]["rel_RMSE_seasonal"].mean() for m in models]
            ax.bar(np.arange(len(models)) + (j - 1.5) * w, vals, w, color=shades[j], label=names[v])
        ax.axhline(1, color=INK, lw=0.8)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, fontsize=7.5)
        ax.set_title(f"{h}-month ahead", fontsize=9, loc="left")
        ax.set_ylabel("RMSE / seasonal benchmark")
        ax.grid(axis="y", lw=0.3, alpha=0.6)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, [x.replace("\n", " ") for x in l_], loc="lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(config.FIG_DIR / "ablation.png", dpi=220)
    plt.close(fig)


def main():
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    R = config.RESULTS_DIR
    df = pd.read_csv(config.PROCESSED_DIR / "dataset.csv", index_col=0, parse_dates=True)
    fc = pd.read_csv(R / "forecasts.csv", parse_dates=["origin", "target_month"])
    overall = pd.read_csv(R / "metrics_overall.csv")
    mcs = pd.read_csv(R / "mcs.csv")
    data_overview(df)
    forecasts_vs_actual(fc, overall)
    relative_rmse(overall, mcs)
    if (R / "robustness_ablation.csv").exists():
        ablation(pd.read_csv(R / "robustness_ablation.csv"))
    print(f"Figures saved to {config.FIG_DIR}")


if __name__ == "__main__":
    main()
