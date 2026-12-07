"""Step 7 - LaTeX tables for the paper, written straight from results/*.csv so
every number in the paper's tables is traceable to a results file.

Run:  python -m src.tables      (writes paper/tables/*.tex)
"""
import numpy as np
import pandas as pd

import config

R = config.RESULTS_DIR
OUT = config.ROOT / "paper" / "tables"
H = config.HORIZONS
ORDER = ["Random walk", "Seasonal benchmark", "AR (direct)", "Atkeson-Ohanian", "UCSV",
         "ARIMA", "SARIMA", "MoM-SARIMA", "SARIMAX", "VAR",
         "Ridge", "LASSO", "Random Forest", "XGBoost", "LSTM",
         "Hybrid (SARIMA+XGB)", "Combination (mean)", "Combination (median)",
         "Combination (trimmed mean)", "SARIMA + ML mean (50/50)"]
GROUP = {"Random walk": "Benchmarks", "ARIMA": "Statistical", "Ridge": "Machine learning",
         "Hybrid (SARIMA+XGB)": "Hybrid and combinations"}


def stars(p):
    if pd.isna(p):
        return ""
    return "^{***}" if p < 0.01 else "^{**}" if p < 0.05 else "^{*}" if p < 0.10 else ""


def cell(stat, p, dec=2):
    if pd.isna(stat):
        return "--"
    return f"${stat:.{dec}f}{stars(p)}$"


def esc(s):
    return s.replace("&", r"\&").replace("%", r"\%")


def write(name, body):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.tex").write_text(body)


def rows_with_groups(models, fmt, ncol):
    lines = []
    for m in models:
        if m in GROUP:
            lines.append(rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{{GROUP[m]}}}}} \\")
        lines.append(fmt(m))
    return "\n".join(lines)


def accuracy():
    ov = pd.read_csv(R / "metrics_overall.csv").set_index(["model", "horizon"])
    best = {h: ov.xs(h, level="horizon")["RMSE"].min() for h in H}

    def fmt(m):
        c = [esc(m)]
        for h in H:
            r = ov.loc[(m, h)]
            v = f"{r.RMSE:.3f}"
            c += [rf"\textbf{{{v}}}" if np.isclose(r.RMSE, best[h]) else v, f"{r.MAE:.3f}",
                  f"{r.rel_RMSE_seasonal:.2f}"]
        return " & ".join(c) + r" \\"
    body = (r"\begin{tabular}{l" + "rrr" * len(H) + "}\n\\toprule\n" +
            " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{$h={h}$}}" for h in H) + r" \\" + "\n" +
            "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(H))) + "\n" +
            "Model" + " & RMSE & MAE & Rel." * len(H) + r" \\" + "\n\\midrule\n" +
            rows_with_groups(ORDER, fmt, 1 + 3 * len(H)) + "\n\\bottomrule\n\\end{tabular}\n")
    write("accuracy", body)


def tests():
    t = pd.read_csv(R / "tests.csv").set_index(["model", "horizon"])
    models = [m for m in ORDER if m != "Random walk"]

    def fmt(m):
        c = [esc(m)]
        for col, p in [("CW_vs_RW", "p_CW_vs_RW"), ("DM_vs_SARIMA", "p_DM_vs_SARIMA"),
                       ("DM_vs_seasonal", "p_DM_vs_seasonal")]:
            for h in H:
                r = t.loc[(m, h)]
                c.append(cell(r[col], r[p]))
        return " & ".join(c) + r" \\"
    head = " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{x}}}" for x in
                              ["Clark--West vs random walk", "DM vs SARIMA", "DM vs seasonal benchmark"])
    body = (r"\begin{tabular}{l" + "rrr" * 3 + "}\n\\toprule\n" + head + r" \\" + "\n" +
            "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(3)) + "\n" +
            "Model" + "".join(f" & $h={h}$" for h in H) * 3 + r" \\" + "\n\\midrule\n" +
            rows_with_groups(models, fmt, 10) + "\n\\bottomrule\n\\end{tabular}\n")
    write("tests", body)


def mcs():
    m = pd.read_csv(R / "mcs.csv").set_index(["model", "horizon"])

    def fmt(x):
        c = [esc(x)]
        for h in H:
            r = m.loc[(x, h)]
            v = f"{r.mcs_pvalue:.2f}"
            c.append(rf"\textbf{{{v}}}" if r.in_MCS_90 else v)
        return " & ".join(c) + r" \\"
    body = (r"\begin{tabular}{lrrr}" + "\n\\toprule\nModel" + "".join(f" & $h={h}$" for h in H) +
            r" \\" + "\n\\midrule\n" + rows_with_groups(ORDER, fmt, 4) + "\n\\bottomrule\n\\end{tabular}\n")
    write("mcs", body)


def regimes():
    b = pd.read_csv(R / "metrics_by_regime.csv")
    b = b[b.scheme == "band"].set_index(["model", "regime", "horizon"])
    regs = ["Inside 2-6% band", "Outside band"]

    def fmt(m):
        c = [esc(m)]
        for g in regs:
            for h in H:
                c.append(f"{b.loc[(m, g, h)].RMSE:.2f}")
        return " & ".join(c) + r" \\"
    n = {g: int(b.xs(g, level="regime")["n"].iloc[0]) for g in regs}
    head = " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{esc(g)} ($n={n[g]}$)}}" for g in regs)
    body = (r"\begin{tabular}{lrrrrrr}" + "\n\\toprule\n" + head + r" \\" + "\n" +
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" + "\nModel" + "".join(f" & $h={h}$" for h in H) * 2 +
            r" \\" + "\n\\midrule\n" + rows_with_groups(ORDER, fmt, 7) + "\n\\bottomrule\n\\end{tabular}\n")
    write("regimes", body)


def intervals():
    iv = pd.read_csv(R / "interval_metrics.csv").set_index(["model", "horizon"])
    models = ["Random walk", "Seasonal benchmark", "ARIMA", "SARIMA", "MoM-SARIMA"]
    lines = []
    for m in models:
        c = [esc(m)]
        for h in H:
            r = iv.loc[(m, h)]
            c += [f"{r.coverage80:.2f}", f"{r.coverage95:.2f}", f"{r.score95:.2f}"]
        lines.append(" & ".join(c) + r" \\")
    body = (r"\begin{tabular}{l" + "rrr" * len(H) + "}\n\\toprule\n & " +
            " & ".join(rf"\multicolumn{{3}}{{c}}{{$h={h}$}}" for h in H) + r" \\" + "\n" +
            "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(H))) + "\nModel" +
            " & Cov.\\ 80 & Cov.\\ 95 & IS 95" * len(H) + r" \\" + "\n\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\n\\end{tabular}\n")
    write("intervals", body)


def ablation():
    f = R / "robustness_ablation.csv"
    if not f.exists():
        return
    a = pd.read_csv(f).set_index(["model_base", "variant", "horizon"])
    names = {"A": "A: lags, level (earlier design)", "D": "D: lags, change", "B": "B: + base effects, level",
             "C": "C: + base effects, change"}
    lines = []
    for m in ["Ridge", "LASSO", "Random Forest", "XGBoost"]:
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{m}}}}} \\")
        for v in ["A", "D", "B", "C"]:
            c = [names[v]]
            for h in H:
                r = a.loc[(m, v, h)]
                c += [f"{r.RMSE:.3f}", cell(r.DM_vs_seasonal, r.p_vs_seasonal)]
            lines.append(" & ".join(c) + r" \\")
    body = (r"\begin{tabular}{l" + "rr" * len(H) + "}\n\\toprule\n & " +
            " & ".join(rf"\multicolumn{{2}}{{c}}{{$h={h}$}}" for h in H) + r" \\" + "\n" +
            "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(H))) +
            "\nDesign" + " & RMSE & DM" * len(H) + r" \\" + "\n\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\n\\end{tabular}\n")
    write("ablation", body)


def robustness():
    f1, f2 = R / "robustness_checks.csv", R / "robustness_subsamples.csv"
    if not (f1.exists() and f2.exists()):
        return
    d = pd.concat([pd.read_csv(f2), pd.read_csv(f1)])
    keep = ["Seasonal benchmark", "SARIMA", "MoM-SARIMA", "LASSO", "XGBoost", "Hybrid (SARIMA+XGB)",
            "SARIMA + ML mean (50/50)", "Random Forest (reg.)", "XGBoost (reg.)", "SARIMAX",
            "SARIMA (0,1,1)(1,0,0)12 fixed"]
    d = d[d.model.isin(keep)]
    lines = []
    for chk, g in d.groupby("check", sort=False):
        lines.append(rf"\multicolumn{{4}}{{l}}{{\textit{{{esc(chk)}}}}} \\")
        g = g.set_index(["model", "horizon"])
        for m in [x for x in keep if x in g.index.get_level_values(0)]:
            c = [esc(m)]
            for h in H:
                r = g.loc[(m, h)]
                if m == "Seasonal benchmark":
                    c.append(f"{r.RMSE:.3f}")
                else:
                    c.append(rf"{r.rel_RMSE_seasonal:.2f}{'$' + stars(r.p_vs_seasonal) + '$' if stars(r.p_vs_seasonal) else ''}")
            lines.append(" & ".join(c) + r" \\")
    body = (r"\begin{tabular}{lrrr}" + "\n\\toprule\nModel" + "".join(f" & $h={h}$" for h in H) +
            r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("robustness", body)


def cw_nested():
    c = pd.read_csv(R / "cw_nested.csv")
    lines = []
    for (sm, lg), g in c.groupby(["small", "large"], sort=False):
        g = g.set_index("horizon")
        lines.append(f"{esc(sm)} & {esc(lg)} & " + " & ".join(cell(g.loc[h, 'CW'], g.loc[h, 'p_value']) for h in H) + r" \\")
    body = (r"\begin{tabular}{llrrr}" + "\n\\toprule\nSmall model & Large model" + "".join(f" & $h={h}$" for h in H) +
            r" \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("cw_nested", body)


def data_tables():
    df = pd.read_csv(config.PROCESSED_DIR / "dataset.csv", index_col=0, parse_dates=True)
    adf = pd.read_csv(R / "adf_tests.csv").set_index("variable")
    info = [("cpi_inflation", "CPI inflation, YoY", "Target; MoSPI"),
            ("cpi_mom", "CPI, month-on-month", r"$100\,\Delta\log$ CPI; MoSPI"),
            ("food_inflation", "Food inflation, YoY", "CFPI; MoSPI"),
            ("oil_yoy", "Brent crude, YoY", "Cost push; FRED (IMF)"),
            ("inr_usd_yoy", "INR per USD, YoY", "Imported inflation; FRED"),
            ("iip_growth", r"IIP growth, YoY ($t-1$)", "Activity; MoSPI"),
            ("repo_rate", "Repo rate", "Policy; RBI")]
    lines = []
    for col, lab, src in info:
        s = df[col]
        a = adf.loc[col]
        lines.append(f"{lab} & {src} & {s.mean():.2f} & {s.std():.2f} & {s.min():.2f} & {s.max():.2f} & "
                     f"{a.adf_stat:.2f} & {a.kpss_stat:.2f} \\\\")
    body = (r"\begin{tabular}{llrrrrrr}" + "\n\\toprule\nVariable (\\%) & Role; source & Mean & SD & Min & Max & "
            r"ADF & KPSS \\" + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    write("data", body)


def main():
    data_tables()
    accuracy()
    tests()
    mcs()
    cw_nested()
    regimes()
    intervals()
    ablation()
    robustness()
    print(f"Tables written to {OUT}")


if __name__ == "__main__":
    main()
