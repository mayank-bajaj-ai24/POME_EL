"""Step 5 - which information drives the ML forecasts? (SHAP)

Random Forest and XGBoost (v3 design: base-effect features, target = change
in inflation over h months) are explained with TreeExplainer. Lags of the
same variable are summed, and the three base-effect features are grouped, so
the result reads as "how much do base effects matter".

Two versions:
    rolling      re-fit at every 3rd forecast origin of the test period, with
                 data up to that origin and the hyper-parameters in force at
                 that date; shares averaged over the refits (out-of-sample use)
    full sample  one fit on all data (in-sample description)

Outputs: results/shap_importance_rolling.csv, results/shap_importance.csv,
         results/figures/shap_*.png
Run:  python -m src.explain
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

import config
from src.evaluate import tuning_points
from src.models import RandomForest, XGBoost

LABELS = {
    "cpi_inflation": "Past CPI inflation (YoY)",
    "cpi_mom": "Recent month-on-month inflation",
    "base_effects": "Base effects and seasonality",
    "food_inflation": "Food inflation",
    "oil_yoy": "Crude oil price",
    "inr_usd_yoy": "INR/USD exchange rate",
    "iip_growth": "Industrial production",
    "repo_rate": "Repo rate",
    "m3_growth": "Money supply M3",
}


def group_of(feature):
    if feature.startswith("base_"):
        return "base_effects"
    return feature.rsplit("_lag", 1)[0]


def shares(model, X):
    sv = np.abs(shap.TreeExplainer(model).shap_values(X))
    per = pd.DataFrame(sv, columns=X.columns).T.groupby(group_of).sum().T.mean()
    return 100 * per / per.sum(), sv


def rolling_importance(df, every=3):
    rows = []
    targets = df.loc[config.TEST_START:config.END].index
    for M in (XGBoost, RandomForest):
        for h in config.HORIZONS:
            model = M()
            origins = [T - pd.DateOffset(months=h) for T in targets]
            tune_at = tuning_points(origins)
            collected = []
            for i, origin in enumerate(origins):
                hist = df.loc[:origin]
                if origin in tune_at:
                    model.tune(hist, [h])
                if i % every:
                    continue
                fitted, X, _ = model.fit_full(hist, h)
                collected.append(shares(fitted, X)[0])
            mean_share = pd.concat(collected, axis=1).mean(axis=1)
            for var, val in mean_share.items():
                rows.append({"model": model.name, "horizon": h, "variable": var,
                             "label": LABELS.get(var, var), "share_%": val, "n_refits": len(collected)})
            print(f"  {model.name} h={h}: {len(collected)} refits", flush=True)
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(config.PROCESSED_DIR / "dataset.csv", index_col=0, parse_dates=True)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("Rolling SHAP ...")
    roll = rolling_importance(df)
    roll.round(4).to_csv(config.RESULTS_DIR / "shap_importance_rolling.csv", index=False)

    print("Full-sample SHAP ...")
    rows = []
    for M in (XGBoost, RandomForest):
        model = M()
        model.tune(df)
        for h in config.HORIZONS:
            fitted, X, _ = model.fit_full(df, h)
            sh, sv = shares(fitted, X)
            for var, val in sh.items():
                rows.append({"model": model.name, "horizon": h, "variable": var,
                             "label": LABELS.get(var, var), "share_%": val})
            if M is XGBoost and h == 1:
                plt.figure()
                shap.summary_plot(np.asarray(shap.TreeExplainer(fitted).shap_values(X)), X,
                                  max_display=15, show=False)
                plt.title("XGBoost, 1-month ahead (change in inflation): SHAP values")
                plt.tight_layout()
                plt.savefig(config.FIG_DIR / "shap_beeswarm_xgb_h1.png", dpi=200)
                plt.close()
    full = pd.DataFrame(rows)
    full.round(4).to_csv(config.RESULTS_DIR / "shap_importance.csv", index=False)

    fig, axes = plt.subplots(2, len(config.HORIZONS), figsize=(15, 7.5), sharex=True)
    for r, name in enumerate(["XGBoost", "Random Forest"]):
        for ax, h in zip(axes[r], config.HORIZONS):
            s = roll[(roll.model == name) & (roll.horizon == h)].sort_values("share_%")
            ax.barh(s["label"], s["share_%"], color="#1f4e79")
            ax.set_title(f"{name}, {h}-month ahead", fontsize=10)
            ax.grid(axis="x", lw=0.4, alpha=0.5)
            if r == 1:
                ax.set_xlabel("Share of mean |SHAP| (%), average over rolling refits")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "shap_rolling.png", dpi=200)
    plt.close(fig)

    print(roll.pivot_table(index="label", columns=["model", "horizon"], values="share_%").round(1).to_string())


if __name__ == "__main__":
    main()
