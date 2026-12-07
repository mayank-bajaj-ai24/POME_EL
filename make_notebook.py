"""Builds POME_demo.ipynb (v3): a walkthrough of the study that reads the saved
results, so it runs in under a minute. Run:  python make_notebook.py
then execute it with:  jupyter nbconvert --to notebook --execute --inplace POME_demo.ipynb
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C, M = nbf.v4.new_code_cell, nbf.v4.new_markdown_cell
cells = [
    M("# POME v3: Do ML models forecast India's CPI inflation better than classical models?\n\n"
      "This notebook walks through the study using the saved results in `results/`. "
      "Re-running the full study (`python run_all.py --skip-download`) regenerates every file it reads.\n\n"
      "**Answer in one line:** no. Once the ML models get the same base-effect information, the best of them "
      "(LASSO, XGBoost) are statistically tied with SARIMA, none beats it, and a parameter-free seasonal "
      "benchmark is the most accurate method at every horizon."),
    C("import pandas as pd, numpy as np\nfrom IPython.display import Image, display\n"
      "import config\nfrom src.prepare import seasonal_benchmark\n"
      "pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)\n"
      "R = config.RESULTS_DIR\n"
      "df = pd.read_csv(config.PROCESSED_DIR / 'dataset.csv', index_col=0, parse_dates=True)\n"
      "print(f'{len(df)} months, {df.index[0]:%b %Y} to {df.index[-1]:%b %Y}')\ndf.tail()"),
    M("## 1. Data\nYoY CPI inflation is the target. `cpi_mom` is month-on-month inflation. "
      "IIP is shifted one month because it is published about six weeks after the month ends."),
    C("display(Image(filename=str(config.FIG_DIR / 'data_overview.png'), width=800))\n"
      "pd.read_csv(R / 'adf_tests.csv')"),
    M("## 2. The base-effect identity\nYoY inflation is the sum of the last 12 monthly rates. "
      "At origin *t*, 12-h of the 12 rates for month *t+h* are already known. The check below rebuilds YoY "
      "inflation from MoM rates (the error is zero up to rounding)."),
    C("rebuilt = 100 * (np.exp(df['cpi_mom'].rolling(12).sum() / 100) - 1)\n"
      "print('max |rebuilt - actual| =', float((rebuilt - df['cpi_inflation']).abs().max()))"),
    M("The **seasonal benchmark** keeps the known months and fills each future month with that calendar "
      "month's average MoM rate in past years. Nothing is estimated."),
    C("for h in config.HORIZONS:\n"
      "    f = seasonal_benchmark(df, h).shift(h)\n"
      "    e = (df['cpi_inflation'] - f).loc[config.TEST_START:]\n"
      "    print(f'h={h}: RMSE of seasonal benchmark = {np.sqrt((e**2).mean()):.3f}  (n={len(e)})')"),
    M("## 3. Accuracy of all models (84 target months, Jan 2019 - Dec 2025)"),
    C("ov = pd.read_csv(R / 'metrics_overall.csv')\n"
      "ov.pivot_table(index=['family','model'], columns='horizon', values='RMSE').round(3)"),
    C("display(Image(filename=str(config.FIG_DIR / 'relative_rmse.png'), width=900))"),
    M("## 4. The research question: ML vs SARIMA\nDiebold-Mariano test of each model against SARIMA. "
      "Negative = the model is more accurate than SARIMA. No ML model is significantly better."),
    C("t = pd.read_csv(R / 'tests.csv')\nml = ['Ridge','LASSO','Random Forest','XGBoost','LSTM']\n"
      "t[t.model.isin(ml)].pivot_table(index='model', columns='horizon', values=['DM_vs_SARIMA','p_DM_vs_SARIMA']).round(3)"),
    M("## 5. Model Confidence Set (90%)\nThe set of models that contains the best one with 90% confidence."),
    C("m = pd.read_csv(R / 'mcs.csv')\nm.pivot_table(index='model', columns='horizon', values='mcs_pvalue').round(3)"
      ".sort_values(1, ascending=False)"),
    M("## 6. Why ML looked bad before: the ablation\nA = v2 design (YoY lags, level target), "
      "D = change target only, B = base-effect features only, C = both (the v3 design)."),
    C("a = pd.read_csv(R / 'robustness_ablation.csv')\n"
      "a.pivot_table(index=['model_base','variant'], columns='horizon', values='RMSE').round(3)"),
    C("display(Image(filename=str(config.FIG_DIR / 'ablation.png'), width=900))"),
    M("## 7. Forecasts against actual inflation"),
    C("display(Image(filename=str(config.FIG_DIR / 'forecasts_vs_actual.png'), width=900))"),
    M("## 8. Regimes and intervals"),
    C("b = pd.read_csv(R / 'metrics_by_regime.csv')\n"
      "b[b.scheme=='band'].pivot_table(index='model', columns=['regime','horizon'], values='RMSE').round(2)"),
    C("pd.read_csv(R / 'interval_metrics.csv')"),
    M("## 9. What drives the ML forecasts (rolling SHAP)"),
    C("s = pd.read_csv(R / 'shap_importance_rolling.csv')\n"
      "s.pivot_table(index='label', columns=['model','horizon'], values='share_%').round(1)"),
    C("display(Image(filename=str(config.FIG_DIR / 'shap_rolling.png'), width=900))"),
    M("## 10. Robustness and diagnostics"),
    C("pd.concat([pd.read_csv(R / 'robustness_subsamples.csv'), pd.read_csv(R / 'robustness_checks.csv')])"
      ".pivot_table(index=['check','model'], columns='horizon', values='rel_RMSE_seasonal').round(2)"),
    C("pd.read_csv(R / 'diagnostics.csv').query('horizon == 1')"),
]
nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "POME_demo.ipynb")
print("POME_demo.ipynb written")
