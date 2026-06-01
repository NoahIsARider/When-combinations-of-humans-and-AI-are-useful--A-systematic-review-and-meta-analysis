import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "Data_Extraction.csv"
FIG_DIR = BASE_DIR / "Figures"
OUT_DIR = BASE_DIR / "Data"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_array(*series):
    arrays = [np.asarray(s, dtype=float) for s in series]
    mask = np.ones_like(arrays[0], dtype=bool)
    for arr in arrays:
        mask &= np.isfinite(arr)
    return arrays, mask


def hedges_g(m1, m2, sd1, sd2, n1, n2):
    (m1, m2, sd1, sd2, n1, n2), mask = safe_array(m1, m2, sd1, sd2, n1, n2)
    g = np.full_like(m1, np.nan, dtype=float)
    vi = np.full_like(m1, np.nan, dtype=float)

    df = n1 + n2 - 2
    pooled = (((n1 - 1) * sd1 ** 2) + ((n2 - 1) * sd2 ** 2)) / df
    pooled = np.sqrt(pooled)
    d = (m1 - m2) / pooled
    j = 1 - (3 / (4 * df - 1))
    g_val = j * d

    vi_val = (n1 + n2) / (n1 * n2) + (g_val ** 2) / (2 * (n1 + n2))

    g[mask] = g_val[mask]
    vi[mask] = vi_val[mask]
    return g, vi


def combine_effects_reml(yi, vi):
    yi = np.asarray(yi, dtype=float)
    vi = np.asarray(vi, dtype=float)
    mask = np.isfinite(yi) & np.isfinite(vi)
    yi = yi[mask]
    vi = vi[mask]

    if yi.size == 0:
        return np.nan, np.nan, np.nan, np.nan

    try:
        from statsmodels.stats.meta_analysis import combine_effects

        res = combine_effects(yi, vi, method_re="iterated")
        est = res[0]
        se = res[1]
        tau2 = res[3]
    except Exception:
        w = 1 / vi
        ybar = np.sum(w * yi) / np.sum(w)
        q = np.sum(w * (yi - ybar) ** 2)
        c = np.sum(w) - (np.sum(w ** 2) / np.sum(w))
        tau2 = max(0.0, (q - (yi.size - 1)) / c)
        w_re = 1 / (vi + tau2)
        est = np.sum(w_re * yi) / np.sum(w_re)
        se = np.sqrt(1 / np.sum(w_re))

    z = stats.norm.ppf(0.975)
    ci_lb = est - z * se
    ci_ub = est + z * se
    return est, se, ci_lb, ci_ub, tau2


def meta_regression(yi, vi, x, cluster):
    yi = np.asarray(yi, dtype=float)
    vi = np.asarray(vi, dtype=float)
    x = np.asarray(x, dtype=float)
    cluster = np.asarray(cluster)

    mask = np.isfinite(yi) & np.isfinite(vi) & np.all(np.isfinite(x), axis=1)
    yi = yi[mask]
    vi = vi[mask]
    x = x[mask]
    cluster = cluster[mask]

    if yi.size == 0:
        return None

    est, se, _, _, tau2 = combine_effects_reml(yi, vi)
    weights = 1 / (vi + tau2)
    model = sm.WLS(yi, x, weights=weights)
    fit = model.fit(cov_type="cluster", cov_kwds={"groups": cluster})
    return fit, tau2


def descriptive_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "Baseline",
        "Comp_Type",
        "AI_Expl_Incl",
        "AI_Conf_Incl",
        "Task_Type",
        "Task_Data_Cleaned",
        "Task_Output_Cleaned",
        "AI_Type_Cleaned",
        "Participant_Expert",
        "Participant_Crowdworker",
        "Year",
        "Perf_Metric_Cleaned",
    ]

    rows = []
    for col in cols:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            rows.append({
                "variable": col,
                "stat": "mean",
                "value": series.mean(skipna=True),
            })
            rows.append({
                "variable": col,
                "stat": "sd",
                "value": series.std(skipna=True),
            })
        else:
            counts = series.value_counts(dropna=False)
            total = counts.sum()
            for level, count in counts.items():
                rows.append({
                    "variable": col,
                    "stat": str(level),
                    "value": count,
                    "percent": count / total * 100,
                })

    return pd.DataFrame(rows)


def barplots(df: pd.DataFrame) -> None:
    col_names = [
        "Baseline_Cleaned",
        "Task_Type",
        "Task_Output_Cleaned",
        "Division_Labor",
        "AI_Type_Cleaned",
        "AI_Expl_Incl",
        "AI_Conf_Incl",
        "Comp_Type_Cleaned",
        "Participant_Crowdworker",
        "Participant_Expert",
        "Perf_Metric_Cleaned",
    ]

    titles = [
        "Do Humans or AI\nPerform Better Alone?",
        "Type of Task",
        "Task Ouput",
        "Pre-Determined\nDivision of Labor",
        "Type of AI",
        "AI Explanation Included",
        "AI Confidence Included",
        "Experimental Design",
        "Crowdworker Participants",
        "Expert Participants",
        "Task Performance",
    ]

    for i, col_name in enumerate(col_names):
        title = titles[i]
        fig_name = FIG_DIR / f"barplot_{col_name}.png"

        counts = df[col_name].value_counts(dropna=False)
        labels = counts.index.astype(str)
        ymax = 425

        plt.figure(figsize=(3.5, 3.5), dpi=300)
        bars = plt.bar(labels, counts.values, color="#0072B2")
        plt.xticks(rotation=90)
        plt.title(title)
        plt.ylim(0, ymax)
        plt.ylabel("Number of Effect Sizes" if i % 3 == 0 else "")

        total = counts.sum()
        for bar, count in zip(bars, counts.values):
            perc = round(count / total * 100)
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                count + 1,
                f"{count} ({perc}%)",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        plt.tight_layout()
        plt.savefig(fig_name)
        plt.close()


def histogram_participants(df: pd.DataFrame) -> None:
    fig_name = FIG_DIR / "barplot_N_Exp.png"
    plt.figure(figsize=(3.5, 3.5), dpi=300)
    plt.hist(df["N_Exp"].dropna(), color="#0072B2", edgecolor="none")
    plt.xlabel("Number of Participants")
    plt.ylabel("Number of Effect Sizes")
    plt.title("Number of Participants")
    plt.tight_layout()
    plt.savefig(fig_name)
    plt.close()


def forest_plot(df: pd.DataFrame, title: str, subtitle: str, fig_name: Path) -> None:
    df = df.dropna(subset=["es", "variance"]).copy()
    df = df.sort_values("es")

    yi = df["es"].to_numpy()
    vi = df["variance"].to_numpy()
    se = np.sqrt(vi)
    ci_lb = yi - 1.96 * se
    ci_ub = yi + 1.96 * se

    est, _, model_lb, model_ub, _ = combine_effects_reml(yi, vi)

    n = len(df)
    y_pos = np.arange(n)
    colors = np.where(yi > 0, "darkgreen", "darkred")

    plt.figure(figsize=(5, 8), dpi=150)
    for i in range(n):
        plt.plot([ci_lb[i], ci_ub[i]], [y_pos[i], y_pos[i]], color=colors[i])
        plt.scatter(yi[i], y_pos[i], color=colors[i], s=12)

    plt.axvline(0, color="black", linewidth=1)
    plt.scatter(est, -2, color="black", s=20)
    plt.plot([model_lb, model_ub], [-2, -2], color="black", linewidth=2)

    plt.title(title)
    plt.xlabel("Effect Sizes (Hedges' g) with 95% Confidence Intervals")
    plt.yticks([])
    plt.text(0, n + 3, subtitle, ha="center")
    plt.tight_layout()
    plt.savefig(fig_name)
    plt.close()


def funnel_plot(df: pd.DataFrame, title: str, fig_name: Path) -> None:
    df = df.dropna(subset=["es", "variance"]).copy()
    yi = df["es"].to_numpy()
    se = np.sqrt(df["variance"].to_numpy())

    plt.figure(figsize=(4, 3), dpi=150)
    plt.scatter(yi, se, color="#0072B2", s=14)
    plt.gca().invert_yaxis()
    plt.xlabel(f"Effect Size (Hedges' g)\n{title}")
    plt.ylabel("Standard Error")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(fig_name)
    plt.close()


def eggers_test(df: pd.DataFrame, cluster_col: str) -> None:
    df = df.dropna(subset=["es", "variance"]).copy()
    yi = df["es"].to_numpy()
    vi = df["variance"].to_numpy()
    x = sm.add_constant(np.sqrt(vi))
    cluster = df[cluster_col].to_numpy()

    model = sm.WLS(yi, x, weights=1 / vi)
    fit = model.fit(cov_type="cluster", cov_kwds={"groups": cluster})
    print(fit.summary())


def rank_test(df: pd.DataFrame) -> None:
    df = df.dropna(subset=["es", "variance"]).copy()
    yi = df["es"].to_numpy()
    se = np.sqrt(df["variance"].to_numpy())

    tau, pval = stats.kendalltau(yi, se)
    print("Rank test (Kendall tau):", tau, "p=", pval)


def main() -> None:
    ensure_dir(FIG_DIR)
    ensure_dir(OUT_DIR)

    df = pd.read_csv(DATA_FILE, encoding="utf-8-sig", na_values=["NA"])

    n_pub = df["Paper_ID"].nunique()
    n_exp = df["Exp_ID_Cleaned"].nunique()
    n_es = df["ES_ID"].nunique()

    print("n_pub", n_pub)
    print("n_exp", n_exp)
    print("n_es", n_es)

    desc = descriptive_table(df)
    desc.to_csv(OUT_DIR / "Descriptive_Statistics_Table.csv", index=False)

    df["Baseline_Cleaned"] = np.where(df["Baseline"] == "Human", "Humans", "AI")
    df["Comp_Type_Cleaned"] = np.where(
        df["Comp_Type"] == "Independent Samples", "Within\nSubjects", "Between\nSubjects"
    )
    df["Task_Output_Cleaned"] = np.where(
        df["Task_Output_Cleaned"] == "Open Response", "Open", df["Task_Output_Cleaned"]
    )

    barplots(df)
    histogram_participants(df)

    df["es_s"], df["variance_s"] = hedges_g(
        df["Avg_Perf_HumanAI_Adj"],
        df["Avg_Perf_Baseline_Adj"],
        df["Sd_Perf_HumanAI"],
        df["Sd_Perf_Baseline"],
        df["N_HumanAI"],
        df["N_Human"],
    )
    df["es_h"], df["variance_h"] = hedges_g(
        df["Avg_Perf_HumanAI_Adj"],
        df["Avg_Perf_Human_Adj"],
        df["Sd_Perf_HumanAI"],
        df["Sd_Perf_Human"],
        df["N_HumanAI"],
        df["N_HumanAI"],
    )
    df["es_a"], df["variance_a"] = hedges_g(
        df["Avg_Perf_HumanAI_Adj"],
        df["Avg_Perf_AI_Adj"],
        df["Sd_Perf_HumanAI"],
        df["Sd_Perf_AI"],
        df["N_HumanAI"],
        df["N_Human"],
    )
    df["es_n"], df["variance_n"] = hedges_g(
        df["Avg_Perf_HumanAI_Adj"],
        df["Avg_Perf_Worse_Adj"],
        df["Sd_Perf_HumanAI"],
        df["Sd_Perf_Worse"],
        df["N_HumanAI"],
        df["N_Human"],
    )

    synergy_types = ["Strong", "Human", "AI", "Negative"]
    for synergy_type in synergy_types:
        if synergy_type == "Strong":
            df["es"] = df["es_s"]
            df["variance"] = df["variance_s"]
        if synergy_type == "Human":
            df["es"] = df["es_h"]
            df["variance"] = df["variance_h"]
        if synergy_type == "AI":
            df["es"] = df["es_a"]
            df["variance"] = df["variance_a"]
        if synergy_type == "Negative":
            df["es"] = df["es_n"]
            df["variance"] = df["variance_n"]

        est, se, ci_lb, ci_ub, tau2 = combine_effects_reml(df["es"], df["variance"])
        print(synergy_type, "estimate", est, "CI", ci_lb, ci_ub, "tau2", tau2)

    for synergy_type in synergy_types:
        if synergy_type == "Strong":
            df["es"] = df["es_s"]
            df["variance"] = df["variance_s"]
            fig_name = FIG_DIR / "ForestPlot_Synergy_S.png"
            title = "Strong Synergy"
            subtitle = "Human-AI System versus max(Human, AI)"
        if synergy_type == "Human":
            df["es"] = df["es_h"]
            df["variance"] = df["variance_h"]
            fig_name = FIG_DIR / "ForestPlot_Synergy_H.png"
            title = "Weak Synergy"
            subtitle = "Human-AI System versus Human Alone"
        if synergy_type == "AI":
            df["es"] = df["es_a"]
            df["variance"] = df["variance_a"]
            fig_name = FIG_DIR / "ForestPlot_Synergy_A.png"
            title = "Weak Synergy"
            subtitle = "Human-AI System versus AI Alone"
        if synergy_type == "Negative":
            df["es"] = df["es_n"]
            df["variance"] = df["variance_n"]
            fig_name = FIG_DIR / "ForestPlot_Synergy_N.png"
            title = "Negative Synergy"
            subtitle = "Human-AI System versus min(Human, AI)"

        forest_plot(df, title, subtitle, fig_name)

    for synergy_type in synergy_types:
        if synergy_type == "Strong":
            df["es"] = df["es_s"]
            df["variance"] = df["variance_s"]
        if synergy_type == "Human":
            df["es"] = df["es_h"]
            df["variance"] = df["variance_h"]
        if synergy_type == "AI":
            df["es"] = df["es_a"]
            df["variance"] = df["variance_a"]
        if synergy_type == "Negative":
            df["es"] = df["es_n"]
            df["variance"] = df["variance_n"]

        est, _, _, _, tau2 = combine_effects_reml(df["es"], df["variance"])
        w = 1 / df["variance"]
        ybar = np.sum(w * df["es"]) / np.sum(w)
        q = np.sum(w * (df["es"] - ybar) ** 2)
        i2 = max(0.0, (q - (len(df) - 1)) / q) * 100 if q > 0 else 0
        print(synergy_type, "tau2", tau2, "I2", i2)

    for synergy_type in synergy_types:
        if synergy_type == "Strong":
            df["es"] = df["es_s"]
            df["variance"] = df["variance_s"]
            file_name = OUT_DIR / "ModeratorAnalysis_Synergy_S.csv"
        if synergy_type == "Human":
            df["es"] = df["es_h"]
            df["variance"] = df["variance_h"]
            file_name = OUT_DIR / "ModeratorAnalysis_Synergy_H.csv"
        if synergy_type == "AI":
            df["es"] = df["es_a"]
            df["variance"] = df["variance_a"]
            file_name = OUT_DIR / "ModeratorAnalysis_Synergy_A.csv"
        if synergy_type == "Negative":
            df["es"] = df["es_n"]
            df["variance"] = df["variance_n"]
            file_name = OUT_DIR / "ModeratorAnalysis_Synergy_N.csv"

        mods = [
            "Baseline",
            "Task_Type",
            "Task_Output_Cleaned",
            "Task_Data_Cleaned",
            "Year",
            "AI_Type_Cleaned",
            "AI_Expl_Incl",
            "AI_Conf_Incl",
            "Participant_Expert",
            "Participant_Crowdworker",
            "Comp_Type",
            "Division_Labor",
        ]

        all_rows = []
        for mod in mods:
            vals = sorted(df[mod].dropna().unique())
            k_es = [int((df[mod] == v).sum()) for v in vals]

            if mod == "Year":
                x = pd.get_dummies(df[mod].astype("category"), drop_first=False)
            else:
                x = pd.get_dummies(df[mod], drop_first=False)
            x = x.to_numpy(dtype=float)

            fit, _ = meta_regression(
                df["es"],
                df["variance"],
                x,
                df["Exp_ID_Cleaned"].to_numpy(),
            )
            if fit is None:
                continue

            for val, k_val, coef, se in zip(vals, k_es, fit.params, fit.bse):
                z = stats.norm.ppf(0.975)
                all_rows.append({
                    "Moderator": mod,
                    "Value": val,
                    "k_es": k_val,
                    "estimate": coef,
                    "ci_lb": coef - z * se,
                    "ci_ub": coef + z * se,
                    "p_value": fit.pvalues[0],
                })

        pd.DataFrame(all_rows).to_csv(file_name, index=False)

    for synergy_type in ["Strong", "Human", "AI"]:
        if synergy_type == "Strong":
            df["es"] = df["es_s"]
            df["variance"] = df["variance_s"]
            file_name = OUT_DIR / "ModeratorAnalysis_Synergy_Intercept_S.csv"
        if synergy_type == "Human":
            df["es"] = df["es_h"]
            df["variance"] = df["variance_h"]
            file_name = OUT_DIR / "ModeratorAnalysis_Synergy_Intercept_H.csv"
        if synergy_type == "AI":
            df["es"] = df["es_a"]
            df["variance"] = df["variance_a"]
            file_name = OUT_DIR / "ModeratorAnalysis_Synergy_Intercept_A.csv"

        mods = [
            "Baseline",
            "Task_Type",
            "Task_Output_Cleaned",
            "Task_Data_Cleaned",
            "Year",
            "AI_Type_Cleaned",
            "AI_Expl_Incl",
            "AI_Conf_Incl",
            "Participant_Expert",
            "Participant_Crowdworker",
            "Comp_Type",
            "Division_Labor",
        ]

        all_rows = []
        for mod in mods:
            if mod == "Year":
                x = sm.add_constant(pd.get_dummies(df[mod].astype("category"), drop_first=False))
            else:
                x = sm.add_constant(pd.get_dummies(df[mod], drop_first=False))
            x = x.to_numpy(dtype=float)

            fit, _ = meta_regression(
                df["es"],
                df["variance"],
                x,
                df["Exp_ID_Cleaned"].to_numpy(),
            )
            if fit is None:
                continue

            for name, coef, se in zip(["Intercept"] + list(pd.get_dummies(df[mod], drop_first=False).columns), fit.params, fit.bse):
                z = stats.norm.ppf(0.975)
                all_rows.append({
                    "Moderator": mod,
                    "Value": name,
                    "estimate": coef,
                    "ci_lb": coef - z * se,
                    "ci_ub": coef + z * se,
                    "p_value": fit.pvalues[0],
                })

        pd.DataFrame(all_rows).to_csv(file_name, index=False)

    for synergy_type in synergy_types:
        if synergy_type == "Strong":
            df["es"] = df["es_s"]
            df["variance"] = df["variance_s"]
            title = "Strong Synergy: Human-AI System versus max(Human, AI)"
        if synergy_type == "Human":
            df["es"] = df["es_h"]
            df["variance"] = df["variance_h"]
            title = "Weak Synergy: Human-AI System versus Human Alone"
        if synergy_type == "AI":
            df["es"] = df["es_a"]
            df["variance"] = df["variance_a"]
            title = "Weak Synergy: Human-AI System versus AI Alone"
        if synergy_type == "Negative":
            df["es"] = df["es_n"]
            df["variance"] = df["variance_n"]
            title = "Negative Synergy: Human-AI System versus min(Human, AI)"

        fig_name = FIG_DIR / f"FunnelPlot_Synergy_{synergy_type}.png"
        funnel_plot(df, title, fig_name)

    for synergy_type in synergy_types:
        if synergy_type == "Strong":
            df["es"] = df["es_s"]
            df["variance"] = df["variance_s"]
        if synergy_type == "Human":
            df["es"] = df["es_h"]
            df["variance"] = df["variance_h"]
        if synergy_type == "AI":
            df["es"] = df["es_a"]
            df["variance"] = df["variance_a"]
        if synergy_type == "Negative":
            df["es"] = df["es_n"]
            df["variance"] = df["variance_n"]

        print("Egger test", synergy_type)
        eggers_test(df, "Exp_ID_Cleaned")
        print("Rank test", synergy_type)
        rank_test(df)

    for synergy_type in ["Human", "AI", "Strong", "Negative"]:
        if synergy_type == "Strong":
            df["es"] = df["es_s"]
            df["variance"] = df["variance_s"]
        if synergy_type == "Human":
            df["es"] = df["es_h"]
            df["variance"] = df["variance_h"]
        if synergy_type == "AI":
            df["es"] = df["es_a"]
            df["variance"] = df["variance_a"]
        if synergy_type == "Negative":
            df["es"] = df["es_n"]
            df["variance"] = df["variance_n"]

        fit, _ = meta_regression(
            df["es"],
            df["variance"],
            np.ones((len(df), 1)),
            df["Paper_ID"].to_numpy(),
        )
        if fit is not None:
            print(fit.summary())

    for synergy_type in ["Strong", "Human"]:
        if synergy_type == "Strong":
            df["es"] = df["es_s"]
            df["variance"] = df["variance_s"]
        if synergy_type == "Human":
            df["es"] = df["es_h"]
            df["variance"] = df["variance_h"]

        resid = df["es"] / np.sqrt(df["variance"])
        cooks = (resid ** 2) / len(df)
        threshold = 4 / len(df)
        df_sens = df.copy()
        df_sens["resid"] = resid
        df_sens["cooks"] = cooks

        df_outliers = df_sens[(df_sens["resid"].abs() > 3) | (df_sens["cooks"] > threshold)]
        df_outliers.to_csv(OUT_DIR / f"Outliers_{synergy_type}.csv", index=False)

    for synergy_type in ["Strong", "Human"]:
        if synergy_type == "Strong":
            df["es"] = df["es_s"]
            df["variance"] = df["variance_s"]
        if synergy_type == "Human":
            df["es"] = df["es_h"]
            df["variance"] = df["variance_h"]

        est_vals = []
        p_vals = []
        i2_vals = []
        for es_id in df["ES_ID"].unique():
            sub = df[df["ES_ID"] != es_id]
            est, _, _, _, tau2 = combine_effects_reml(sub["es"], sub["variance"])
            est_vals.append(est)
            p_vals.append(np.nan)
            i2_vals.append(tau2)
        print("Leave-one-out ES", synergy_type, min(est_vals), max(est_vals))

    for synergy_type in ["Human", "AI", "Strong"]:
        if synergy_type == "Strong":
            df["es"] = df["es_s"]
            df["variance"] = df["variance_s"]
        if synergy_type == "Human":
            df["es"] = df["es_h"]
            df["variance"] = df["variance_h"]
        if synergy_type == "AI":
            df["es"] = df["es_a"]
            df["variance"] = df["variance_a"]

        est_vals = []
        for exp_id in df["Exp_ID_Cleaned"].unique():
            sub = df[df["Exp_ID_Cleaned"] != exp_id]
            est, _, _, _, _ = combine_effects_reml(sub["es"], sub["variance"])
            est_vals.append(est)
        print("Leave-one-out Exp", synergy_type, min(est_vals), max(est_vals))

    for synergy_type in ["Human", "AI", "Strong"]:
        if synergy_type == "Strong":
            df["es"] = df["es_s"]
            fig_name = FIG_DIR / "Acc_Synergy_S.png"
            title = "Strong Synergy in Decision Tasks"
            subtitle = "Human-AI System versus max(Human, AI)"
        if synergy_type == "Human":
            df["es"] = df["es_h"]
            fig_name = FIG_DIR / "Acc_Synergy_H.png"
            title = "Weak Synergy in Decision Tasks"
            subtitle = "Human-AI System versus Human Alone"
        if synergy_type == "AI":
            df["es"] = df["es_a"]
            fig_name = FIG_DIR / "Acc_Synergy_A.png"
            title = "Weak Synergy in Decision Tasks"
            subtitle = "Human-AI System versus AI Alone"

        df_acc = df[df["Perf_Metric_Cleaned"] == "Accuracy"].copy()
        df_acc["Avg_Perf_Human_Adj_Cleaned"] = df_acc["Avg_Perf_Human_Adj"] * 100
        df_acc["Avg_Perf_AI_Adj_Cleaned"] = df_acc["Avg_Perf_AI_Adj"] * 100
        df_acc["Synergy"] = np.where(df_acc["es"] > 0, "Positive", "Negative")

        plt.figure(figsize=(6, 4), dpi=300)
        for label, color in [("Positive", "darkgreen"), ("Negative", "darkred")]:
            sub = df_acc[df_acc["Synergy"] == label]
            plt.scatter(
                sub["Avg_Perf_Human_Adj_Cleaned"],
                sub["Avg_Perf_AI_Adj_Cleaned"],
                color=color,
                s=18,
                label=label,
            )

        plt.plot([0, 100], [0, 100], linestyle="--", color="gray")
        plt.title(title)
        plt.suptitle(subtitle, y=0.92)
        plt.xlabel("Accuracy of Human Alone (%)")
        plt.ylabel("Accuracy of AI Alone (%)")
        plt.legend(title="Human-AI Synergy")
        plt.tight_layout()
        plt.savefig(fig_name)
        plt.close()

    mod_table = BASE_DIR / "Data" / "ModeratorAnalysis_Table_Raw_Cleaned_Final.csv"
    if mod_table.exists():
        df_mod = pd.read_csv(mod_table)
        fig_name = FIG_DIR / "ModeratorAnalysis_Synergy.png"

        plt.figure(figsize=(6, 8), dpi=300)
        y_pos = np.arange(len(df_mod))
        plt.errorbar(
            df_mod["est_strong"],
            y_pos,
            xerr=[
                df_mod["est_strong"] - df_mod["low_strong"],
                df_mod["high_strong"] - df_mod["est_strong"],
            ],
            fmt="o",
            color="#377eb8",
        )
        plt.axvline(0, color="black", linewidth=1)
        plt.yticks(y_pos, df_mod["Subgroup"].astype(str))
        plt.xlabel("Effect Size")
        plt.title("Moderator Analysis")
        plt.tight_layout()
        plt.savefig(fig_name)
        plt.close()


if __name__ == "__main__":
    main()
