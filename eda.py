"""Exploratory Data Analysis -> saves plots to results/plots and a summary text."""
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sys.path.insert(0, os.path.dirname(__file__))
from data_prep import load_data, clean_data, add_time_features, TARGET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "plots")
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid")


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name), dpi=130)
    plt.close()


def main():
    raw = load_data(os.path.join(ROOT, "data", "energydata_complete.csv"))
    df = add_time_features(clean_data(raw))
    lines = [f"Rows x Cols: {raw.shape}",
             f"Period: {raw.date.min()} -> {raw.date.max()} (10-min intervals)",
             f"Missing values: {int(raw.isna().sum().sum())}",
             f"Duplicate rows: {int(raw.duplicated().sum())}",
             f"Target skewness: {df[TARGET].skew():.2f}  "
             f"(after log1p: {np.log1p(df[TARGET]).skew():.2f})",
             "", "Target describe:", df[TARGET].describe().round(2).to_string()]

    # 1. target distribution raw vs log
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(df[TARGET], bins=80, ax=ax[0], color="#4C72B0")
    ax[0].set_title("Appliances energy (Wh) - raw, right-skewed")
    sns.histplot(np.log1p(df[TARGET]), bins=80, ax=ax[1], color="#55A868")
    ax[1].set_title("log1p(Appliances) - near symmetric")
    save("01_target_distribution.png")

    # 2. correlation with target
    num = df.drop(columns=["date"])
    corr = num.corr()[TARGET].drop(TARGET).sort_values()
    plt.figure(figsize=(7, 8))
    corr.plot.barh(color=np.where(corr > 0, "#C44E52", "#4C72B0"))
    plt.title("Pearson correlation with Appliances")
    save("02_target_correlation.png")
    lines += ["", "Top correlations with target:",
              corr.reindex(corr.abs().sort_values(ascending=False).index)
              .head(8).round(3).to_string()]

    # 3. full heatmap
    plt.figure(figsize=(14, 11))
    sns.heatmap(num.drop(columns=["hour_sin", "hour_cos", "dow_sin", "dow_cos",
                                  "is_weekend"]).corr(),
                cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": .6})
    plt.title("Feature correlation matrix")
    save("03_correlation_heatmap.png")

    # 4. hourly profile
    plt.figure(figsize=(9, 4))
    df.groupby(df.date.dt.hour)[TARGET].mean().plot(marker="o")
    plt.xlabel("Hour of day"); plt.ylabel("Mean Wh")
    plt.title("Average appliance energy by hour - strong daily routine")
    save("04_hourly_profile.png")

    # 5. feature distributions
    feats = ["T1", "RH_1", "T_out", "RH_out", "Press_mm_hg", "Windspeed",
             "Visibility", "Tdewpoint", "lights"]
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    for a, f in zip(axes.ravel(), feats):
        sns.histplot(df[f], bins=50, ax=a, kde=True)
        a.set_title(f)
    save("05_feature_distributions.png")

    # 6. outliers
    plt.figure(figsize=(9, 3))
    sns.boxplot(x=df[TARGET], color="#DD8452")
    q1, q3 = df[TARGET].quantile([.25, .75])
    n_out = int((df[TARGET] > q3 + 1.5 * (q3 - q1)).sum())
    plt.title(f"Appliances boxplot - {n_out} IQR outliers ({100*n_out/len(df):.1f}%), kept as real peaks")
    save("06_target_boxplot.png")
    lines.append(f"\nIQR outliers in target: {n_out} ({100*n_out/len(df):.1f}%) - kept "
                 "(genuine usage peaks); handled via log1p transform.")

    # 7. time series sample
    plt.figure(figsize=(12, 3.5))
    s = df.set_index("date")[TARGET].iloc[: 6 * 24 * 7]
    s.plot(lw=.8)
    plt.title("One week of Appliances energy (10-min resolution)")
    save("07_week_timeseries.png")

    with open(os.path.join(ROOT, "results", "eda_summary.txt"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
