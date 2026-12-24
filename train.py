"""Train and compare several TensorFlow MLP configurations."""
import json
import os
import sys
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import LinearRegression

sys.path.insert(0, os.path.dirname(__file__))
from data_prep import prepare, inverse_target
from model import MLPRegressor, train
from metrics import regression_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
PLOTS = os.path.join(RES, "plots")
os.makedirs(PLOTS, exist_ok=True)

CONFIGS = [
    dict(name="C1_Baseline",      hidden=[64, 32],          activation="relu", lr=1e-3, batch_size=64),
    dict(name="C2_Deeper",        hidden=[128, 64, 32],     activation="relu", lr=1e-3, batch_size=64),
    dict(name="C3_DeepWide",      hidden=[256, 256, 128, 64], activation="relu", lr=1e-3, batch_size=64),
    dict(name="C4_Tanh",          hidden=[128, 64, 32],     activation="tanh", lr=1e-3, batch_size=64),
    dict(name="C5_HighLR",        hidden=[128, 64, 32],     activation="relu", lr=1e-2, batch_size=64),
    dict(name="C6_LargeBatch",    hidden=[128, 64, 32],     activation="relu", lr=1e-3, batch_size=512),
]
EPOCHS, PATIENCE, SEED = 300, 25, 42


def evaluate(pred_log, y_log):
    """Metrics on the original Wh scale (what the business cares about)."""
    return regression_metrics(inverse_target(y_log), inverse_target(pred_log))


def main():
    tf.random.set_seed(SEED); np.random.seed(SEED)
    d = prepare(os.path.join(ROOT, "data", "energydata_complete.csv"), seed=SEED)
    n_feat = d["X_train"].shape[1]
    print(f"Features ({n_feat}): {d['feature_names']}")
    print(f"Train {d['X_train'].shape}  Val {d['X_val'].shape}  Test {d['X_test'].shape}")

    rows, histories = [], {}

    # reference baselines
    mean_pred = np.full_like(d["y_test"], d["y_train"].mean())
    rows.append({"config": "Ref_MeanPredictor", **evaluate(mean_pred, d["y_test"])})
    lr = LinearRegression().fit(d["X_train"], d["y_train"])
    rows.append({"config": "Ref_LinearRegression", **evaluate(lr.predict(d["X_test"]), d["y_test"])})

    best_model, best_r2 = None, -np.inf
    for cfg in CONFIGS:
        t0 = time.time()
        m = MLPRegressor(n_feat, hidden=cfg["hidden"], activation=cfg["activation"], seed=SEED)
        h = train(m, d["X_train"], d["y_train"], d["X_val"], d["y_val"],
                  lr=cfg["lr"], batch_size=cfg["batch_size"], epochs=EPOCHS,
                  patience=PATIENCE, seed=SEED)
        histories[cfg["name"]] = h
        test_m = evaluate(m(d["X_test"]).numpy(), d["y_test"])
        val_m = evaluate(m(d["X_val"]).numpy(), d["y_val"])
        row = {"config": cfg["name"], "hidden": str(cfg["hidden"]),
               "activation": cfg["activation"], "lr": cfg["lr"],
               "batch_size": cfg["batch_size"], "params": m.n_params(),
               "epochs_run": len(h["train_loss"]), "best_epoch": h["best_epoch"],
               "train_loss_log": round(h["train_loss"][h["best_epoch"] - 1], 4),
               "val_loss_log": round(min(h["val_loss"]), 4),
               "val_R2": round(val_m["R2"], 4), **test_m,
               "time_s": round(time.time() - t0, 1)}
        rows.append(row)
        print(f"{cfg['name']:16s} R2={test_m['R2']:.3f} RMSE={test_m['RMSE']:.2f} "
              f"MAE={test_m['MAE']:.2f}  epochs={row['epochs_run']}  {row['time_s']}s")
        if val_m["R2"] > best_r2:                       # select by VALIDATION, not test
            best_r2, best_model, best_name = val_m["R2"], m, cfg["name"]

    res = pd.DataFrame(rows)
    for c in ["MAE", "MSE", "RMSE", "R2"]:
        res[c] = res[c].round(4)
    res.to_csv(os.path.join(RES, "model_comparison.csv"), index=False)
    with open(os.path.join(RES, "histories.json"), "w") as f:
        json.dump(histories, f)
    print("\n", res[["config", "MAE", "MSE", "RMSE", "R2"]].to_string(index=False))

    # ---- loss curves
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    for ax, (name, h) in zip(axes.ravel(), histories.items()):
        ax.plot(h["train_loss"], label="train")
        ax.plot(h["val_loss"], label="validation")
        ax.axvline(h["best_epoch"] - 1, ls="--", c="grey", lw=1, label="best epoch")
        ax.set_title(name); ax.set_xlabel("epoch"); ax.set_ylabel("MSE (log target)")
        ax.set_ylim(0, 0.6); ax.legend()
    plt.suptitle("Training vs validation loss"); plt.tight_layout()
    plt.savefig(os.path.join(PLOTS, "08_loss_curves.png"), dpi=130); plt.close()

    plt.figure(figsize=(9, 5))
    for name, h in histories.items():
        plt.plot(h["val_loss"], label=name)
    plt.ylim(0.1, 0.5); plt.xlabel("epoch"); plt.ylabel("validation MSE (log target)")
    plt.title("Validation loss - all configurations"); plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "09_val_loss_all.png"), dpi=130); plt.close()

    # ---- metric comparison bars
    nn = res[res.config.str.startswith("C")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, met in zip(axes, ["MAE", "RMSE", "R2"]):
        ax.bar(nn.config, nn[met], color="#4C72B0")
        ax.set_title(f"Test {met}"); ax.tick_params(axis="x", rotation=45)
        for i, v in enumerate(nn[met]):
            ax.text(i, v, f"{v:.2f}" if met != "R2" else f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "10_metric_comparison.png"), dpi=130); plt.close()

    # ---- best model: predicted vs actual
    y_true = inverse_target(d["y_test"]).ravel()
    y_pred = inverse_target(best_model(d["X_test"]).numpy()).ravel()
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].scatter(y_true, y_pred, s=4, alpha=.3)
    ax[0].plot([0, 1100], [0, 1100], "r--"); ax[0].set_xlabel("Actual Wh"); ax[0].set_ylabel("Predicted Wh")
    ax[0].set_title(f"{best_name}: predicted vs actual (test)")
    ax[1].hist(y_true - y_pred, bins=80, color="#55A868"); ax[1].set_title("Residuals (actual - predicted)")
    plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "11_best_pred_vs_actual.png"), dpi=130); plt.close()

    tf.saved_model.save(best_model, os.path.join(RES, "best_model"))
    with open(os.path.join(RES, "best_model.txt"), "w") as f:
        f.write(f"Best config (by validation R2): {best_name}\n")
    print("Best (by val R2):", best_name)


if __name__ == "__main__":
    main()
