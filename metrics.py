import numpy as np


def regression_metrics(y_true, y_pred):
    """MAE = mean|e|, MSE = mean e^2, RMSE = sqrt(MSE),
    R2 = 1 - SS_res/SS_tot = 1 - sum(e^2)/sum((y - y_bar)^2)."""
    y_true, y_pred = np.ravel(y_true), np.ravel(y_pred)
    e = y_true - y_pred
    mse = float(np.mean(e ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {"MAE": float(np.mean(np.abs(e))), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": 1 - float(np.sum(e ** 2)) / ss_tot}
