"""I wrote the metrics once here in order to score every model in the same way."""
import numpy as np


def wape(y, yhat):
    """I used WAPE as my main metric because it is total error / total sales, so tiny items do not dominate it."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return np.abs(y - yhat).sum() / np.abs(y).sum()


def mape(y, yhat):
    """I calculated MAPE only on rows with y > 0 because I cannot divide by zero sales."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    m = y > 0
    return np.mean(np.abs(y[m] - yhat[m]) / y[m])


def mae(y, yhat):
    """I added MAE because it is the average error per day in sales units, so it is easy to understand."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return np.mean(np.abs(y - yhat))


def rmse(y, yhat):
    """I added RMSE because it punishes big mistakes more than MAE, so I can see if a model makes some very bad ones."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return np.sqrt(np.mean((y - yhat) ** 2))


def r2(y, yhat):
    """I added R2 in order to see how much of the ups and downs the model explains.

    1 = perfect, 0 = the same as always predicting the average of all the rows, below 0 = worse than that.
    Note: I calculated it on all items together, so a model also gets credit for knowing which items sell more.
    """
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def bias(y, yhat):
    """I added bias in order to see the direction: positive = forecast too high, negative = too low."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return (yhat.sum() - y.sum()) / y.sum()
