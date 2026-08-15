import numpy as np


class LossFunctions:

    @staticmethod
    def mse(y_true, y_pred):
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        return np.mean((y_true - y_pred) ** 2)

    @staticmethod
    def binary_cross_entropy(y_true, y_pred):

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        epsilon = 1e-15

        y_pred = np.clip(
            y_pred,
            epsilon,
            1 - epsilon
        )

        return -np.mean(
            y_true * np.log(y_pred)
            +
            (1 - y_true) * np.log(1 - y_pred)
        )

    @staticmethod
    def mae(y_true, y_pred):

        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        return np.mean(
            np.abs(y_true - y_pred)
        )