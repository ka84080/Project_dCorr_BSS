import numpy as np
from scipy.optimize import minimize
import math
from sklearn.decomposition import FastICA
from robpy.covariance import FastMCD
import dcor
import matplotlib.pyplot as plt
from scipy.stats import t, expon
from statsmodels.tsa.arima_process import ArmaProcess
from statsmodels.graphics.tsaplots import plot_acf
from rpy2.robjects import r, numpy2ri
import pandas as pd

numpy2ri.activate()
from rpy2.robjects.packages import importr

# utils = importr("utils")  # every importr creates a stupid warning...
# base = importr("base")
# utils.install_packages("fGarch")
# utils.install_packages("JADE")
# fGarch = importr("fGarch")
# JADE = importr("JADE")
# sudo apt-get install -y libcurl4-openssl-dev
# utils.install_packages("curl")
# utils.install_packages("forecast")
# utils.install_packages("tsBSS")

from rpy2.rinterface_lib.sexp import NULLType

import warnings
from sklearn.exceptions import ConvergenceWarning


def my_whitener(X: np.ndarray, center: np.ndarray, scatter: np.ndarray):
    """
    Whitens the data given a center and a scatter estimator.

    Args:
        X (np.ndarray): the input data
        center (np.ndarray): the center estimate
        scatter (np.ndarray): the scatter estimate

    Returns:
        np.ndarray: the whitening matrix
        np.ndarray: the whitened data
    """

    eigvals, eigvecs = np.linalg.eigh(scatter)
    sorted_eig_idx = list(range(X.shape[1] - 1, -1, -1))
    eigvals = eigvals[sorted_eig_idx]
    eigvecs = eigvecs[:, sorted_eig_idx]

    whitening_matrix = eigvecs @ np.diag(1.0 / np.sqrt(eigvals))
    X_c = X - center
    Z = X_c @ whitening_matrix

    return np.transpose(whitening_matrix), Z


def theta_to_W(theta: np.array) -> np.ndarray:
    """
    Calculate the p x p orthogonal matrix W from p(p-1)/2 angles

    Args:
        theta (np.array): array of p(p-1)/2 angles

    Returns:
        np.ndarray: the corresponding orthogonal matrix W

    References:
        [theta2W in the R-package steadyICA]
        Matteson, D. S., & Tsay, R. S. (2017). Independent component analysis via distance
        covariance.
    """
    p = (1.0 + np.sqrt(1.0 + 8 * len(theta))) / 2.0
    if p - math.floor(p) != 0:
        raise ValueError(
            "theta must have length: p(p-1)/2 to turn it into an orthogonal matrix W"
        )
    p = math.floor(p)
    W = np.identity(p)
    index = 0
    for i in range(p - 1):
        for j in range(i + 1, p):
            Q = givens_rotation(theta[index], p, (j, i))
            W = np.dot(Q, W)
            index = index + 1

    return W


def W_to_theta(W: np.ndarray) -> np.array:
    """
    Given a p x p orthogonal matrix W, calculates the p(p-1)/2 angles parametrising it

    Args:
        W (np.ndarray): the orthogonal matrix W

    Returns:
        np.array: array of the p(p-1)/2 angles

    References:
        [W2theta in the R-package steadyICA]
        Matteson, D. S., & Tsay, R. S. (2017). Independent component analysis via distance
        covariance.
    """
    W = np.transpose(W)
    p = W.shape[1]
    thetas = np.zeros(p * (p - 1) // 2)
    index = 0
    for i in range(p - 1):
        for j in range(i + 1, p):
            angle = math.atan2(W[j, i], W[i, i])
            Q = givens_rotation(angle, p, [j, i])
            W = np.dot(Q, W)
            thetas[index] = angle
            index = index + 1

    return thetas


def givens_rotation(angle: float, p: int, index: tuple[int, int]) -> np.ndarray:
    """
    Given an angle, this function computes the corresponding Givens rotation matrix

    Args:
        angle (float): the angle
        p (integer): the dimension of the plane
        index (tuple[int, int]): indices of the axes for the rotation

    Returns:
        np.ndarray: the givens rotation matrix

    References:
        Matteson, D. S., & Tsay, R. S. (2017). Independent component analysis via distance
        covariance.
    """
    Q = np.identity(p)
    c = np.cos(angle)
    s = np.sin(angle)
    Q[index[0], index[0]] = c
    Q[index[1], index[1]] = c
    Q[index[0], index[1]] = -s
    Q[index[1], index[0]] = s
    return Q


def objective_joint_dCovICA(
    thetas: np.array, Z: np.ndarray, lags: np.array, transf: int
) -> float:
    """
    The objective function for the joint RICA/dCovICA minimization.

    Args:
        thetas (np.array): the angles theta
        Z (np.ndarray): the whitened input data

    Returns:
        float: the objective value

    References:
        Matteson & Tsay (2017) Independent Component Analysis via Distance Covariance
    """
    n, p = Z.shape
    W_matrix = theta_to_W(thetas)
    S = np.dot(Z, np.transpose(W_matrix))

    md = 0

    if transf != 0:
        for i in range(p):
            for j in range(p):
                if i != j:
                    md += sum(
                        dcor.distance_correlation(
                            np.sign(S[k:, i].reshape(-1, 1))
                            * np.abs(S[k:, i].reshape(-1, 1)) ** transf,
                            np.sign(S[: n - k, j].reshape(-1, 1))
                            * np.abs(S[: n - k, j].reshape(-1, 1)) ** transf,
                        )
                        for k in lags
                    )
    else:
        for i in range(p):
            for j in range(p):
                if i != j:
                    md += sum(
                        dcor.distance_covariance(
                            S[k:, i].reshape(-1, 1), S[: n - k, j].reshape(-1, 1)
                        )
                        for k in lags
                    )

    return md


def optimize_joint_dCovICA(Z: np.ndarray, lags: bool = np.array, transf: int = 0):
    """
    Calculates the joint RICA/dCovICA solution

    Args:
        Z (np.ndarray): whitened input data.
        robust (bool, optional): whether the robust version should be used. Defaults to False.
    Returns:
        np.ndarray: the retrieved separating matrix W
        np.ndarray: the retrieved independent components S

    References:
        Matteson & Tsay (2017) Independent Component Analysis via Distance Covariance
    """
    _, p = Z.shape

    theta0 = np.zeros(p * (p - 1) // 2)
    bounds = [(-np.pi, np.pi) for _ in range(p * (p - 1) // 2)]
    res = minimize(
        fun=objective_joint_dCovICA,
        x0=theta0,
        method="COBYQA",
        args=(
            Z,
            lags,
            transf,
        ),
        bounds=bounds,
        options={"f_target": 1e-6, "final_tr_radius": 0.002},
    )
    W = theta_to_W(res.x)

    return W, np.dot(Z, np.transpose(W))


def amari_error(W_hat: np.ndarray, M: np.ndarray, standardize: bool = False) -> float:
    """
    Calculates the Amari error for an ICA analysis.
    Is similar to the function amari.error in the R-package JADE.

    Args:
        W_hat (np.ndarray): the estimated demixing matrix W
        M (np.ndarray): the true mixing matrix M
        standardize (bool): whether M and W.hat need to be standardized. Defaults to False.

    Returns:
        float: the Amari error

    References:
        [amari.error in R-package JADE]
        Amari, Cichocki, & Yang (1996) A new learning algorithm for blind signal separation
        Nordhausen, Ollila & Oja (2011) On the Performance Indices of ICA and
            Blind Source Separation
    """

    def sign_max(x: np.array):
        if np.max(x) == np.max(np.abs(x)):
            return 1
        else:
            return -1

    def standard_B(B: np.ndarray) -> np.ndarray:
        """Based on .standard.B in the R-package JADE"""

        B_norm = np.sqrt(np.sum(B**2, axis=1))

        B_r = B / B_norm[:, np.newaxis]

        row_signs = np.apply_along_axis(sign_max, 1, B_r)

        B_sr = B_r * row_signs[:, np.newaxis]

        row_order = np.max(B_sr, axis=1)

        B_osr = B_sr[np.argsort(row_order)[::-1], :]

        return B_osr

    if standardize:
        W_hat = standard_B(W_hat)
        M = np.linalg.inv(standard_B(np.linalg.inv(M)))

    G_abs = np.abs(np.dot(W_hat, M))

    k = W_hat.shape[0]
    row_max = np.max(G_abs, axis=1)
    col_max = np.max(G_abs, axis=0)

    E_1 = G_abs / row_max[:, np.newaxis]
    E_2 = G_abs / col_max[np.newaxis, :]

    error = (
        1
        / (2 * k * (k - 1))
        * (np.sum(np.sum(E_1, axis=1) - 1) + np.sum(np.sum(E_2, axis=0) - 1))
    )

    return error


def rjordan(
    letter: str, n: int, rng: np.random.Generator = np.random.default_rng()
) -> np.ndarray:
    """
    Generates standardized samples from the 18 distributions in The Elements of Statistical Learning
        on p569

    Args:
        letter (str): letter from "a" to "r" specifying the distribution
        n (int): sample size
        rng (Generator, optional): random number generator

    Returns:
        np.ndarray: the sample

    References:
        Hastie, Tibshirani & Friedman (2009) The Elements of Statistical Learning (2nd edition)
    """

    def rmix_dexp(
        n: int, rng: np.random.Generator, means: np.ndarray = np.zeros(1)
    ) -> np.ndarray:
        x = np.log(rng.uniform(size=n))

        x = x * rng.choice([-1, 1], size=n, replace=True)

        if len(means) > 1:
            xmeans = rng.choice(means, size=n, replace=True)
        else:
            xmeans = means[0]

        return x + xmeans

    def r_gaussmix(
        n: int, rng: np.random.Generator, means: np.ndarray, prior: np.ndarray = None
    ):
        if prior is None:
            prior = np.ones(len(means)) / len(means)

        x_bar = np.sum(means * prior)
        x_var = 1 + np.sum(prior * ((means - x_bar) ** 2))
        x_sd = np.sqrt(x_var)

        n_j = rng.multinomial(n, prior, size=1)[0]

        x = np.concatenate(
            [rng.normal(mean, 1, size=n_j[i]) for i, mean in enumerate(means)]
        )

        return rng.choice(
            (x - x_bar) / x_sd, size=len((x - x_bar) / x_sd), replace=False
        )

    if letter == "a":
        return rng.standard_t(df=3, size=n) / np.sqrt(3)
    elif letter == "b":
        return rmix_dexp(n, rng) / np.sqrt(2)
    elif letter == "c":
        return (rng.uniform(size=n) - 0.5) * np.sqrt(12)
    elif letter == "d":
        return rng.standard_t(df=5, size=n) / np.sqrt(5 / 3)
    elif letter == "e":
        return -np.log(rng.uniform(size=n)) - 1
    elif letter == "f":
        return rmix_dexp(n, rng, np.array([-3, 3])) / np.sqrt(3**2 + 2)
    elif letter == "g":
        return r_gaussmix(n, rng, np.array([-2.5, 2.5]))
    elif letter == "h":
        return r_gaussmix(n, rng, np.array([-1.2, 1.2]))
    elif letter == "i":
        return r_gaussmix(n, rng, np.array([-1, 1]))
    elif letter == "j":
        return r_gaussmix(n, rng, np.array([-2.5, 2.5]), np.array([0.75, 0.25]))
    elif letter == "k":
        return r_gaussmix(n, rng, np.array([-1.7, 1.7]), np.array([0.75, 0.25]))
    elif letter == "l":
        return r_gaussmix(n, rng, np.array([-1.2, 1.2]), np.array([0.75, 0.25]))
    elif letter == "m":
        return r_gaussmix(
            n, rng, np.array([-6, -2, 2, 6]), np.array([0.15, 0.35, 0.35, 0.15])
        )
    elif letter == "n":
        return r_gaussmix(
            n, rng, np.array([-4, -1, 1, 4]), np.array([0.15, 0.35, 0.35, 0.15])
        )
    elif letter == "o":
        return r_gaussmix(
            n, rng, np.array([-3, -0.8, 0.8, 3]), np.array([0.2, 0.3, 0.3, 0.2])
        )
    elif letter == "p":
        return r_gaussmix(
            n, rng, np.array([-6, -2, 1, 5]), np.array([0.2, 0.2, 0.45, 0.15])
        )
    elif letter == "q":
        return r_gaussmix(
            n, rng, np.array([-4, -1, 1, 4]), np.array([0.1, 0.35, 0.4, 0.15])
        )
    elif letter == "r":
        return r_gaussmix(
            n, rng, np.array([-3, -1, 0.8, 3.5]), np.array([0.1, 0.35, 0.4, 0.15])
        )
    else:
        raise ValueError("letter must be one of the 18 letters a-r")


def mixmat(p: int, rng: np.random.Generator = np.random.default_rng()) -> np.ndarray:
    """Generates a p x p random matrix with singular values between 1 and 2
    Args:
        p (integer): dimension for the mixing matrix
        rng (Generator, optional): random number generator

    Returns:
        np.ndarray: the mixing matrix

    References:
        see mixmat in R-package ProDenICA
    """

    A = rng.standard_normal(size=(p, p))
    U, _, Vh = np.linalg.svd(A)
    D = rng.uniform(size=p) + 1
    M = np.dot(U, np.dot(np.diag(D), Vh))

    return M


if __name__ == "__main__":

    """
    A small simulation as in Matilainen et al (2015)
    """

    rng = np.random.default_rng(26051999)
    n_observations = 5000
    dimension = 2  # pairwise objective function zodat 3D feasible wordt, ok voor n=5000
    n_simulations = 500
    n_methods = 8
    r.assign("n", n_observations)
    r.assign("dimension", dimension)
    amari_errors_setting_1 = np.zeros([n_methods, n_simulations])
    amari_errors_setting_2 = np.zeros([n_methods, n_simulations])
    amari_errors_setting_3 = np.zeros([n_methods, n_simulations])
    amari_errors_setting_4 = np.zeros([n_methods, n_simulations])

    # Suppress FastICA's convergence warnings:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    for i in range(n_simulations):
        print(i)
        # print("---------- setting 1 ----------")

        s1 = r("stats::arima.sim(model = list(ar = c(0.7)),n = n, rand.gen = rnorm)")
        s2 = r(
            "stats::arima.sim(model = list(ma = c(0.5, -0.2)),n = n, rand.gen = rnorm)"
        )
        s3 = r(
            "stats::arima.sim(model = list(ar = c(0.4, 0.2,-0.1, 0.1,-0.1), ma = c(0.3, 0.5)), n = n, rand.gen = rnorm)"
        )
        s4 = r(
            "stats::arima.sim(model = list(ar = c(0.6, 0.1,-0.2), ma = c(0.3, 0.1,-0.1, 0.2, 0.1, 0.3,-0.2)), n = n, rand.gen = rnorm)"
        )
        s5 = r(
            "stats::arima.sim(model = list(ma = c(-0.41, 0.57, 0.57, 0.03,-0.39, 0.15,-0.02,-0.48, 0.61, 0.64)),n = n, rand.gen = rnorm)"
        )
        sim_S = np.column_stack([s1, s2, s3, s4, s5])
        chosen_cols = np.random.choice(5, size=dimension, replace=False)
        sim_S = sim_S[:, chosen_cols]
        sim_M = mixmat(dimension, rng)
        X_data = np.dot(sim_S, np.transpose(sim_M))
        whitener_classic, X_whitened_classic = my_whitener(
            X_data, np.mean(X_data, axis=0), np.cov(X_data, rowvar=False)
        )
        M_true_classic = np.dot(whitener_classic, sim_M)

        W_dCovICA, _ = optimize_joint_dCovICA(X_whitened_classic, lags=np.array([0]))
        amari_errors_setting_1[0, i] = amari_error(
            W_dCovICA, M_true_classic, standardize=True
        )
        W_dCovICA_lagged, _ = optimize_joint_dCovICA(
            X_whitened_classic,
            lags=np.array(
                [
                    0,
                    1,
                    2,
                    3,
                    4,
                ]
            ),
        )
        amari_errors_setting_1[1, i] = amari_error(
            W_dCovICA_lagged, M_true_classic, standardize=True
        )

        fastica = FastICA(fun="exp", random_state=2651999)
        fastica.fit(X_data)
        W_fastICA = fastica.components_
        amari_errors_setting_1[2, i] = amari_error(W_fastICA, sim_M, standardize=True)

        r.assign("X_data", X_data)
        W_SOBI = r("coef(JADE:::SOBI.default(X_data, k=1:12))")
        amari_errors_setting_1[3, i] = amari_error(W_SOBI, sim_M, standardize=True)

        W_gFOBI = r("coef(tsBSS:::gFOBI.default(X_data, k=0:12))")
        amari_errors_setting_1[4, i] = amari_error(W_gFOBI, sim_M, standardize=True)

        W_gJADE = r(
            """
            tryCatch(
                {
                coef(tsBSS:::gJADE.default(X_data, k = 0:12))
                },
                error = function(e) {
                warning('tsBSS:::gJADE.default threw an error in setting 1. Returning NULL.')
                return(NULL)
                }
            )
            """
        )

        if isinstance(W_gJADE, NULLType):
            amari_errors_setting_1[5, i] = np.nan
            print("nan in setting 1")
        else:
            amari_errors_setting_1[5, i] = amari_error(W_gJADE, sim_M, standardize=True)

        W_dCovICA_laggedtr2, _ = optimize_joint_dCovICA(
            X_whitened_classic,
            lags=np.array(
                [
                    0,
                    1,
                    2,
                    3,
                    4,
                ]
            ),
            transf=2,
        )
        amari_errors_setting_1[6, i] = amari_error(
            W_dCovICA_laggedtr2, M_true_classic, standardize=True
        )
        W_dCovICA_laggedtr4, _ = optimize_joint_dCovICA(
            X_whitened_classic,
            lags=np.array(
                [
                    0,
                    1,
                    2,
                    3,
                    4,
                ]
            ),
            transf=4,
        )
        amari_errors_setting_1[7, i] = amari_error(
            W_dCovICA_laggedtr4, M_true_classic, standardize=True
        )

        # print("---------- setting 2 ----------")

        s1 = r(
            "stats::arima.sim(model = list(ar = c(0.7)), n = n, rand.gen = function(size) rt(size, df = 9))"
        )
        s2 = r(
            "stats::arima.sim(model = list(ma = c(0.5, -0.2)),n = n, rand.gen = rnorm)"
        )
        s3 = r(
            "stats::arima.sim(model = list(ar = c(0.4, 0.2,-0.1, 0.1,-0.1), ma = c(0.3, 0.5)), n = n, rand.gen = function(size) rt(size, df = 10))"
        )
        s4 = r(
            "stats::arima.sim(model = list(ar = c(0.6, 0.1,-0.2), ma = c(0.3, 0.1,-0.1, 0.2, 0.1, 0.3,-0.2)), n = n, rand.gen = function(size) rt(size, df = 9))"
        )
        s5 = r(
            "stats::arima.sim(model = list(ma = c(-0.41, 0.57, 0.57, 0.03,-0.39, 0.15,-0.02,-0.48, 0.61, 0.64)),n = n, rand.gen = function(size) rt(size, df = 10))"
        )
        sim_S = np.column_stack([s1, s2, s3, s4, s5])
        chosen_cols = np.random.choice(5, size=dimension, replace=False)
        sim_S = sim_S[:, chosen_cols]
        sim_M = mixmat(dimension, rng)
        X_data = np.dot(sim_S, np.transpose(sim_M))
        whitener_classic, X_whitened_classic = my_whitener(
            X_data, np.mean(X_data, axis=0), np.cov(X_data, rowvar=False)
        )
        M_true_classic = np.dot(whitener_classic, sim_M)

        W_dCovICA, _ = optimize_joint_dCovICA(X_whitened_classic, lags=np.array([0]))
        amari_errors_setting_2[0, i] = amari_error(
            W_dCovICA, M_true_classic, standardize=True
        )
        W_dCovICA_lagged, _ = optimize_joint_dCovICA(
            X_whitened_classic,
            lags=np.array(
                [
                    0,
                    1,
                    2,
                    3,
                    4,
                ]
            ),
        )
        amari_errors_setting_2[1, i] = amari_error(
            W_dCovICA_lagged, M_true_classic, standardize=True
        )

        fastica = FastICA(fun="exp", random_state=2651999)
        fastica.fit(X_data)
        W_fastICA = fastica.components_
        amari_errors_setting_2[2, i] = amari_error(W_fastICA, sim_M, standardize=True)

        r.assign("X_data", X_data)
        W_SOBI = r("coef(JADE:::SOBI.default(X_data, k=1:12))")
        amari_errors_setting_2[3, i] = amari_error(W_SOBI, sim_M, standardize=True)

        W_gFOBI = r("coef(tsBSS:::gFOBI.default(X_data, k=0:12))")
        amari_errors_setting_2[4, i] = amari_error(W_gFOBI, sim_M, standardize=True)

        W_gJADE = r(
            """
            tryCatch(
                {
                coef(tsBSS:::gJADE.default(X_data, k = 0:12))
                },
                error = function(e) {
                warning('tsBSS:::gJADE.default threw an error in setting 2. Returning NULL.')
                return(NULL)
                }
            )
            """
        )

        if isinstance(W_gJADE, NULLType):
            amari_errors_setting_2[5, i] = np.nan
            print("nan in setting 2")
        else:
            amari_errors_setting_2[5, i] = amari_error(W_gJADE, sim_M, standardize=True)

        W_dCovICA_laggedtr2, _ = optimize_joint_dCovICA(
            X_whitened_classic,
            lags=np.array(
                [
                    0,
                    1,
                    2,
                    3,
                    4,
                ]
            ),
            transf=2,
        )
        amari_errors_setting_2[6, i] = amari_error(
            W_dCovICA_laggedtr2, M_true_classic, standardize=True
        )
        W_dCovICA_laggedtr4, _ = optimize_joint_dCovICA(
            X_whitened_classic,
            lags=np.array(
                [
                    0,
                    1,
                    2,
                    3,
                    4,
                ]
            ),
            transf=4,
        )
        amari_errors_setting_2[7, i] = amari_error(
            W_dCovICA_laggedtr4, M_true_classic, standardize=True
        )

        # print("---------- setting 3 ----------")

        s1 = r(
            "fGarch::garchSim(fGarch::garchSpec(model = list(alpha = 0.1, beta = 0.7)), n = n)"
        )
        s2 = r(
            "fGarch::garchSim(fGarch::garchSpec(model = list(alpha = c(0.13, 0.05, 0.04, 0, 0.04, 0.03, 0, 0.03, 0.02, 0.02), beta = 0)), n = n)"
        )
        s3 = r(
            "fGarch::garchSim(fGarch::garchSpec(model = list(alpha = c(0.20, 0.07, 0.05, 0.04), beta = 0)), n = n)"
        )
        s4 = r(
            "fGarch::garchSim(fGarch::garchSpec(model = list(alpha = 0.1, beta = 0.8)), n = n)"
        )
        s5 = r(
            "fGarch::garchSim(fGarch::garchSpec(model = list(alpha = c(0.1, 0.05, 0.03), beta = 0.5)), n = n)"
        )
        sim_S = np.column_stack([s1, s2, s3, s4, s5])
        chosen_cols = np.random.choice(5, size=dimension, replace=False)
        sim_S = sim_S[:, chosen_cols]
        sim_M = mixmat(dimension, rng)
        X_data = np.dot(sim_S, np.transpose(sim_M))
        whitener_classic, X_whitened_classic = my_whitener(
            X_data, np.mean(X_data, axis=0), np.cov(X_data, rowvar=False)
        )
        M_true_classic = np.dot(whitener_classic, sim_M)

        W_dCovICA, _ = optimize_joint_dCovICA(X_whitened_classic, lags=np.array([0]))
        amari_errors_setting_3[0, i] = amari_error(
            W_dCovICA, M_true_classic, standardize=True
        )
        W_dCovICA_lagged, _ = optimize_joint_dCovICA(
            X_whitened_classic,
            lags=np.array(
                [
                    0,
                    1,
                    2,
                    3,
                    4,
                ]
            ),
        )
        amari_errors_setting_3[1, i] = amari_error(
            W_dCovICA_lagged, M_true_classic, standardize=True
        )

        fastica = FastICA(fun="exp", random_state=2651999)
        fastica.fit(X_data)
        W_fastICA = fastica.components_
        amari_errors_setting_3[2, i] = amari_error(W_fastICA, sim_M, standardize=True)

        r.assign("X_data", X_data)
        W_SOBI = r("coef(JADE:::SOBI.default(X_data, k=1:12))")
        amari_errors_setting_3[3, i] = amari_error(W_SOBI, sim_M, standardize=True)

        W_gFOBI = r("coef(tsBSS:::gFOBI.default(X_data, k=0:12))")
        amari_errors_setting_3[4, i] = amari_error(W_gFOBI, sim_M, standardize=True)

        W_gJADE = r(
            """
            tryCatch(
                {
                coef(tsBSS:::gJADE.default(X_data, k = 0:12))
                },
                error = function(e) {
                warning('tsBSS:::gJADE.default threw an error in setting 3. Returning NULL.')
                return(NULL)
                }
            )
            """
        )

        if isinstance(W_gJADE, NULLType):
            amari_errors_setting_3[5, i] = np.nan
            print("nan in setting 3")
        else:
            amari_errors_setting_3[5, i] = amari_error(W_gJADE, sim_M, standardize=True)

        W_dCovICA_laggedtr2, _ = optimize_joint_dCovICA(
            X_whitened_classic,
            lags=np.array(
                [
                    0,
                    1,
                    2,
                    3,
                    4,
                ]
            ),
            transf=2,
        )
        amari_errors_setting_3[6, i] = amari_error(
            W_dCovICA_laggedtr2, M_true_classic, standardize=True
        )
        W_dCovICA_laggedtr4, _ = optimize_joint_dCovICA(
            X_whitened_classic,
            lags=np.array(
                [
                    0,
                    1,
                    2,
                    3,
                    4,
                ]
            ),
            transf=4,
        )
        amari_errors_setting_3[7, i] = amari_error(
            W_dCovICA_laggedtr4, M_true_classic, standardize=True
        )

        # print("---------- setting 4 ----------")

        s1 = r(
            "fGarch::garchSim(fGarch::garchSpec(model = list(alpha = 0.1, beta = 0.7, shape = 9), cond.dist = 'std'), n = n)"
        )
        s2 = r(
            "fGarch::garchSim(fGarch::garchSpec(model = list(alpha = c(0.13, 0.05, 0.04, 0, 0.04, 0.03, 0, 0.03, 0.02, 0.02), beta = 0)), n = n)"
        )
        s3 = r(
            "fGarch::garchSim(fGarch::garchSpec(model = list(alpha = c(0.20, 0.07, 0.05, 0.04), beta = 0, shape = 10), cond.dist = 'std'), n = n)"
        )
        s4 = r(
            "fGarch::garchSim(fGarch::garchSpec(model = list(alpha = 0.1, beta = 0.8, shape = 9), cond.dist = 'std'), n = n)"
        )
        s5 = r(
            "fGarch::garchSim(fGarch::garchSpec(model = list(alpha = c(0.1, 0.05, 0.03), beta = 0.5, shape = 10), cond.dist = 'std'), n = n)"
        )
        sim_S = np.column_stack([s1, s2, s3, s4, s5])
        chosen_cols = np.random.choice(5, size=dimension, replace=False)
        sim_S = sim_S[:, chosen_cols]
        sim_M = mixmat(dimension, rng)
        X_data = np.dot(sim_S, np.transpose(sim_M))
        whitener_classic, X_whitened_classic = my_whitener(
            X_data, np.mean(X_data, axis=0), np.cov(X_data, rowvar=False)
        )
        M_true_classic = np.dot(whitener_classic, sim_M)

        W_dCovICA, _ = optimize_joint_dCovICA(X_whitened_classic, lags=np.array([0]))
        amari_errors_setting_4[0, i] = amari_error(
            W_dCovICA, M_true_classic, standardize=True
        )
        W_dCovICA_lagged, _ = optimize_joint_dCovICA(
            X_whitened_classic,
            lags=np.array(
                [
                    0,
                    1,
                    2,
                    3,
                    4,
                ]
            ),
        )
        amari_errors_setting_4[1, i] = amari_error(
            W_dCovICA_lagged, M_true_classic, standardize=True
        )

        fastica = FastICA(fun="exp", random_state=2651999)
        fastica.fit(X_data)
        W_fastICA = fastica.components_
        amari_errors_setting_4[2, i] = amari_error(W_fastICA, sim_M, standardize=True)

        r.assign("X_data", X_data)
        W_SOBI = r("coef(JADE:::SOBI.default(X_data, k=1:12))")
        amari_errors_setting_4[3, i] = amari_error(W_SOBI, sim_M, standardize=True)

        W_gFOBI = r("coef(tsBSS:::gFOBI.default(X_data, k=0:12))")
        amari_errors_setting_4[4, i] = amari_error(W_gFOBI, sim_M, standardize=True)

        W_gJADE = r(
            """
            tryCatch(
                {
                coef(tsBSS:::gJADE.default(X_data, k = 0:12))
                },
                error = function(e) {
                warning('tsBSS:::gJADE.default threw an error in setting 4. Returning NULL.')
                return(NULL)
                }
            )
            """
        )

        if isinstance(W_gJADE, NULLType):
            amari_errors_setting_4[5, i] = np.nan
            print("nan in setting 4")
        else:
            amari_errors_setting_4[5, i] = amari_error(W_gJADE, sim_M, standardize=True)

        W_dCovICA_laggedtr2, _ = optimize_joint_dCovICA(
            X_whitened_classic,
            lags=np.array(
                [
                    0,
                    1,
                    2,
                    3,
                    4,
                ]
            ),
            transf=2,
        )
        amari_errors_setting_4[6, i] = amari_error(
            W_dCovICA_laggedtr2, M_true_classic, standardize=True
        )

        W_dCovICA_laggedtr4, _ = optimize_joint_dCovICA(
            X_whitened_classic,
            lags=np.array(
                [
                    0,
                    1,
                    2,
                    3,
                    4,
                ]
            ),
            transf=4,
        )
        amari_errors_setting_4[7, i] = amari_error(
            W_dCovICA_laggedtr4, M_true_classic, standardize=True
        )

    means = np.column_stack(
        [
            np.nanmean(amari_errors_setting_1, axis=1),
            np.nanmean(amari_errors_setting_2, axis=1),
            np.nanmean(amari_errors_setting_3, axis=1),
            np.nanmean(amari_errors_setting_4, axis=1),
        ]
    )
    df = pd.DataFrame(
        means,
        index=[
            "dCovICA",
            "dCovICA_mlags",
            "fastICA",
            "SOBI",
            "gFOBI",
            "gJADE",
            "dCovICA_mlags_tr2",
            "dCovICA_mlags_tr4",
        ],
        columns=["setting_1", "setting_2", "setting_3", "setting_4"],
    )
    print(df)

    df.to_csv(
        f"oct27_amaripersetting_dimension{dimension}_n{n_observations}_nsim{n_simulations}_8methods.csv",
        index=True,
    )
