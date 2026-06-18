import numpy as np


def l1_norm(u_numerical: np.ndarray, u_exact: np.ndarray, dx: float) -> float:
    return float(np.sum(np.abs(u_numerical - u_exact)) * dx)


def l2_norm(u_numerical: np.ndarray, u_exact: np.ndarray, dx: float) -> float:
    return float(np.sqrt(np.sum((u_numerical - u_exact) ** 2) * dx))


def linf_norm(u_numerical: np.ndarray, u_exact: np.ndarray) -> float:
    return float(np.max(np.abs(u_numerical - u_exact)))


def compute_all_norms(u_numerical: np.ndarray, u_exact: np.ndarray, dx: float) -> dict:
    return {
        "L1": l1_norm(u_numerical, u_exact, dx),
        "L2": l2_norm(u_numerical, u_exact, dx),
        "Linf": linf_norm(u_numerical, u_exact),
    }


def l2_norm_2d(u_numerical: np.ndarray, u_exact: np.ndarray, dx: float, dy: float) -> float:
    return float(np.sqrt(np.sum((u_numerical - u_exact) ** 2) * dx * dy))


linf_norm_2d = linf_norm


def compute_all_norms_2d(u_numerical: np.ndarray, u_exact: np.ndarray, dx: float, dy: float) -> dict:
    return {
        "L1": float(np.sum(np.abs(u_numerical - u_exact)) * dx * dy),
        "L2": l2_norm_2d(u_numerical, u_exact, dx, dy),
        "Linf": linf_norm_2d(u_numerical, u_exact),
    }
