import numpy as np


def export_csv_1d(filepath: str, x: np.ndarray, u: np.ndarray, t: float = None):
    header = "x,u"
    if t is not None:
        header = f"# t={t}\n{header}"
    data = np.column_stack([x, u])
    np.savetxt(filepath, data, delimiter=",", header=header, comments="")


def export_csv_2d(filepath: str, x: np.ndarray, y: np.ndarray, u: np.ndarray, t: float = None):
    X, Y = np.meshgrid(x, y)
    header = "x,y,u"
    if t is not None:
        header = f"# t={t}\n{header}"
    data = np.column_stack([X.ravel(), Y.ravel(), u.ravel()])
    np.savetxt(filepath, data, delimiter=",", header=header, comments="")


def export_vtk_2d(filepath: str, x: np.ndarray, y: np.ndarray, u: np.ndarray, field_name: str = "u"):
    if u.shape != (len(y), len(x)):
        raise ValueError(
            f"u.shape {u.shape} ile grid boyutları (ny={len(y)}, nx={len(x)}) uyuşmuyor"
        )
    ny, nx = u.shape
    nz = 1

    with open(filepath, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("CFD Engine Output\n")
        f.write("ASCII\n")
        f.write("DATASET STRUCTURED_GRID\n")
        f.write(f"DIMENSIONS {nx} {ny} {nz}\n")
        f.write(f"POINTS {nx * ny * nz} float\n")

        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)
        points = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        np.savetxt(f, points, fmt="%.10g")

        f.write(f"\nPOINT_DATA {nx * ny * nz}\n")
        f.write(f"SCALARS {field_name} float 1\n")
        f.write("LOOKUP_TABLE default\n")

        np.savetxt(f, u.ravel(), fmt="%.10g")
