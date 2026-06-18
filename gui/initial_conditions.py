import ast
import operator

import numpy as np

SAFE_NUMPY_FUNCS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
    "abs": np.abs, "sign": np.sign,
    "ones_like": np.ones_like, "zeros_like": np.zeros_like,
    "where": np.where, "maximum": np.maximum, "minimum": np.minimum,
    "tanh": np.tanh, "cosh": np.cosh, "sinh": np.sinh,
}

SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node, variables):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body, variables)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"İzin verilmeyen sabit: {node.value!r}")

    if isinstance(node, ast.Name):
        if node.id in variables:
            return variables[node.id]
        raise ValueError(f"Bilinmeyen değişken: {node.id}")

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in SAFE_OPS:
            raise ValueError(f"İzin verilmeyen operasyon: {op_type.__name__}")
        left = _safe_eval(node.left, variables)
        right = _safe_eval(node.right, variables)
        return SAFE_OPS[op_type](left, right)

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in SAFE_OPS:
            raise ValueError(f"İzin verilmeyen operasyon: {op_type.__name__}")
        operand = _safe_eval(node.operand, variables)
        return SAFE_OPS[op_type](operand)

    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute):
            if (isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "np"
                    and node.func.attr in SAFE_NUMPY_FUNCS):
                func = SAFE_NUMPY_FUNCS[node.func.attr]
                args = [_safe_eval(arg, variables) for arg in node.args]
                return func(*args)

        if isinstance(node.func, ast.Name) and node.func.id in SAFE_NUMPY_FUNCS:
            func = SAFE_NUMPY_FUNCS[node.func.id]
            args = [_safe_eval(arg, variables) for arg in node.args]
            return func(*args)

        raise ValueError(f"İzin verilmeyen fonksiyon: {ast.dump(node.func)}")

    if isinstance(node, ast.Compare):
        left = _safe_eval(node.left, variables)
        for op, comparator in zip(node.ops, node.comparators):
            right = _safe_eval(comparator, variables)
            if isinstance(op, ast.Lt):
                left = left < right
            elif isinstance(op, ast.LtE):
                left = left <= right
            elif isinstance(op, ast.Gt):
                left = left > right
            elif isinstance(op, ast.GtE):
                left = left >= right
            elif isinstance(op, ast.Eq):
                left = left == right
            else:
                raise ValueError(f"İzin verilmeyen karşılaştırma: {type(op).__name__}")
        return left

    raise ValueError(f"İzin verilmeyen ifade: {ast.dump(node)}")


def safe_math_eval(expr: str, variables: dict) -> np.ndarray:
    tree = ast.parse(expr, mode="eval")
    return np.asarray(_safe_eval(tree, variables))


def create_initial_condition(name: str, x: np.ndarray, params: dict) -> np.ndarray:
    L = x[-1] - x[0]
    amplitude = params.get("amplitude", 1.0)

    if name == "sine":
        return amplitude * np.sin(2 * np.pi * x / L)
    elif name == "step":
        center = (x[0] + x[-1]) / 2
        width = L / 4
        return amplitude * np.where(
            (x >= center - width) & (x <= center + width), 1.0, 0.0
        )
    elif name == "gaussian":
        center = (x[0] + x[-1]) / 2
        sigma = L / 10
        return amplitude * np.exp(-((x - center) ** 2) / (2 * sigma**2))
    elif name == "sawtooth":
        return amplitude * (x - x[0]) / L
    elif name == "custom":
        expr = params.get("expression", "sin(2*pi*x/L)")
        variables = {"x": x, "L": L, "pi": np.pi}
        return safe_math_eval(expr, variables)
    else:
        return np.zeros_like(x)


def create_initial_condition_2d(name: str, X: np.ndarray, Y: np.ndarray, params: dict) -> np.ndarray:
    Lx = X[0, -1] - X[0, 0]
    Ly = Y[-1, 0] - Y[0, 0]
    amplitude = params.get("amplitude", 1.0)

    if name == "gaussian":
        cx = (X[0, 0] + X[0, -1]) / 2
        cy = (Y[0, 0] + Y[-1, 0]) / 2
        sigma = min(Lx, Ly) / 10
        return amplitude * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sigma ** 2))
    elif name == "step":
        cx = (X[0, 0] + X[0, -1]) / 2
        cy = (Y[0, 0] + Y[-1, 0]) / 2
        wx = Lx / 4
        wy = Ly / 4
        mask = (np.abs(X - cx) <= wx) & (np.abs(Y - cy) <= wy)
        return amplitude * np.where(mask, 1.0, 0.0)
    elif name == "sine":
        return amplitude * np.sin(2 * np.pi * X / max(Lx, 1e-10)) * np.sin(2 * np.pi * Y / max(Ly, 1e-10))
    elif name == "custom":
        expr = params.get("expression", "sin(2*pi*X) * sin(2*pi*Y)")
        variables = {"X": X, "Y": Y, "x": X, "y": Y, "Lx": Lx, "Ly": Ly, "pi": np.pi}
        return safe_math_eval(expr, variables)
    else:
        return np.zeros_like(X)


IC_REGISTRY_2D = {
    "gaussian": "Gauss 2D",
    "step": "Step 2D",
    "sine": "Sine 2D",
    "custom": "Özel...",
}


IC_REGISTRY = {
    "sine": "sin(2\u03c0x/L)",
    "step": "Step",
    "gaussian": "Gauss",
    "sawtooth": "Sawtooth",
    "custom": "Özel...",
}
