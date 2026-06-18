import numpy as np
import pytest

from gui.initial_conditions import create_initial_condition, safe_math_eval


def test_custom_initial_condition_evaluates_allowed_numpy_expression():
    x = np.linspace(0.0, 1.0, 5)
    u = create_initial_condition("custom", x, {"expression": "sin(2*pi*x/L)"})

    assert u.shape == x.shape
    assert np.all(np.isfinite(u))


def test_safe_math_eval_rejects_unsafe_calls():
    with pytest.raises(ValueError):
        safe_math_eval("__import__('os').system('echo bad')", {"x": np.array([1.0])})
