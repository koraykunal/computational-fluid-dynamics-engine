import pytest

from core.domain import Grid, Grid2D


def test_grid_periodic_spacing_and_points():
    grid = Grid(x_start=0.0, x_end=2.0, t_end=1.0, nx=4, nt=10, periodic=True)

    assert grid.dx == pytest.approx(0.5)
    assert grid.dt == pytest.approx(0.1)
    assert grid.x.tolist() == pytest.approx([0.0, 0.5, 1.0, 1.5])


def test_grid_rejects_invalid_values():
    with pytest.raises(ValueError, match="nx"):
        Grid(x_start=0.0, x_end=1.0, t_end=1.0, nx=1, nt=10)

    with pytest.raises(ValueError, match="nt"):
        Grid(x_start=0.0, x_end=1.0, t_end=1.0, nx=10, nt=0)

    with pytest.raises(ValueError, match="x_end"):
        Grid(x_start=1.0, x_end=1.0, t_end=1.0, nx=10, nt=10)


def test_grid2d_rejects_invalid_values():
    with pytest.raises(ValueError, match="ny"):
        Grid2D(
            x_start=0.0,
            x_end=1.0,
            y_start=0.0,
            y_end=1.0,
            t_end=1.0,
            nx=10,
            ny=1,
            nt=10,
        )
