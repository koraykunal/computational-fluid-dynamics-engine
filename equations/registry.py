from equations.burgers import BurgersEquation
from equations.burgers2d import BurgersEquation2D
from equations.linear_advection import LinearAdvection
from equations.linear_advection2d import LinearAdvection2D
from equations.diffusion import DiffusionEquation
from equations.diffusion2d import DiffusionEquation2D
from equations.advection_diffusion import AdvectionDiffusion
from equations.advection_diffusion2d import AdvectionDiffusion2D
from equations.inviscid_burgers import InviscidBurgers
from equations.inviscid_burgers2d import InviscidBurgers2D
from equations.navier_stokes2d import IncompressibleNavierStokes2D


EQUATION_REGISTRY_1D = {
    "Burgers": {
        "class": BurgersEquation,
        "label": "Burgers Denklemi",
        "formula_1d": "∂u/∂t + u·∂u/∂x = ν·∂²u/∂x²",
        "params_schema": [
            {"name": "nu", "label": "ν (viskozite)", "min": 0.0001, "max": 1.0, "default": 0.01, "decimals": 4, "step": 0.005},
        ],
    },
    "LinearAdvection": {
        "class": LinearAdvection,
        "label": "Lineer Adveksiyon",
        "formula_1d": "∂u/∂t + cₓ·∂u/∂x = ν·∂²u/∂x²",
        "params_schema": [
            {"name": "cx", "label": "cₓ (hız)", "min": -10.0, "max": 10.0, "default": 1.0, "decimals": 2, "step": 0.25},
            {"name": "nu", "label": "ν (difüzyon)", "min": 0.0, "max": 1.0, "default": 0.0, "decimals": 4, "step": 0.005},
        ],
    },
    "Diffusion": {
        "class": DiffusionEquation,
        "label": "Difüzyon (Isı) Denklemi",
        "formula_1d": "∂u/∂t = ν·∂²u/∂x²",
        "params_schema": [
            {"name": "nu", "label": "ν (difüzyon)", "min": 0.0001, "max": 1.0, "default": 0.01, "decimals": 4, "step": 0.005},
        ],
    },
    "AdvectionDiffusion": {
        "class": AdvectionDiffusion,
        "label": "Adveksiyon-Difüzyon",
        "formula_1d": "∂u/∂t + cₓ·∂u/∂x = ν·∂²u/∂x²",
        "params_schema": [
            {"name": "cx", "label": "cₓ (hız)", "min": -10.0, "max": 10.0, "default": 1.0, "decimals": 2, "step": 0.25},
            {"name": "nu", "label": "ν (difüzyon)", "min": 0.0001, "max": 1.0, "default": 0.01, "decimals": 4, "step": 0.005},
        ],
    },
    "InviscidBurgers": {
        "class": InviscidBurgers,
        "label": "Inviscid Burgers",
        "formula_1d": "∂u/∂t + u·∂u/∂x = ε·∂²u/∂x²",
        "params_schema": [
            {"name": "epsilon", "label": "ε (yapay viskozite)", "min": 0.0, "max": 0.1, "default": 0.0, "decimals": 4, "step": 0.001},
        ],
    },
}


EQUATION_REGISTRY_2D = {
    "Burgers": {
        "class": BurgersEquation2D,
        "label": "2D Burgers Denklemi",
        "formula_2d": "∂u/∂t + u·∂u/∂x + u·∂u/∂y = ν·∇²u",
        "params_schema": [
            {"name": "nu", "label": "ν (viskozite)", "min": 0.0001, "max": 1.0, "default": 0.01, "decimals": 4, "step": 0.005},
        ],
    },
    "LinearAdvection": {
        "class": LinearAdvection2D,
        "label": "2D Lineer Adveksiyon",
        "formula_2d": "∂u/∂t + cₓ·∂u/∂x + cᵧ·∂u/∂y = ν·∇²u",
        "params_schema": [
            {"name": "cx", "label": "cₓ (hız x)", "min": -10.0, "max": 10.0, "default": 1.0, "decimals": 2, "step": 0.25},
            {"name": "cy", "label": "cᵧ (hız y)", "min": -10.0, "max": 10.0, "default": 0.0, "decimals": 2, "step": 0.25},
            {"name": "nu", "label": "ν (difüzyon)", "min": 0.0, "max": 1.0, "default": 0.0, "decimals": 4, "step": 0.005},
        ],
    },
    "Diffusion": {
        "class": DiffusionEquation2D,
        "label": "2D Difüzyon (Isı) Denklemi",
        "formula_2d": "∂u/∂t = ν·∇²u",
        "params_schema": [
            {"name": "nu", "label": "ν (difüzyon)", "min": 0.0001, "max": 1.0, "default": 0.01, "decimals": 4, "step": 0.005},
        ],
    },
    "AdvectionDiffusion": {
        "class": AdvectionDiffusion2D,
        "label": "2D Adveksiyon-Difüzyon",
        "formula_2d": "∂u/∂t + cₓ·∂u/∂x + cᵧ·∂u/∂y = ν·∇²u",
        "params_schema": [
            {"name": "cx", "label": "cₓ (hız x)", "min": -10.0, "max": 10.0, "default": 1.0, "decimals": 2, "step": 0.25},
            {"name": "cy", "label": "cᵧ (hız y)", "min": -10.0, "max": 10.0, "default": 0.0, "decimals": 2, "step": 0.25},
            {"name": "nu", "label": "ν (difüzyon)", "min": 0.0001, "max": 1.0, "default": 0.01, "decimals": 4, "step": 0.005},
        ],
    },
    "InviscidBurgers": {
        "class": InviscidBurgers2D,
        "label": "2D Inviscid Burgers",
        "formula_2d": "∂u/∂t + u·∂u/∂x + u·∂u/∂y = ε·∇²u",
        "params_schema": [
            {"name": "epsilon", "label": "ε (yapay viskozite)", "min": 0.0, "max": 0.1, "default": 0.0, "decimals": 4, "step": 0.001},
        ],
    },
}


EQUATION_REGISTRY_2D.update({
    "NavierStokes": {
        "class": IncompressibleNavierStokes2D,
        "label": "2D Incompressible Navier-Stokes",
        "formula_2d": "du/dt + u*grad(u) = -grad(p)/rho + nu*lap(u), div(u)=0",
        "params_schema": [
            {"name": "reynolds", "label": "Re", "min": 1.0, "max": 5000.0, "default": 100.0, "decimals": 1, "step": 50.0},
            {"name": "lid_velocity", "label": "U_lid", "min": -10.0, "max": 10.0, "default": 1.0, "decimals": 2, "step": 0.25},
            {"name": "length", "label": "L_ref", "min": 0.1, "max": 100.0, "default": 1.0, "decimals": 2, "step": 0.5},
            {"name": "rho", "label": "rho", "min": 0.01, "max": 100.0, "default": 1.0, "decimals": 2, "step": 0.25},
            {"name": "poisson_tol", "label": "Poisson tol", "min": 0.000001, "max": 0.01, "default": 0.00001, "decimals": 6, "step": 0.00001},
            {"name": "poisson_max_iter", "label": "Poisson iter", "min": 10.0, "max": 5000.0, "default": 300.0, "decimals": 0, "step": 50.0},
            {"name": "sor_omega", "label": "SOR omega", "min": 1.0, "max": 1.95, "default": 1.7, "decimals": 2, "step": 0.05},
            {"name": "smagorinsky_cs", "label": "LES Cs", "min": 0.0, "max": 0.3, "default": 0.0, "decimals": 3, "step": 0.01},
        ],
    },
})


def create_equation_1d(name: str, params: dict):
    entry = EQUATION_REGISTRY_1D[name]
    return entry["class"](**params)


def create_equation_2d(name: str, params: dict):
    entry = EQUATION_REGISTRY_2D[name]
    return entry["class"](**params)
