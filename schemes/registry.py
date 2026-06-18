from schemes.upwind import UpwindScheme
from schemes.explicit_central import ExplicitCentralScheme
from schemes.upwind2d import UpwindScheme2D
from schemes.explicit_central2d import ExplicitCentralScheme2D
from schemes.lax_friedrichs import LaxFriedrichsScheme
from schemes.lax_friedrichs2d import LaxFriedrichsScheme2D
from schemes.lax_wendroff import LaxWendroffScheme
from schemes.lax_wendroff2d import LaxWendroffScheme2D
from schemes.maccormack import MacCormackScheme
from schemes.maccormack2d import MacCormackScheme2D
from schemes.tvd import TVDScheme
from schemes.tvd2d import TVDScheme2D
from schemes.weno5 import WENO5Scheme
from schemes.weno5_2d import WENO5Scheme2D
from schemes.crank_nicolson import CrankNicolsonScheme


SCHEME_REGISTRY_1D = {
    "Upwind": {"class": UpwindScheme, "label": "Upwind"},
    "Central": {"class": ExplicitCentralScheme, "label": "Central"},
    "Lax-Friedrichs": {"class": LaxFriedrichsScheme, "label": "Lax-Friedrichs"},
    "Lax-Wendroff": {"class": LaxWendroffScheme, "label": "Lax-Wendroff"},
    "MacCormack": {"class": MacCormackScheme, "label": "MacCormack"},
    "TVD-Minmod": {"class": TVDScheme, "label": "TVD Minmod", "args": {"limiter": "Minmod"}},
    "TVD-Superbee": {"class": TVDScheme, "label": "TVD Superbee", "args": {"limiter": "Superbee"}},
    "WENO-5": {"class": WENO5Scheme, "label": "WENO-5"},
    "Crank-Nicolson": {"class": CrankNicolsonScheme, "label": "Crank-Nicolson"},
}


SCHEME_REGISTRY_2D = {
    "Upwind": {"class": UpwindScheme2D, "label": "Upwind"},
    "Central": {"class": ExplicitCentralScheme2D, "label": "Central"},
    "Lax-Friedrichs": {"class": LaxFriedrichsScheme2D, "label": "Lax-Friedrichs"},
    "Lax-Wendroff": {"class": LaxWendroffScheme2D, "label": "Lax-Wendroff"},
    "MacCormack": {"class": MacCormackScheme2D, "label": "MacCormack"},
    "TVD-Minmod": {"class": TVDScheme2D, "label": "TVD Minmod", "args": {"limiter": "Minmod"}},
    "TVD-Superbee": {"class": TVDScheme2D, "label": "TVD Superbee", "args": {"limiter": "Superbee"}},
    "WENO-5": {"class": WENO5Scheme2D, "label": "WENO-5"},
}


try:
    from schemes.upwind2d_gpu import UpwindScheme2DGPU
    from schemes.explicit_central2d_gpu import ExplicitCentralScheme2DGPU
    SCHEME_REGISTRY_2D_GPU = {
        "Upwind": {"class": UpwindScheme2DGPU, "label": "Upwind (GPU)"},
        "Central": {"class": ExplicitCentralScheme2DGPU, "label": "Central (GPU)"},
    }
except ImportError:
    SCHEME_REGISTRY_2D_GPU = {}


def create_scheme_1d(name: str):
    entry = SCHEME_REGISTRY_1D[name]
    args = entry.get("args", {})
    return entry["class"](**args)


def create_scheme_2d(name: str, gpu: bool = False):
    if gpu and name in SCHEME_REGISTRY_2D_GPU:
        return SCHEME_REGISTRY_2D_GPU[name]["class"]()
    entry = SCHEME_REGISTRY_2D[name]
    args = entry.get("args", {})
    return entry["class"](**args)


def gpu_scheme_supported(scheme_name: str, equation_name: str) -> bool:
    return equation_name == "Burgers" and scheme_name in SCHEME_REGISTRY_2D_GPU
