import json

from analysis.fingerprint import compare_scheme_fingerprints_1d, compute_scheme_fingerprint_1d
from analysis.report import ExperimentReport, export_report_json
from analysis.stability_atlas import scan_cfl_1d
from benchmarks.scalar_1d import diffusion_gaussian, linear_advection_sine
from schemes.explicit_central import ExplicitCentralScheme
from schemes.upwind import UpwindScheme


def test_linear_advection_benchmark_is_reproducible():
    benchmark = linear_advection_sine(nx=32, cfl=0.4, t_end=0.1)

    assert benchmark.name == "linear_advection_sine"
    assert benchmark.grid.nx == 32
    assert benchmark.grid.nt > 0
    assert benchmark.u0.shape == (34,)
    assert benchmark.exact is not None


def test_diffusion_benchmark_is_reproducible():
    benchmark = diffusion_gaussian(nx=32, diffusion_number=0.2, t_end=0.001)

    assert benchmark.name == "diffusion_gaussian"
    assert benchmark.grid.nx == 32
    assert benchmark.grid.nt > 0
    assert benchmark.u0.shape == (34,)
    assert benchmark.exact is not None


def test_scheme_fingerprint_produces_metrics():
    benchmark = linear_advection_sine(nx=48, cfl=0.4, t_end=0.1)
    fingerprint = compute_scheme_fingerprint_1d(
        name="Upwind",
        grid=benchmark.grid,
        equation=benchmark.equation,
        scheme=UpwindScheme(use_numba=False),
        bc=benchmark.bc,
        u0=benchmark.u0,
        exact=benchmark.exact,
    )

    assert fingerprint.completed is True
    assert fingerprint.steps == benchmark.grid.nt
    assert fingerprint.elapsed >= 0.0
    assert fingerprint.errors is not None
    assert fingerprint.errors["Linf"] >= 0.0
    assert fingerprint.total_variation_final >= 0.0


def test_scheme_fingerprint_comparison_runs_multiple_schemes():
    benchmark = linear_advection_sine(nx=48, cfl=0.3, t_end=0.05)
    results = compare_scheme_fingerprints_1d(
        benchmark,
        {
            "Upwind": lambda: UpwindScheme(use_numba=False),
            "Central": lambda: ExplicitCentralScheme(use_numba=False),
        },
    )

    assert [result.name for result in results] == ["Upwind", "Central"]
    assert all(result.errors is not None for result in results)


def test_stability_atlas_scans_cfl_values():
    samples = scan_cfl_1d(
        benchmark_factory=linear_advection_sine,
        scheme_factory=lambda: UpwindScheme(use_numba=False),
        cfl_values=[0.2, 0.4, 0.8],
        nx=40,
    )

    assert [sample.cfl for sample in samples] == [0.2, 0.4, 0.8]
    assert all(sample.nt > 0 for sample in samples)
    assert all(sample.status in {"stable", "inaccurate", "unstable", "diverged"} for sample in samples)


def test_experiment_report_exports_json(tmp_path):
    benchmark = linear_advection_sine(nx=32, cfl=0.4, t_end=0.05)
    fingerprints = compare_scheme_fingerprints_1d(
        benchmark,
        {"Upwind": lambda: UpwindScheme(use_numba=False)},
    )
    samples = scan_cfl_1d(
        benchmark_factory=linear_advection_sine,
        scheme_factory=lambda: UpwindScheme(use_numba=False),
        cfl_values=[0.2],
        nx=32,
    )
    report = ExperimentReport(
        title="Short term analysis smoke test",
        benchmark=benchmark.name,
        metadata={"nx": benchmark.grid.nx},
        fingerprints=[item.as_dict() for item in fingerprints],
        stability_samples=[item.as_dict() for item in samples],
    )
    path = tmp_path / "report.json"

    export_report_json(path, report)
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["title"] == "Short term analysis smoke test"
    assert data["benchmark"] == "linear_advection_sine"
    assert data["fingerprints"][0]["name"] == "Upwind"
