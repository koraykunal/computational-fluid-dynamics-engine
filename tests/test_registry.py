from schemes.registry import gpu_scheme_supported


def test_gpu_scheme_support_is_restricted_to_burgers_upwind_and_central():
    assert gpu_scheme_supported("Upwind", "Burgers") is True
    assert gpu_scheme_supported("Central", "Burgers") is True
    assert gpu_scheme_supported("WENO-5", "Burgers") is False
    assert gpu_scheme_supported("Upwind", "LinearAdvection") is False
