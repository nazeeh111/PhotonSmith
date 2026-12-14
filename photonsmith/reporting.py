"""JSON-safe public simulation data and independent verification."""

import numpy as np
from .physics import DEFAULTS, solve
from .quality import plain, require_finite
from .convergence import fourier_samples, grid_samples, power_check
from .configuration import parse_config
from .design import geometry_audit


def efficiency(result, order):
    return float(result["T"][np.flatnonzero(result["orders"] == order)[0]])


def public_simulation(
    params,
    wavelength=1.55,
    target_order=1,
    material_index=2.0,
    min_feature=0.36,
    harmonics=9,
    spectrum=True,
):
    r = solve(
        params,
        wavelength,
        harmonics,
        fields=True,
        nx=96,
        nz=97,
        material_index=material_index,
    )
    out = dict(
        params=list(params), harmonics=harmonics,
        period=DEFAULTS["period"], layer_height=DEFAULTS["layer_height"],
        wavelength=wavelength,
        target_order=target_order,
        material_index=material_index,
        min_feature=min_feature,
        orders=r["orders"],
        T=r["T"],
        R=r["R"],
        transmission=r["total_T"],
        reflection=r["total_R"],
        balance=r["power_balance"],
        efficiency=efficiency(r, target_order),
        residual=r["residual"],
        numerical_admission=r["numerical_admission"],
        field=dict(
            nx=len(r["x"]),
            nz=len(r["z"]),
            x=r["x"],
            z=r["z"],
            real=r["field"].real,
            imag=r["field"].imag,
            epsilon=r["epsilon"],
        ),
        history=[],
        constraint_audit=geometry_audit(params, min_feature),
        provenance=dict(
            solver="Fourier-modal TE Maxwell",
            harmonics=harmonics,
            polarization="E_perp (E_y in x-z plane), invariant out of plane",
            units="um",
            source="unit-amplitude plane wave at z=0, normal incidence",
            status="simulated; run independent validation for this geometry",
        ),
    )
    if spectrum:
        waves = np.linspace(1.3, 1.7, 21)
        spectra = [solve(params, w, harmonics, material_index=material_index) for w in waves]
        out["spectrum"] = dict(
            wavelength=waves,
            efficiency=[efficiency(s, target_order) for s in spectra],
            transmission=[s["total_T"] for s in spectra],
        )
    return plain(out)


def validate_design(params, wavelength=1.55, target_order=1, material_index=2.0,
                    fine=False, harmonics=13, min_feature=0.36):
    """Check each physical power channel, retaining legacy target diagnostics."""
    if type(harmonics) is not int or not 7 <= harmonics <= 15:
        raise ValueError('Validation requires an integer final harmonic order from 7 to 15.')
    if type(fine) is not bool:
        raise ValueError('Choose a Boolean fine-grid flag.')
    settings = parse_config(dict(params=params, wavelength=wavelength, target_order=target_order,
                                 material_index=material_index, min_feature=min_feature))
    geometry = dict(params=settings["params"], wavelength=wavelength, material_index=material_index,
                    period=DEFAULTS["period"], layer_height=DEFAULTS["layer_height"])
    orders = list(range(3, harmonics + 1, 2))
    if orders[-1] != harmonics:
        orders.append(harmonics)
    spectral, primary_field = fourier_samples(geometry, orders, target_order, "legacy", field=fine)
    labels = spectral[-1]["propagating_orders"]
    independent, grid_field = grid_samples(geometry, labels, fine=fine)
    target_index = int(np.flatnonzero(labels == target_order)[0])
    for row in independent:
        row["efficiency"] = float(row["T"][target_index])

    criteria = dict(cross_solver_abs_max=0.015, spectral_last_three_range_max=0.003,
                    grid_delta_max=0.005, balance_error_max=1e-6, primary_residual_max=1e-8)
    checks = {
        "spectral": power_check(spectral[-3:], labels, criteria["spectral_last_three_range_max"]),
        "grid": power_check(independent[-2:], labels, criteria["grid_delta_max"]),
        "cross_solver": power_check([spectral[-1], independent[-1]], labels, criteria["cross_solver_abs_max"]),
    }
    failed = [name for name, check in checks.items() if not check["passed"]]
    primary, grid = spectral[-1], independent[-1]
    if max(grid["outside_continuum_T"], grid["outside_continuum_R"]) >= criteria["cross_solver_abs_max"]:
        failed.append("outside_continuum")
    if max(abs(r["balance"] - 1) for r in (primary, grid)) >= criteria["balance_error_max"]:
        failed.append("balance")
    if primary["residual"] >= criteria["primary_residual_max"]:
        failed.append("residual")

    spectral_delta = float(np.ptp([s["efficiency"] for s in spectral[-3:]]))
    grid_delta = abs(grid["efficiency"] - independent[-2]["efficiency"])
    cross = abs(grid["efficiency"] - primary["efficiency"])
    config = dict(geometry, target_order=target_order, min_feature=min_feature, harmonics=harmonics,
                  independent=dict(nx=grid["nx"], steps_per_layer=grid["steps_per_layer"]))
    result = dict(
        schema="photonsmith-validation-v2", configuration=config, propagating_orders=labels,
        spectral_convergence=spectral, final_harmonics=harmonics, grid_convergence=independent,
        primary_efficiency=primary["efficiency"], independent_efficiency=grid["efficiency"],
        efficiency_absolute_difference=cross, spectral_last_delta=spectral_delta, grid_last_delta=grid_delta,
        target_power_passed=(cross < criteria["cross_solver_abs_max"]
                             and spectral_delta < criteria["spectral_last_three_range_max"]
                             and grid_delta < criteria["grid_delta_max"]),
        criteria=criteria, power_checks=checks, failed_checks=failed,
        solver="Independent real-space finite differences with discrete radiation boundary",
        note="Each propagating T/R order and both totals are checked. Agreement is conditional on the "
             "sampled resolutions of this lossless 2D TE model.",
    )
    if fine:
        # Same interior nodes. The primary field includes 90 exterior steps on either side.
        inside = primary_field[90:271]
        difference = float(np.linalg.norm(inside - grid_field) / np.linalg.norm(inside))
        require_finite(difference)
        result["complex_field_relative_l2"] = difference
        criteria["complex_field_relative_l2_max"] = 0.1
        if difference >= criteria["complex_field_relative_l2_max"]:
            failed.append("complex_field")
    result["passed"] = not failed
    return plain(result)
