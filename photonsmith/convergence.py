"""Auditable Fourier-order studies using either existing Maxwell backend."""
import numpy as np
from .physics import solve, DEFAULT_PARAMS, validate_params
from .quality import NumericalRefusal, plain


def _power_observables(sample):
    return np.r_[sample['T'], sample['R'], sample['transmission'], sample['reflection']]


def _sample(result, orders):
    matching = np.isin(result["orders"], orders)
    if not np.array_equal(result["orders"][matching], orders):
        raise NumericalRefusal("Solver did not resolve every continuum order label.")
    return dict(
        T=result["T"][matching], R=result["R"][matching],
        transmission=result["total_T"], reflection=result["total_R"],
        outside_continuum_T=float(result["T"][~matching].sum()),
        outside_continuum_R=float(result["R"][~matching].sum()),
        balance=result["power_balance"], residual=result["residual"],
        numerical_admission=result["numerical_admission"],
    )


def fourier_samples(geometry, harmonics, target, backend, *, field=False):
    """Use the same continuum channels for the study and Studio checks."""
    ratio = geometry["period"] / geometry["wavelength"]
    if ratio > harmonics[0] + 1:
        raise ValueError("Smallest harmonic order omits a propagating diffraction channel.")
    limit = int(np.ceil(ratio)) - 1
    orders = np.arange(-limit, limit + 1)
    rows = []
    for m in harmonics:
        need_field = field and m == harmonics[-1]
        result = solve(geometry["params"], geometry["wavelength"], m, backend=backend,
                       period=geometry["period"], layer_height=geometry["layer_height"],
                       material_index=geometry["material_index"], fields=need_field, nx=128, nz=361)
        row = _sample(result, orders)
        target_index = int(np.flatnonzero(result["orders"] == target)[0])
        row.update(harmonics=int(m), propagating_orders=orders, efficiency=float(result["T"][target_index]))
        rows.append(row)
    return rows, result["field"] if field else None


def grid_samples(geometry, orders, *, fine=False):
    from .independent import solve_fdfd

    resolutions = [(32, 15), (64, 30), (96, 45)]
    if fine:
        resolutions.append((128, 60))
    rows = []
    for nx, steps in resolutions:
        result = solve_fdfd(**geometry, nx=nx, steps_per_layer=steps, fields=fine and nx == 128)
        rows.append(dict(nx=nx, steps_per_layer=steps, **_sample(result, orders)))
    return rows, result["field"] if fine else None


def power_check(samples, orders, tolerance):
    """Identify the largest absolute change without cancelling opposing channels."""
    values = np.array([_power_observables(s) for s in samples])
    ranges = np.ptp(values, axis=0)
    index = int(ranges.argmax())
    labels = [f"{side}[{int(order):+d}]" if order else f"{side}[0]" for side in ("T", "R") for order in orders]
    labels.extend(("total T", "total R"))
    resolutions = [f"M{s['harmonics']}" if "harmonics" in s else f"nx={s['nx']}" for s in samples]
    return dict(observable=labels[index], resolutions=resolutions, values=values[:, index],
                max_change=float(ranges[index]), tolerance=tolerance,
                passed=bool(ranges[index] < tolerance))


def _compare_grid(configuration, finest, tolerance):
    orders = finest["propagating_orders"]
    rows, _ = grid_samples(configuration, orders)
    change = power_check(rows[-2:], orders, tolerance)
    cross = power_check([finest, rows[-1]], orders, tolerance)
    outside = max(rows[-1]["outside_continuum_T"], rows[-1]["outside_continuum_R"])
    return dict(
        solver=("Independent real-space finite differences with a radiation boundary "
                "using the discrete lateral symbol and a centered axial derivative"),
        propagating_orders=orders, samples=rows,
        finest_grid_max_power_change=change["max_change"],
        finest_cross_solver_max_power_difference=cross["max_change"],
        power_checks={"grid": change, "cross_solver": cross},
        meets_comparison_tolerance=change["passed"] and cross["passed"] and outside < tolerance,
        criterion=("Each shared T/R channel, total T/R, and finest-grid power outside "
                   "continuum labels are checked against the study tolerance."),
        scope="Finite grid and cross-formulation comparisons using the same two-dimensional TE material model.",
    )


def spectral_study(params=DEFAULT_PARAMS, *, wavelength=1.55, target_order=1,
                   material_index=2.0, period=2.4, layer_height=0.3,
                   orders=(3, 5, 7, 9, 11, 13), backend='stable', tolerance=0.003,
                   independent=False):
    """Compare all propagating channel powers at the last three sampled orders.

    Meeting a finite sequence tolerance is evidence for that sample sequence,
    not a convergence certificate, independent validation or physical accuracy.
    NumericalRefusal aborts the whole study rather than skipping failed orders.
    """
    params = validate_params(params)
    orders = tuple(orders)
    if (not 3 <= len(orders) <= 15
            or any(isinstance(m, (bool, np.bool_)) or not isinstance(m, (int, np.integer)) or not 1 <= m <= 15 for m in orders)
            or any(a >= b for a, b in zip(orders, orders[1:]))):
        raise ValueError('Require 3..15 strictly increasing integer harmonic orders in 1..15.')
    if backend not in ('legacy', 'stable'):
        raise ValueError('Backend must be legacy or stable.')
    if isinstance(tolerance, (bool, np.bool_)) or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Tolerance must be a positive finite number.')
    dimensions = [wavelength, period, layer_height, material_index]
    if (any(isinstance(value, (bool, np.bool_)) for value in dimensions)
            or not np.isfinite(dimensions).all()
            or min(wavelength, period, layer_height) <= 0 or material_index < 1):
        raise ValueError('Require finite positive wavelength, period and height, and material index at least one.')
    if isinstance(target_order, (bool, np.bool_)) or not isinstance(target_order, (int, np.integer)) or abs(target_order) > orders[0]:
        raise ValueError('Target order must be an integer included at every sampled resolution.')
    geometry = dict(params=params, wavelength=wavelength, material_index=material_index,
                    period=period, layer_height=layer_height)
    rows, _ = fourier_samples(geometry, orders, target_order, backend)
    tail = rows[-3:]
    ranges = np.ptp(np.array([_power_observables(r) for r in tail]), axis=0)
    channel_range = float(max(ranges[:-2]))
    total_range = float(max(ranges[-2:]))
    check = power_check(tail, rows[-1]["propagating_orders"], tolerance)
    report = dict(
        schema='photonsmith-spectral-study-v1', backend=backend,
        configuration=dict(params=params, wavelength=wavelength, target_order=target_order,
                           material_index=material_index, period=period, layer_height=layer_height),
        samples=rows, tail_harmonics=list(orders[-3:]),
        tail_max_channel_power_range=channel_range, tail_max_total_power_range=total_range,
        tolerance=tolerance, meets_sampled_tolerance=check["passed"], spectral_check=check,
        criterion='Strictly below tolerance for each propagating T/R channel and total T/R over the last three samples.',
        limitations=['Finite sampled-order agreement is not a convergence certificate or error bound.',
                     'Uses one Fourier-modal formulation, not independent solver validation.',
                     'Lossless nondispersive 2D TE model; no fabrication or measurement validation.'],
    )
    if independent:
        report['limitations'][1] = 'The sampled-order criterion uses one Fourier-modal formulation.'
        report['independent_comparison'] = _compare_grid(geometry, rows[-1], tolerance)
    return plain(report)
