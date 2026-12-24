"""Read-only numerical-refinement comparison of stored TORAX references.
No solver run, input mutation, verification flag or pass/fail threshold.
Only use trusted local project pickle files.
"""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('JAX_ENABLE_X64', 'true')
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
VARIABLES = ('T_i', 'T_e', 'n_e')
UNITS = {'T_i': 'keV', 'T_e': 'keV', 'n_e': 'm^-3'}


def load_trajectory(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    bundle = pickle.loads(raw)
    states = bundle['states']
    if not states:
        raise ValueError(f'No states in {path}')
    times = np.asarray([float(s.t) for s in states])
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f'Times must be finite and strictly increasing: {path}')
    values = np.stack([np.stack([
        np.asarray(getattr(s.core_profiles.kinetic, name).value, dtype=float)
        for name in VARIABLES]) for s in states])
    rho = np.asarray(states[0].geometry.rho_norm, dtype=float)
    if rho.ndim != 1 or not np.isfinite(rho).all() or np.any(np.diff(rho) <= 0):
        raise ValueError(f'Invalid radial mesh: {path}')
    if values.shape != (len(times), 3, len(rho)):
        raise ValueError(f'Unexpected profile shape {values.shape}: {path}')
    for state in states:
        if not np.allclose(np.asarray(state.geometry.rho_norm), rho, rtol=0, atol=1e-12):
            raise ValueError('Time-dependent radial coordinate mesh is unsupported')
    dv = np.diff(np.stack([np.asarray(s.geometry.volume_face, dtype=float)
                          for s in states]), axis=1)
    if dv.shape != (len(times), len(rho)) or not np.isfinite(dv).all() or np.any(dv <= 0):
        raise ValueError(f'Nonpositive/invalid shell volumes: {path}')
    meta = bundle.get('metadata', {})
    source = {k: meta.get(k) for k in
              ('reference_model', 'version', 'source', 'source_commit',
               'torax_version', 'solver', 'config_sha256', 'dt_nominal', 'residual_tolerance')}
    source.update(path=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                  power_MW=bundle.get('power_MW', meta.get('power_MW')),
                  stored_complete_flag=bundle.get('complete'),
                  stored_verified_flag=bundle.get('verified'),
                  t_first_s=float(times[0]), t_last_s=float(times[-1]), stored_states=len(times))
    return {'t': times, 'y': values, 'rho': rho, 'dv': dv, 'source': source}


def interpolate(times, values, targets):
    """Piecewise-linear temporal interpolation, strictly without extrapolation."""
    targets = np.asarray(targets, dtype=float)
    if not np.isfinite(targets).all():
        raise ValueError('Interpolation targets must be finite')
    if targets.size and (targets.min() < times[0] or targets.max() > times[-1]):
        raise ValueError('Extrapolation forbidden')
    flat = np.asarray(values).reshape((len(times), -1))
    out = np.stack([np.interp(targets, times, flat[:, j])
                    for j in range(flat.shape[1])], axis=1)
    return out.reshape((len(targets),) + values.shape[1:])


def status(values):
    return {name: {'nonfinite_count': int(np.count_nonzero(~np.isfinite(values[:, i]))),
                   'nonpositive_count': int(np.count_nonzero(values[:, i] <= 0)),
                   'all_finite': bool(np.isfinite(values[:, i]).all()),
                   'all_positive': bool(np.isfinite(values[:, i]).all() and np.all(values[:, i] > 0))}
            for i, name in enumerate(VARIABLES)}


def metric_rows(coarse, fine, volumes, times, rho):
    """Equal scoring-time weights and normalized per-time shell-volume weights."""
    if len(times) == 0:
        return None
    weights = volumes / volumes.sum(axis=1, keepdims=True)
    rows = {}
    for k, name in enumerate(VARIABLES):
        c, f = coarse[:, k], fine[:, k]
        valid = np.isfinite(c) & np.isfinite(f)
        row = {'unit': UNITS[name], 'sample_times': len(times), 'radial_cells': len(rho),
               'nonfinite_pair_count': int((~valid).sum()),
               'nonpositive_fine_count': int((f <= 0).sum()),
               'zero_fine_denominator_count': int((f == 0).sum())}
        if not valid.all():
            row.update(rmse=None, fine_rms=None, rmse_over_fine_rms=None,
                       volume_weighted_bias=None, max_cell_relative_deviation=None,
                       max_cell_relative_location=None, max_abs_deviation=None,
                       reason='At least one scored coarse/fine value is nonfinite')
        else:
            e = c - f
            rmse = float(np.sqrt(np.mean(np.sum(weights * e**2, axis=1))))
            fine_rms = float(np.sqrt(np.mean(np.sum(weights * f**2, axis=1))))
            row.update(rmse=rmse, fine_rms=fine_rms,
                       rmse_over_fine_rms=rmse/fine_rms if fine_rms else None,
                       volume_weighted_bias=float(np.mean(np.sum(weights * e, axis=1))),
                       max_abs_deviation=float(np.max(np.abs(e))))
            if np.any(f == 0):
                row.update(max_cell_relative_deviation=None, max_cell_relative_location=None,
                           relative_metric_note='Undefined because a fine value is zero')
            else:
                relative = np.abs(e) / np.abs(f)
                it, ir = np.unravel_index(np.argmax(relative), relative.shape)
                row.update(max_cell_relative_deviation=float(relative[it, ir]),
                           max_cell_relative_location={'time_s': float(times[it]),
                               'rho': float(rho[ir]), 'coarse_value': float(c[it, ir]),
                               'fine_value': float(f[it, ir])})
        rows[name] = row
    return rows


def compare(coarse, fine, *, t_start=0.0, t_end=None, sampling='anchors',
            anchor_step=2.0, anchors=None):
    if not np.isfinite(t_start) or (t_end is not None and not np.isfinite(t_end)):
        raise ValueError('Requested start/end must be finite')
    if t_end is not None and t_end < t_start:
        raise ValueError('Requested end precedes start')
    if coarse['rho'].shape != fine['rho'].shape or not np.allclose(
            coarse['rho'], fine['rho'], rtol=0, atol=1e-12):
        raise ValueError('Radial grids differ; this audit does not resample radii')
    cp, fp = coarse['source'].get('power_MW'), fine['source'].get('power_MW')
    if cp is not None and fp is not None and not np.isclose(float(cp), float(fp)):
        raise ValueError('Cannot audit temporal refinement across different powers')
    start = max(float(coarse['t'][0]), float(fine['t'][0]), float(t_start))
    end = min(float(coarse['t'][-1]), float(fine['t'][-1]),
              float(t_end) if t_end is not None else np.inf)
    if end < start:
        raise ValueError('Trajectories have no requested common time coverage')
    if anchors is not None:
        requested = np.unique(np.asarray(anchors, dtype=float))
        if not np.isfinite(requested).all():
            raise ValueError('Anchors must be finite')
        times = requested[(requested >= start) & (requested <= end)]
        sampling_label = 'explicit_scoring_anchors'
    elif sampling == 'fine':
        requested = fine['t'][fine['t'] > start]
        times = requested[requested <= end]
        sampling_label = 'fine_accepted_times_equal_weight'
    else:
        if not np.isfinite(anchor_step) or anchor_step <= 0:
            raise ValueError('anchor_step must be finite and positive')
        stop = float(t_end) if t_end is not None else end
        first = np.floor(start / anchor_step) + 1
        requested = np.arange(first, np.floor(stop / anchor_step) + 1) * anchor_step
        times = requested[(requested >= start) & (requested <= end)]
        sampling_label = 'regular_scoring_anchors_equal_weight'
    rho = fine['rho']
    mask = (rho >= .25) & (rho < .9)
    if not mask.any():
        raise ValueError('No cells in 0.25 <= rho < 0.9')
    cy = interpolate(coarse['t'], coarse['y'], times)
    fy = interpolate(fine['t'], fine['y'], times)
    fv = interpolate(fine['t'], fine['dv'], times)
    end_times = np.asarray([end])
    ce = interpolate(coarse['t'], coarse['y'], end_times)
    fe = interpolate(fine['t'], fine['y'], end_times)
    ve = interpolate(fine['t'], fine['dv'], end_times)
    overlap_status = {}
    for name, tr in [('coarse', coarse), ('fine', fine)]:
        ts = np.unique(np.r_[start, tr['t'][(tr['t'] >= start) & (tr['t'] <= end)], end])
        overlap_status[name] = status(interpolate(tr['t'], tr['y'], ts))
    return {
        'purpose': 'Numerical refinement audit only; no solver run or acceptance decision',
        'inputs': {'coarse': coarse['source'], 'fine': fine['source']},
        'common_coverage': {'requested_start_s': t_start, 'requested_end_s': t_end,
            'start_s': start, 'end_s': end, 'duration_s': end-start,
            'requested_end_covered_by_both': None if t_end is None else bool(
                coarse['t'][-1] >= t_end and fine['t'][-1] >= t_end),
            'coarse_available_end_s': float(coarse['t'][-1]),
            'fine_available_end_s': float(fine['t'][-1])},
        'scoring': {'sampling': sampling_label, 'times_s': times.tolist(),
            'scored_time_count': len(times), 'requested_anchor_count': len(requested),
            'omitted_uncovered_anchor_count': len(requested)-len(times),
            'rho_interval': '0.25 <= rho < 0.9', 'rho_scored': rho[mask].tolist(),
            'weights': 'Fine shell volumes interpolated per time; normalize over scored radii separately per time, then equal mean over scoring times',
            'interpolation': 'Piecewise linear in physical time, no extrapolation or radial interpolation',
            'definition': 'RMSE=sqrt(mean_t(sum_r(w_tr*(coarse-fine)^2))); ratio=RMSE/sqrt(mean_t(sum_r(w_tr*fine^2))); max relative=max_tr(abs(coarse-fine)/abs(fine))',
            'density_unit': 'm^-3; divide density RMSE and bias by 1e19 for 1e19 m^-3 display',
            'relative_values_are': 'dimensionless fractions, not percentages'},
        'metrics': metric_rows(cy[:, :, mask], fy[:, :, mask], fv[:, mask], times, rho[mask]),
        'final_state': {'time_s': end, 'metrics': metric_rows(ce[:, :, mask], fe[:, :, mask], ve[:, mask], end_times, rho[mask])},
        'physical_checks': {'common_interval_all_radial_cells': overlap_status,
                           'all_stored_states_all_radial_cells': {
                               'coarse': status(coarse['y']), 'fine': status(fine['y'])}},
        'limitations': ['Differences estimate discretization sensitivity, not error against an exact solution.',
            'No verified flag or pass/fail threshold is assigned.',
            'Configuration hashes and source metadata require human consistency review.',
            'The fine trajectory is user-selected; smaller nominal timestep does not prove greater accuracy.',
            'Nonfinite scored pairs make aggregate metrics null; failures are not silently excluded.']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--coarse', type=Path, required=True)
    p.add_argument('--fine', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--t-start', type=float, default=0.0)
    p.add_argument('--t-end', type=float)
    p.add_argument('--sampling', choices=['anchors', 'fine'], default='anchors')
    p.add_argument('--anchor-step', type=float, default=2.0)
    p.add_argument('--anchors', help='Comma-separated explicit scoring times in physical seconds')
    args = p.parse_args()
    if args.output.resolve() in {args.coarse.resolve(), args.fine.resolve()}:
        raise ValueError('Output must not overwrite an input trajectory')
    c, f = load_trajectory(args.coarse), load_trajectory(args.fine)
    result = compare(c, f, t_start=args.t_start, t_end=args.t_end,
                     sampling=args.sampling, anchor_step=args.anchor_step,
                     anchors=None if args.anchors is None else [float(x) for x in args.anchors.split(',')])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'output': str(args.output.resolve()),
                      'common_coverage': result['common_coverage'],
                      'metrics': result['metrics'], 'final_state': result['final_state']}, allow_nan=False))


if __name__ == '__main__':
    main()
