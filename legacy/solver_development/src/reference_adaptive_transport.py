"""Integrate TORAX with real QuaLiKiz using embedded timestep refinement."""
import json
import math
import pickle
from pathlib import Path

import reference_generate as rg
import numpy as np
from absl import app
from torax._src.fvm import implicit_solve_block
from torax._src.solver import fixed_point_method
from reference_refinement_audit import VARIABLES, compare, load_trajectory

OUT = rg.ROOT / 'adaptive20'
ANCHORS = [0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5, *range(2, 81, 2)]
LOCAL_TOL = 0.003
GLOBAL_TOL = 0.01
MIN_STEP = 1e-7
MAX_STEP = 0.5


def frozen_transport(*, dt, runtime_params_t_plus_dt, geo_t_plus_dt, x_old,
                     x_new_guess, solver_state_t_plus_dt, coeffs_exp,
                     coeffs_callback, explicit_model_outputs, model_state):
    """Refresh real QuaLiKiz coefficients once per substep and solve implicitly."""
    cfg = runtime_params_t_plus_dt.solver
    coeffs = coeffs_callback(
        runtime_params_t_plus_dt, geo_t_plus_dt, solver_state_t_plus_dt,
        x=x_new_guess, explicit_model_outputs=explicit_model_outputs,
        model_state=model_state, allow_pereverzev=True,
    )
    return implicit_solve_block.implicit_solve_block(
        dt=dt, x_old=x_old, x_new_guess=x_new_guess, coeffs_old=coeffs_exp,
        coeffs_new=coeffs, theta_implicit=1.0,
        implicit_solver_type=cfg.implicit_solver_type,
    )


def profiles(state):
    return np.asarray([getattr(state.core_profiles.kinetic, variable).value
                       for variable in VARIABLES])


def advance(step, pair, target):
    state, post = pair
    rg.ACTIVE.update(power_MW=20, target_t=target)
    result = rg.jax.device_get(step(state, post, max_dt=target - float(state.t)))
    new, outputs = result
    values = profiles(new)
    if (abs(float(new.t)-target) > 1e-10 or
        step.check_for_errors(new, outputs) != rg.SimError.NO_ERROR or
        not np.isfinite(values).all() or not (values > 0).all()):
        raise FloatingPointError(f'Unphysical or incomplete step to {target}')
    return result


def discrepancy(coarse, fine):
    weights = np.diff(np.asarray(fine.geometry.volume_face))
    a, b = profiles(coarse), profiles(fine)
    return float(np.max(np.sqrt(((a-b)**2 @ weights) / (b**2 @ weights))))


def package(pairs, label):
    return dict(states=[s for s, _ in pairs], posts=[p for _, p in pairs],
                power_MW=20, complete=float(pairs[-1][0].t) >= 80,
                verified=False, metadata=dict(reference_model='real_QuaLiKiz_2.8.7',
                solver='first-order stabilized semi-implicit transport', label=label,
                torax_version='2.0.0', temporal_refinement_required=True))


def verify(directory, coarse, fine, target):
    for label, trajectory in [('coarse', coarse), ('fine', fine)]:
        rg.atomic_pickle(directory / f'{label}.pkl', package(trajectory, label))
    metrics = compare(load_trajectory(directory/'coarse.pkl'),
                      load_trajectory(directory/'fine.pkl'), t_start=0,
                      t_end=target, sampling='anchors', anchor_step=2,
                      anchors=[t for t in ANCHORS if t <= target])
    scores = {v: metrics['metrics'][v]['rmse_over_fine_rms'] for v in VARIABLES}
    final = {v: metrics['final_state']['metrics'][v]['rmse_over_fine_rms']
             for v in VARIABLES}
    passed = (metrics['common_coverage']['requested_end_covered_by_both'] and
              all(x is not None and x <= GLOBAL_TOL
                  for x in (*scores.values(), *final.values())))
    (directory / f'audit_{target}s.json').write_text(json.dumps(
        dict(passed=passed, ratios=scores, terminal_ratios=final, detail=metrics),
        indent=2, allow_nan=False))
    print('REFINEMENT', target, passed, scores, final, flush=True)
    return passed


def generate(directory, tol):
    directory.mkdir(exist_ok=True)
    cfg = rg.make_config(20, MAX_STEP, 1, 80)
    (directory/'configuration.json').write_text(json.dumps(cfg, indent=2))
    state, post, step = rg.prepare_simulation(rg.torax.ToraxConfig.from_dict(cfg))
    start = rg.jax.device_get((state, post))
    checkpoint = directory/'checkpoint.pkl'
    if checkpoint.exists():
        with checkpoint.open('rb') as stream:
            coarse, fine, h = pickle.load(stream)
    else:
        coarse, fine, h = [start], [start], 1e-3
    for target in ANCHORS:
        if target <= float(coarse[-1][0].t)+1e-10:
            if target == 2 and not verify(directory, coarse, fine, target):
                return False
            continue
        while (t := float(coarse[-1][0].t)) < target-1e-10:
            end = min(t+h, target)
            midpoint = (t+end)/2
            try:
                full = advance(step, coarse[-1], end)
                half = advance(step, coarse[-1], midpoint)
                refined = advance(step, half, end)
                error = discrepancy(full[0], refined[0])
            except FloatingPointError:
                error = math.inf
            if not math.isfinite(error) or error > tol:
                print('REJECT', t, end-t, error, flush=True)
                h = (end-t)/2
                if h < MIN_STEP:
                    raise RuntimeError('Time-step error exceeds limit at minimum step')
                continue
            if fine[-1] is coarse[-1]:
                fine_half, fine_end = half, refined
            else:
                fine_half = advance(step, fine[-1], midpoint)
                fine_end = advance(step, fine_half, end)
            coarse.append(full)
            fine.extend([fine_half, fine_end])
            factor = min(1.8, max(0.8, 0.9*math.sqrt(tol/max(error, 1e-16))))
            h = min(MAX_STEP, (end-t)*factor)
            rg.atomic_pickle(checkpoint, (coarse, fine, h))
            print('ACCEPT', end, end-t, error, flush=True)
        if target == 2 and not verify(directory, coarse, fine, target):
            return False
    if not verify(directory, coarse, fine, 80):
        return False
    final = package([pair for pair in fine if abs(float(pair[0].t)%2) < 1e-10], 'verified fine, 2 s output anchors')
    if len(final['states']) != 41:
        raise RuntimeError('Expected 41 output anchors')
    final['verified'] = True
    rg.atomic_pickle(OUT/'reference_20MW_80s.pkl', final)
    return True


def main(argv):
    rg.jax.config.update('jax_enable_x64', True)
    rg.jax.config.update('jax_disable_jit', True)
    rg.qtm.QualikizTransportModel._run_qualikiz = rg.checked_run
    fixed_point_method.fixed_point_method = frozen_transport
    for index, tol in enumerate((LOCAL_TOL, LOCAL_TOL/3, LOCAL_TOL/9)):
        if generate(OUT / f'attempt_{index+1}', tol):
            print('REFERENCE_READY', OUT/'reference_20MW_80s.pkl', flush=True)
            return
    raise RuntimeError('All paired refinements failed the 1 percent audit')


if __name__ == '__main__':
    app.run(main)
