"""20 MW real QuaLiKiz trajectories on paired, independently evolved grids."""
import json
import math
import pickle
from pathlib import Path

import numpy as np
from absl import app
from torax._src.solver import fixed_point_method

import reference_adaptive_transport as base

rg = base.rg
OUTPUT = rg.ROOT / 'paired20'
STARTUP = rg.ROOT / 'adaptive20/attempt_1/checkpoint.pkl'
ANCHORS = base.ANCHORS


def integration_defect(old_coarse, new_coarse, old_fine, new_fine):
    previous_coarse, current_coarse = map(base.profiles, (old_coarse, new_coarse))
    previous_fine, current_fine = map(base.profiles, (old_fine, new_fine))
    defect = (current_coarse - previous_coarse) - (current_fine - previous_fine)
    volumes = np.diff(np.asarray(new_fine.geometry.volume_face))
    return float(np.max(np.sqrt((defect**2 @ volumes) / (current_fine**2 @ volumes))))


def integrate(attempt, tolerance):
    directory = OUTPUT / f'attempt_{attempt}'
    directory.mkdir(exist_ok=True)
    cfg = rg.make_config(20, base.MAX_STEP, 1, 80)
    (directory/'configuration.json').write_text(json.dumps(cfg, indent=2))
    state, post, step = rg.prepare_simulation(rg.torax.ToraxConfig.from_dict(cfg))
    checkpoint = directory/'checkpoint.pkl'
    if checkpoint.exists() or (attempt == 1 and STARTUP.exists()):
        with (checkpoint if checkpoint.exists() else STARTUP).open('rb') as fh:
            coarse, fine, h = pickle.load(fh)
    else:
        initial = rg.jax.device_get((state, post))
        coarse, fine, h = [initial], [initial], 1e-5
    for target in ANCHORS:
        while (t := float(coarse[-1][0].t)) < target - 1e-10:
            end = min(t + h, target)
            midpoint = (t + end) / 2
            try:
                full = base.advance(step, coarse[-1], end)
                half = base.advance(step, fine[-1], midpoint)
                refined = base.advance(step, half, end)
                error = integration_defect(coarse[-1][0], full[0], fine[-1][0], refined[0])
            except FloatingPointError:
                error = math.inf
            if not math.isfinite(error) or error > tolerance:
                h = (end - t) / 2
                print('REJECT', attempt, t, end-t, error, flush=True)
                if h < base.MIN_STEP:
                    return False
                continue
            coarse.append(full)
            fine.extend((half, refined))
            factor = min(1.6, max(0.8, 0.9 * math.sqrt(tolerance / max(error, 1e-16))))
            h = min(base.MAX_STEP, (end - t) * factor)
            rg.atomic_pickle(checkpoint, (coarse, fine, h))
            print('ACCEPT', attempt, end, end-t, error, flush=True)
        if target == 2 and not base.verify(directory, coarse, fine, 2):
            return False
    if not base.verify(directory, coarse, fine, 80):
        return False
    outputs = [pair for pair in fine if abs(float(pair[0].t)/2 - round(float(pair[0].t)/2)) < 1e-10]
    times = [float(pair[0].t) for pair in outputs]
    if len(times) != 41 or not np.allclose(times, np.arange(0, 81, 2), rtol=0, atol=1e-10):
        raise RuntimeError('Incorrect final trajectory time grid')
    record = base.package(outputs, 'time-refined 2-second output anchors')
    record['verified'] = True
    record['metadata']['refinement_audit'] = str(directory/'audit_80s.json')
    rg.atomic_pickle(OUTPUT/'reference_20MW_80s.pkl', record)
    return True
