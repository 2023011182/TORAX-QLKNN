# Copyright 2026. Licensed under the Apache License, Version 2.0.
"""Matched-budget TORAX trajectory training and same-data one-step control."""
from __future__ import annotations
import argparse
import dataclasses
import json
import pickle
import time
from pathlib import Path
import trainable_qlknn as tq
import jax
import jax.numpy as jnp
import numpy as np
import optax
import torax
from torax import experimental
from torax._src.orchestration import initial_state, step_function

ROOT = Path(__file__).resolve().parents[1]


def get_profiles(state):
    """Cell-centered Ti, Te, ne in native TORAX units."""
    cp = state.core_profiles.kinetic
    return jnp.stack([cp.T_i.value, cp.T_e.value, cp.n_e.value], axis=-1)


def power_provider(base, params, power):
    """Change only prescribed electron heating, retaining absolute time."""
    updated = base.update_provider_from_mapping({
        'sources.generic_heat.P_total': experimental.TimeVaryingScalarUpdate(value=jnp.atleast_1d(power * 1e6))})
    return tq.provider_with_params(updated, params)


def advance_to(step_fn, provider, state, post, target_t, max_steps=16):
    """Integrate to a scoring time using a bounded differentiable loop."""
    def body(carry, unused):
        del unused
        state, post, steps, failed = carry
        active = (state.t < target_t - 1e-8) & ~failed
        def take_step(pair):
            s, p = pair
            return step_fn(s, p, max_dt=target_t-s.t, runtime_params_overrides=provider)
        nxt, out = jax.lax.cond(active, take_step, lambda pair: pair, (state, post))
        bad = (nxt.solver_numeric_outputs.solver_error_state != 0) | step_function.has_any_step_error(nxt,out,provider.numerics.T_min_eV,bool(provider.time_step_calculator.allow_backtracking))
        return (nxt, out, steps + active.astype(jnp.int32), failed | (active & bad)), jnp.where(active,nxt.dt,0.0)
    (state, post, steps, failed), dts = jax.lax.scan(
        body, (state, post, jnp.array(0, jnp.int32), jnp.array(False)), None, length=max_steps)
    ok = ~failed & (jnp.abs(state.t-target_t) < 1e-7)
    return state, post, steps, ok, dts


def trajectory_loss(params, window, base, step_fn, scales, volume_weight, mode):
    """Two labels per window, identical for autoregressive and reset control."""
    provider = power_provider(base, params, window['power'])
    s, p = window['states'][0], window['posts'][0]
    losses, counts, success, dt_sequences = [], [], [], []
    for i in range(2):
        if mode == 'single':
            s, p = window['states'][i], window['posts'][i]
        s, p, count, ok, dts = advance_to(step_fn, provider, s, p, window['times'][i+1])
        err = (get_profiles(s) - window['targets'][i]) / scales
        losses.append(jnp.sum(jnp.square(err) * volume_weight[:, None]) / 3)
        counts.append(count)
        success.append(ok)
        dt_sequences.append(dts)
    return jnp.mean(jnp.stack(losses)), (jnp.stack(counts), jnp.all(jnp.stack(success)), jnp.stack(dt_sequences))


def load_reference(path):
    """Read trusted reference state snapshots and verify their ordering."""
    with Path(path).open('rb') as stream:
        ref = pickle.load(stream)
    if not ref.get('complete', False) or not ref.get('verified',False):
        raise ValueError(f'Reference is not complete: {path}')
    ref['states'] = [jax.tree.map(jnp.asarray, s) for s in ref['states']]
    ref['posts'] = [jax.tree.map(jnp.asarray, p) for p in ref['posts']]
    times = np.array([float(s.t) for s in ref['states']])
    if not np.all(np.diff(times) > 0) or times[-1] < 80-1e-6:
        raise ValueError(f'Incomplete or unordered reference {path}: {times[-1]}')
    return ref


def make_windows(ref):
    """Keep neighboring reference states in the same power-case split."""
    windows = []
    times = np.asarray([float(s.t) for s in ref['states']])
    indices = [int(np.argmin(np.abs(times-t))) for t in np.arange(0.,80.+1e-8,2.)]
    if not np.allclose(times[indices],np.arange(0.,80.+1e-8,2.),rtol=0,atol=1e-7):
        raise ValueError('Reference lacks exact 2s restart anchors for 4s windows.')
    for i in range(len(indices)-2):
        selected = indices[i:i+3]
        states = tuple(ref['states'][j] for j in selected)
        posts = tuple(ref['posts'][j] for j in selected)
        windows.append({'states': states[:2], 'posts': posts[:2],
                        'times': jnp.asarray([s.t for s in states]),
                        'targets': jnp.stack([get_profiles(s) for s in states[1:]]),
                        'power': jnp.asarray(ref['power_MW'], dtype=jnp.float64)})
    return windows


def build_step(config_path):
    """Construct the shared strict-convergence physical solver."""
    cfg = json.loads(Path(config_path).read_text())
    if cfg['solver'].get('residual_tol') != cfg['solver'].get('residual_coarse_tol'):
        raise ValueError('Implicit gradients require equal tight/coarse tolerance.')
    config = torax.ToraxConfig.from_dict(cfg)
    return experimental.make_step_fn(config)


def training_scales(refs):
    """Fit normalization only on training cases, excluding imposed regions."""
    geo = refs[0]['states'][0].geometry
    rho = np.asarray(geo.rho_norm)
    mask = (rho >= .25) & (rho < .9)
    volume = np.diff(np.asarray(geo.volume_face))
    weight = volume * mask
    weight /= weight.sum()
    profile_blocks = []
    for ref in refs:
        ref_times = np.asarray([float(state.t) for state in ref['states']])
        indices = [int(np.argmin(np.abs(ref_times-t))) for t in np.arange(0.,80.001,2.)]
        block = np.stack([np.asarray(get_profiles(ref['states'][i])) for i in indices])
        profile_blocks.append(block[:,mask])
    profiles = np.concatenate(profile_blocks,axis=0)
    scales = profiles.reshape(-1, 3).std(axis=0)
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError('Invalid training profile scales.')
    return jnp.asarray(scales), jnp.asarray(weight)


def full_score(params, ref, base, step_fn, scales, weight):
    """Free-run the full validation case and compare at common physical times."""
    provider = power_provider(base, params, jnp.asarray(ref['power_MW']))
    states, posts, final_i = experimental.run_loop_jit(
        step_fn=step_fn, max_steps=240, runtime_params_overrides=provider,
        initial_state=ref['states'][0], initial_post_processed_outputs=ref['posts'][0])
    final_i = int(final_i)
    final_state = jax.tree.map(lambda a:a[final_i],states)
    final_post = jax.tree.map(lambda a:a[final_i],posts)
    sim_error = step_fn.check_for_errors(final_state,final_post)
    if sim_error.value != 0:
        return {'score':float('inf'),'completed':False,'final_t':float(final_state.t),'sim_error':sim_error.name}
    states = jax.tree.map(lambda a: a[:final_i+1], states)
    ts = np.asarray(states.t)
    flags = np.asarray(states.solver_numeric_outputs.solver_error_state)
    if ts[-1] < 80-1e-6 or np.any(flags[1:] != 0):
        return {'score': float('inf'), 'completed': False, 'final_t': float(ts[-1])}
    prediction = np.stack([np.asarray(states.core_profiles.kinetic.T_i.value),
                           np.asarray(states.core_profiles.kinetic.T_e.value),
                           np.asarray(states.core_profiles.kinetic.n_e.value)], axis=-1)
    target_times = np.arange(2.,80.001,2.)
    reference_times = np.asarray([float(s.t) for s in ref['states']])
    reference_indices = [int(np.argmin(np.abs(reference_times-t))) for t in target_times]
    if not np.allclose(reference_times[reference_indices],target_times,rtol=0,atol=1e-7):
        raise ValueError('Validation reference lacks exact scoring times.')
    target = np.stack([np.asarray(get_profiles(ref['states'][i])) for i in reference_indices])
    aligned = np.empty_like(target)
    for r in range(target.shape[1]):
        for v in range(3):
            aligned[:, r, v] = np.interp(target_times, ts, prediction[:, r, v])
    error = (aligned-target) / np.asarray(scales)
    score = float(np.mean(np.sum(error**2*np.asarray(weight)[None, :, None], axis=1)))
    return {'score': score, 'completed': bool(np.isfinite(score)), 'final_t': float(ts[-1]),
            'accepted_steps': final_i}


def gradient_check(params, window, base, step_fn, scales, weight, filename='gradient_check.json', compiled_pair=None, raise_on_failure=True):
    """Compare true two-step trajectory gradients with central differences."""
    if compiled_pair is None:
        compiled_loss = jax.jit(lambda p,w: trajectory_loss(p,w,base,step_fn,scales,weight,'C'))
        compiled = jax.jit(jax.value_and_grad(lambda p,w: trajectory_loss(p,w,base,step_fn,scales,weight,'C')[0]))
    else:
        compiled_loss, compiled = compiled_pair
    print('Compiling/evaluating two-interval trajectory gradient',flush=True)
    value, grads = compiled(params,window)
    print('Trajectory gradient evaluated; checking finite differences',flush=True)
    _, (base_counts, base_ok, base_dts) = compiled_loss(params,window)
    if not bool(base_ok):
        raise RuntimeError('Gradient-check base window failed strict convergence.')
    norms = {key: float(jnp.sqrt(sum(jnp.sum(x*x) for x in jax.tree.leaves(tree))))
             for key, tree in grads.items()}
    checks = []
    for name in ('net_itgleading', 'net_temleading', 'net_etgleading'):
        tree = grads[name]['params']
        selected = max(((float(jnp.max(jnp.abs(arr))), layer, field, arr)
                        for layer, fields in tree.items() for field, arr in fields.items()), key=lambda x:x[0])
        magnitude, layer, field, arr = selected
        if magnitude == 0:
            checks.append({'network': name, 'active': False})
            continue
        index = np.unravel_index(int(jnp.argmax(jnp.abs(arr))), arr.shape)
        automatic = float(arr[index])
        for h in (1e-3, 1e-4, 1e-5, 1e-6):
            def perturb(sign):
                copied = jax.tree.map(lambda x: x, params)
                copied[name]['params'][layer][field] = copied[name]['params'][layer][field].at[index].add(sign*h)
                return copied
            plus, (plus_counts, plus_ok, plus_dts) = compiled_loss(perturb(1),window)
            minus, (minus_counts, minus_ok, minus_dts) = compiled_loss(perturb(-1),window)
            same_steps = bool(plus_ok & minus_ok) and np.array_equal(plus_counts,base_counts) and np.array_equal(minus_counts,base_counts) and np.allclose(plus_dts,base_dts,rtol=0,atol=1e-10) and np.allclose(minus_dts,base_dts,rtol=0,atol=1e-10)
            difference = float((plus-minus)/(2*h))
            checks.append({'network': name, 'active': True, 'layer': layer, 'field': field,
                           'index': [int(i) for i in index], 'h': h, 'autodiff': automatic,
                           'finite_difference': difference,
                           'same_steps_and_converged':bool(same_steps), 'relative_error': abs(difference-automatic)/max(abs(difference),abs(automatic),1e-10)})
    report = {'loss': float(value), 'accepted_steps':np.asarray(base_counts).tolist(), 'accepted_dt_sequences':np.asarray(base_dts).tolist(), 'trajectory_gradient_norms': norms, 'directions': checks}
    if not np.isfinite(float(value)) or not all(np.isfinite(v) for v in norms.values()):
        raise RuntimeError('Nonfinite trajectory derivatives.')
    active = [name for name in ('net_itgleading','net_temleading','net_etgleading') if norms[name]>0]
    report['passed'] = bool(active) and all(any(c.get('same_steps_and_converged',False) and c.get('relative_error',1e99)<.05 for c in checks if c['network']==name) for name in active)
    (ROOT/'results'/filename).write_text(json.dumps(report, indent=2))
    if not report['passed'] and raise_on_failure:
        raise RuntimeError('Trajectory finite difference check failed; inspect report.')
    return report


def interface_check(config_path):
    """Check dynamic-parameter forward equality and synthetic-label gradients."""
    step_fn = build_step(config_path)
    base = step_fn.runtime_params_provider
    model, params = tq.load_model(ROOT/'weights/A')
    state, post = initial_state.get_initial_state_and_post_processed_outputs(step_fn)
    ordinary = jax.jit(lambda s,p: step_fn(s,p))
    first, first_post = ordinary(state,post)
    second, second_post = ordinary(first,first_post)
    dynamic = jax.jit(lambda p: step_fn(state,post,runtime_params_overrides=tq.provider_with_params(base,p)))
    explicit, unused_post = dynamic(params)
    difference = np.asarray(jnp.max(jnp.abs(get_profiles(explicit)-get_profiles(first)),axis=0))
    profile_scale = np.maximum(np.max(np.abs(np.asarray(get_profiles(first))),axis=0),1e-9)
    scaled_difference = float(np.max(difference/profile_scale))
    if scaled_difference > 1e-10:
        raise RuntimeError(f'Explicit parameter forward mismatch {scaled_difference}')
    geo = state.geometry
    rho = np.asarray(geo.rho_norm)
    mask = (rho>=.25)&(rho<.9)
    weights = np.diff(np.asarray(geo.volume_face))*mask
    weights = jnp.asarray(weights/weights.sum())
    scales = jnp.maximum(jnp.std(get_profiles(state)[mask],axis=0),1e-9)
    window = {'states':(state,first),'posts':(post,first_post),
              'times':jnp.asarray([state.t,first.t,second.t]),
              'targets':jnp.stack([get_profiles(first),get_profiles(second)])*1.01,
              'power':jnp.asarray(20.)}
    report = gradient_check(params,window,base,step_fn,scales,weights,'interface_gradient_check.json')
    report['forward_max_abs_per_variable'] = difference.tolist()
    report['forward_max_relative'] = scaled_difference
    report['note'] = 'Synthetic 1% offset labels exclusively for derivative verification, not training or evidence of accuracy.'
    (ROOT/'results/interface_gradient_check.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


def run(args):
    """Train C or reset control with reproducible, identical sample budgets."""
    step_fn = build_step(args.config)
    base = step_fn.runtime_params_provider
    model, unused_a = tq.load_model(ROOT/'weights/A')
    del unused_a
    params = tq.load_params(args.initial_checkpoint)
    original = jax.tree.map(lambda x: x, params)
    refs = [load_reference(Path(args.reference_dir)/f'ref_train_{p}.pkl') for p in (18,20,22)]
    validation = load_reference(Path(args.reference_dir)/'ref_val_19.pkl')
    scales, weight = training_scales(refs)
    windows = [window for ref in refs for window in make_windows(ref)]
    points = np.load(ROOT/'data/point_train.npz')
    x, y = points['X'], points['Y']
    mask = points['mask'] if 'mask' in points else np.isfinite(y)
    flux_scales = points['scales']
    point_validation = np.load(ROOT/'data/point_val.npz')
    validation_mask = point_validation['mask'] if 'mask' in point_validation else np.isfinite(point_validation['Y'])
    @jax.jit
    def point_validation_losses(p):
        return tq.point_loss(p,point_validation['X'],point_validation['Y'],validation_mask,flux_scales,model)
    if args.check_only:
        print(json.dumps(formal_gradient_checks(params,windows,base,step_fn,scales,weight,model,points,args.config),indent=2),flush=True)
        return
    if not (ROOT/'results/gradient_check.json').exists():
        raise RuntimeError('Run --check-only and pass gradient verification before training.')
    if not json.loads((ROOT/'results/gradient_check.json').read_text()).get('passed'):
        raise RuntimeError('Gradient verification did not pass.')
    optimizer = optax.chain(optax.clip_by_global_norm(1.), optax.adam(args.lr))
    optimizer_state = optimizer.init(params)

    def objective(p, window, px, py, pm):
        trajectory, diagnostics = trajectory_loss(p, window, base, step_fn, scales, weight, args.group)
        flux, gamma = tq.point_loss(p, px, py, pm, flux_scales, model)
        total = trajectory + args.lambda_flux*flux + args.lambda_gamma*gamma
        return total, (trajectory, flux, gamma, diagnostics)

    @jax.jit
    def update(p, state, window, px, py, pm):
        (value, auxiliary), grads = jax.value_and_grad(objective,has_aux=True)(p,window,px,py,pm)
        changes, new_state = optimizer.update(grads,state,p)
        new_params = optax.apply_updates(p,changes)
        norms = jnp.stack([jnp.sqrt(sum(jnp.sum(g*g) for g in jax.tree.leaves(grads[name])))
                           for name in tq.NETWORK_NAMES])
        return new_params, new_state, value, auxiliary, norms

    rng = np.random.default_rng(args.seed)
    # Construct the complete order before training; both groups use this seed.
    window_order = np.concatenate([rng.permutation(len(windows))
                                   for _ in range((args.updates+len(windows)-1)//len(windows))])[:args.updates]
    point_order = rng.integers(0,len(x),size=(args.updates,args.batch))
    manifest = {'window_order':window_order.tolist(), 'point_order':point_order.tolist(),
                'seed':args.seed, 'windows':len(windows), 'updates':args.updates,
                'profile_scales':np.asarray(scales).tolist(), 'volume_weights':np.asarray(weight).tolist(),
                'group':args.group, 'lr':args.lr, 'lambda_flux':args.lambda_flux,
                'lambda_gamma':args.lambda_gamma}
    (ROOT/f'results/{args.group}_training_manifest.json').write_text(json.dumps(manifest))
    logfile = ROOT/f'results/{args.group}_training.jsonl'
    start = time.perf_counter()
    best = full_score(params, validation, base, step_fn, scales, weight)
    validation_flux,validation_gamma = point_validation_losses(params)
    best.update(point_flux_loss=float(validation_flux),point_gamma_loss=float(validation_gamma))
    best_score = best['score']
    best_update = 0
    tq.save_params(ROOT/f'weights/{args.group}.pkl',params)
    with logfile.open('w',buffering=1) as log:
        record = {'update':0,'validation':best,'elapsed_s':time.perf_counter()-start}
        log.write(json.dumps(record)+'\n')
        print(json.dumps(record),flush=True)
        for update_i,(window_i,indices) in enumerate(zip(window_order,point_order),1):
            params, optimizer_state, value, aux, norms = update(
                params, optimizer_state, windows[int(window_i)],
                jnp.asarray(x[indices]),jnp.asarray(y[indices]),jnp.asarray(mask[indices]))
            trajectory, flux, gamma, diagnostics = aux
            counts, success, dts = diagnostics
            record = {'update':update_i,'window':int(window_i),'power':float(windows[int(window_i)]['power']),
                      'loss':float(value),'trajectory':float(trajectory),'flux':float(flux),'gamma':float(gamma),
                      'accepted_steps':np.asarray(counts).tolist(),'converged':bool(success), 'accepted_dt_sequences':np.asarray(dts).tolist(),
                      'gradient_norms':dict(zip(tq.NETWORK_NAMES,np.asarray(norms).tolist())),
                      'elapsed_s':time.perf_counter()-start}
            if not bool(success) or not np.isfinite(float(value)) or not np.all(np.isfinite(np.asarray(norms))):
                log.write(json.dumps(record)+'\n')
                raise RuntimeError('Failed/nonfinite training window; no failed steps silently accepted.')
            if update_i % args.validate_every == 0 or update_i == args.updates:
                validation_score = full_score(params, validation, base, step_fn, scales, weight)
                validation_flux,validation_gamma = point_validation_losses(params)
                validation_score.update(point_flux_loss=float(validation_flux),point_gamma_loss=float(validation_gamma))
                record['validation'] = validation_score
                if validation_score['score'] < best_score:
                    best_score = validation_score['score']
                    best_update = update_i
                    tq.save_params(ROOT/f'weights/{args.group}.pkl',params)
                tq.save_params(ROOT/f'weights/{args.group}_last.pkl',params)
            log.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
    differences = {name:float(jnp.sqrt(sum(jnp.sum((a-b)**2) for a,b in zip(jax.tree.leaves(params[name]),jax.tree.leaves(original[name])))))
                   for name in tq.NETWORK_NAMES}
    metadata = {**vars(args),'best_update':best_update,'best_validation_score':best_score,
                'elapsed_s':time.perf_counter()-start,'last_parameter_changes':differences,
                'parameters':tq.parameter_counts(params),'initial_checkpoint':args.initial_checkpoint}
    layer_changes = {name:{layer:float(jnp.sqrt(sum(jnp.sum((params[name]['params'][layer][field]-original[name]['params'][layer][field])**2) for field in fields))) for layer,fields in params[name]['params'].items()} for name in tq.NETWORK_NAMES}
    metadata['last_layer_changes'] = layer_changes
    selected = tq.load_params(ROOT/f'weights/{args.group}.pkl')
    metadata['selected_layer_changes'] = {name:{layer:float(jnp.sqrt(sum(jnp.sum((selected[name]['params'][layer][field]-original[name]['params'][layer][field])**2) for field in fields))) for layer,fields in selected[name]['params'].items()} for name in tq.NETWORK_NAMES}
    metadata['selected_equals_initial_B'] = best_update == 0
    (ROOT/f'weights/{args.group}.json').write_text(json.dumps(metadata,indent=2))
    if not np.isfinite(best_score):
        raise RuntimeError('No converged full validation checkpoint was obtained.')
    if not all(np.isfinite(v) and v>0 for layers in layer_changes.values() for v in layers.values()):
        raise RuntimeError('At least one complete network did not update.')
    print(json.dumps(metadata,indent=2),flush=True)


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',default=str(ROOT/'configs/baseline.json'))
    parser.add_argument('--group',choices=['C','single'],default='C')
    parser.add_argument('--reference-dir',default=str(ROOT/'data/reference'))
    parser.add_argument('--initial-checkpoint',default=str(ROOT/'weights/B.pkl'))
    parser.add_argument('--queue',action='store_true')
    parser.add_argument('--updates',type=int,default=120)
    parser.add_argument('--validate-every',type=int,default=20)
    parser.add_argument('--lr',type=float,default=1e-6)
    parser.add_argument('--lambda-flux',type=float,default=.0875)
    parser.add_argument('--lambda-gamma',type=float,default=.0125)
    parser.add_argument('--batch',type=int,default=256)
    parser.add_argument('--seed',type=int,default=20261210)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--interface-check',action='store_true')
    args = parser.parse_args(argv[1:])
    if args.queue:
        wait_and_train(args)
    elif args.interface_check:
        interface_check(args.config)
    else:
        run(args)



def native_forward_check(params, window, config_path, step_fn, base, scales):
    """Compare the same B weights through native JSON and dynamic trees."""
    destination = ROOT/'weights/B_native_check'
    tq.export_params_json(destination,params,ROOT/'weights/A')
    cfg = json.loads(Path(config_path).read_text())
    cfg['transport']['core_transport_models']['qlknn']['model_path'] = str(destination)
    native = experimental.make_step_fn(torax.ToraxConfig.from_dict(cfg))
    native_provider = native.runtime_params_provider.update_provider_from_mapping({
        'sources.generic_heat.P_total':experimental.TimeVaryingScalarUpdate(value=jnp.atleast_1d(window['power']*1e6))})
    @jax.jit
    def advance_native(s,p,target):
        return advance_to(native,native_provider,s,p,target)
    @jax.jit
    def advance_explicit(parameters,s,p,target):
        explicit_provider = power_provider(base,parameters,window['power'])
        return advance_to(step_fn,explicit_provider,s,p,target)
    ns,npst = window['states'][0],window['posts'][0]
    ds,dpst = ns,npst
    records = []
    for i in range(2):
        ns,npst,ncount,nok,ndts = advance_native(ns,npst,window['times'][i+1])
        ds,dpst,dcount,dok,ddts = advance_explicit(params,ds,dpst,window['times'][i+1])
        difference = np.asarray(get_profiles(ns)-get_profiles(ds))
        relative = np.max(np.abs(difference)/np.asarray(scales))
        same_steps = np.array_equal(ndts,ddts)
        record = {'interval':i+1,'max_abs_per_variable':np.max(np.abs(difference),axis=0).tolist(),
                  'max_scaled_difference':float(relative),'same_steps':bool(same_steps),
                  'converged':bool(nok&dok)}
        records.append(record)
        if not bool(nok&dok) or not same_steps or relative>1e-9:
            raise RuntimeError(f'B native/dynamic forward discrepancy: {record}')
    return records


def auxiliary_gradient_check(params, model, x, y, mask, scales):
    """Verify gamma-only finite differences and point-loss layer gradients."""
    gamma_loss = jax.jit(lambda p:tq.point_loss(p,x,y,mask,scales,model)[1])
    val,grad = jax.jit(jax.value_and_grad(lambda p:tq.point_loss(p,x,y,mask,scales,model)[1]))(params)
    fullgrad = jax.jit(jax.grad(lambda p:sum(tq.point_loss(p,x,y,mask,scales,model))))(params)
    layer_norms = {name:{layer:float(jnp.sqrt(sum(jnp.sum(g*g) for g in fields.values())))
                        for layer,fields in fullgrad[name]['params'].items()} for name in tq.NETWORK_NAMES}
    selected = max(((float(jnp.max(jnp.abs(arr))),layer,field,arr)
                    for layer,fields in grad['net_gamma_max']['params'].items()
                    for field,arr in fields.items()),key=lambda a:a[0])
    magnitude,layer,field,arr = selected
    index = np.unravel_index(int(jnp.argmax(jnp.abs(arr))),arr.shape)
    automatic = float(arr[index])
    records=[]
    for h in (1e-4,1e-5,1e-6):
        def perturb(sign):
            copied=jax.tree.map(lambda a:a,params)
            copied['net_gamma_max']['params'][layer][field]=copied['net_gamma_max']['params'][layer][field].at[index].add(sign*h)
            return copied
        fd=float((gamma_loss(perturb(1))-gamma_loss(perturb(-1)))/(2*h))
        records.append({'h':h,'autodiff':automatic,'finite_difference':fd,
                        'relative_error':abs(fd-automatic)/max(abs(fd),abs(automatic),1e-12)})
    passed=magnitude>0 and any(r['relative_error']<.01 for r in records)
    all_layers=all(np.isfinite(v) and v>0 for values in layer_norms.values() for v in values.values())
    return {'gamma_loss':float(val),'gamma_directions':records,'point_gradient_layer_norms':layer_norms,
            'passed':bool(passed and all_layers)}


def formal_gradient_checks(params, windows, base, step_fn, scales, weight, model, points, config_path):
    """Require active solver gradients in each instability family."""
    compiled_loss=jax.jit(lambda p,w:trajectory_loss(p,w,base,step_fn,scales,weight,'C'))
    compiled_grad=jax.jit(jax.value_and_grad(lambda p,w:trajectory_loss(p,w,base,step_fn,scales,weight,'C')[0]))
    selected_indices=np.unique(np.linspace(0,len(windows)-1,min(12,len(windows)),dtype=int))
    checks=[]
    active=set()
    for index in selected_indices:
        report=gradient_check(params,windows[int(index)],base,step_fn,scales,weight,
                              f'gradient_window_{int(index)}.json',(compiled_loss,compiled_grad),False)
        report['window_index']=int(index)
        checks.append(report)
        for key in ('net_itgleading','net_temleading','net_etgleading'):
            if report['trajectory_gradient_norms'][key]>0 and any(
                c['network']==key and c.get('same_steps_and_converged') and c.get('relative_error',1e9)<.05
                for c in report['directions']):
                active.add(key)
        if len(active)==3:
            break
    native=native_forward_check(params,windows[int(selected_indices[0])],config_path,step_fn,base,scales)
    take=np.linspace(0,len(points['X'])-1,min(1024,len(points['X'])),dtype=int)
    mask=points['mask'][take] if 'mask' in points else np.isfinite(points['Y'][take])
    auxiliary=auxiliary_gradient_check(params,model,jnp.asarray(points['X'][take]),
                                      jnp.asarray(points['Y'][take]),jnp.asarray(mask),points['scales'])
    report={'passed':len(active)==3 and auxiliary['passed'],'verified_families':sorted(active),
            'native_B_forward':native,'trajectory_windows':checks,'auxiliary':auxiliary,
            'reference':'True QuaLiKiz training trajectories, B checkpoint, no test cases.'}
    (ROOT/'results/gradient_check.json').write_text(json.dumps(report,indent=2))
    if not report['passed']:
        raise RuntimeError('Formal gradient coverage incomplete; inspect gradient_check.json.')
    return report



def wait_and_train(args):
    """Wait for sealed real data, freeze input versions, then train both groups."""
    import hashlib
    import shutil
    import subprocess
    import sys
    from datetime import datetime, timezone
    status_path=ROOT/'results/joint_queue_status.json'
    started=datetime.now(timezone.utc).isoformat()
    def digest(path):
        h=hashlib.sha256()
        with Path(path).open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):
                h.update(chunk)
        return h.hexdigest()
    def status(stage,**more):
        data={'stage':stage,'queue_started_utc':started,'updated_utc':datetime.now(timezone.utc).isoformat(),**more}
        temp=status_path.with_suffix('.tmp')
        temp.write_text(json.dumps(data,indent=2))
        temp.replace(status_path)
        print(json.dumps(data),flush=True)
    interface=ROOT/'results/interface_gradient_check.json'
    if not interface.exists() or not json.loads(interface.read_text()).get('passed'):
        raise RuntimeError('Interface gradient check must pass before queue launch.')
    names=('ref_train_18.pkl','ref_train_20.pkl','ref_train_22.pkl','ref_val_19.pkl')
    verified_cache={}
    previous_pending=None
    status('waiting_for_sealed_B_and_reference')
    while True:
        pending=[]
        marker=ROOT/'results/B_DONE.json'
        if not marker.exists():
            pending.append('B_DONE')
        else:
            done=json.loads(marker.read_text())
            if not done.get('all_candidates_completed'):
                pending.append('B_candidates')
            elif not (ROOT/'weights/B.pkl').exists() or digest(ROOT/'weights/B.pkl')!=done.get('checkpoint_sha256'):
                pending.append('B_checkpoint_hash')
        for name in names:
            path=Path(args.reference_dir)/name
            if not path.exists():
                pending.append(name)
                continue
            stamp=(path.stat().st_mtime_ns,path.stat().st_size)
            if verified_cache.get(name)==stamp:
                continue
            try:
                with path.open('rb') as stream:
                    ref=pickle.load(stream)
                ready=bool(ref.get('complete') and ref.get('verified') and float(ref['states'][-1].t)>=80-1e-7)
                del ref
            except (EOFError,pickle.UnpicklingError,OSError):
                ready=False
            if ready:
                verified_cache[name]=stamp
            else:
                pending.append(name+':incomplete_or_unverified')
        for name in ('point_train.npz','point_val.npz'):
            if not (ROOT/'data'/name).exists():
                pending.append(name)
        if not pending:
            break
        if pending!=previous_pending:
            status('waiting_for_sealed_B_and_reference',pending=pending)
            previous_pending=pending
        time.sleep(30)
    locked=ROOT/'data/reference_locked'
    locked.mkdir(parents=True,exist_ok=True)
    manifest={'B_DONE':json.loads(marker.read_text()),'references':{}}
    for name in names:
        source=Path(args.reference_dir)/name
        source_hash=digest(source)
        destination=locked/name
        shutil.copy2(source,destination)
        if digest(destination)!=source_hash or digest(source)!=source_hash:
            raise RuntimeError(f'Reference changed during locking: {name}')
        manifest['references'][name]={'source':str(source),'mtime_ns':source.stat().st_mtime_ns,
                                      'sha256':source_hash,'locked_path':str(destination)}
    locked_b=ROOT/'weights/B_locked.pkl'
    shutil.copy2(ROOT/'weights/B.pkl',locked_b)
    if digest(locked_b)!=manifest['B_DONE']['checkpoint_sha256']:
        raise RuntimeError('B checkpoint changed during locking.')
    manifest['point_train_sha256']=digest(ROOT/'data/point_train.npz')
    manifest['point_val_sha256']=digest(ROOT/'data/point_val.npz')
    locked_config=ROOT/'configs/joint_locked.json'
    shutil.copy2(args.config,locked_config)
    manifest['config_sha256']=digest(locked_config)
    manifest['source_sha256']={name:digest(ROOT/'src'/name) for name in ('trainable_qlknn.py','train_joint.py')}
    (ROOT/'results/joint_input_versions.json').write_text(json.dumps(manifest,indent=2))
    common=[sys.executable,str(ROOT/'src/train_joint.py'),'--config',str(locked_config),
            '--reference-dir',str(locked),'--initial-checkpoint',str(locked_b),
            '--updates',str(args.updates),'--validate-every',str(args.validate_every),
            '--lr',str(args.lr),'--lambda-flux',str(args.lambda_flux),
            '--lambda-gamma',str(args.lambda_gamma),'--batch',str(args.batch),'--seed',str(args.seed)]
    try:
        jobs=[('formal_gradient_check',['--check-only']),('C',['--group','C']),('single',['--group','single'])]
        for label,extra in jobs:
            if digest(ROOT/'data/point_train.npz')!=manifest['point_train_sha256']:
                raise RuntimeError('Point-training dataset changed after locking.')
            if digest(ROOT/'data/point_val.npz')!=manifest['point_val_sha256']:
                raise RuntimeError('Point validation dataset changed after locking.')
            if digest(locked_config)!=manifest['config_sha256']:
                raise RuntimeError('Locked physical config changed.')
            for name,expected in manifest['source_sha256'].items():
                if digest(ROOT/'src'/name)!=expected:
                    raise RuntimeError(f'Training source changed between paired runs: {name}')
            status('running_'+label)
            with (ROOT/f'logs/{label}.log').open('w') as log:
                result=subprocess.run(common+extra,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'{label} failed with exit {result.returncode}; inspect logs/{label}.log')
        status('completed_C_and_single',input_versions='results/joint_input_versions.json')
        (ROOT/'results/CS_DONE.json').write_text(json.dumps({'complete':True,'C_sha256':digest(ROOT/'weights/C.pkl'),
                                                          'single_sha256':digest(ROOT/'weights/single.pkl')},indent=2))
    except Exception as exc:
        status('failed',error=str(exc))
        raise


if __name__ == '__main__':
    from absl import app, flags
    app.run(main,flags_parser=lambda argv:flags.FLAGS(argv,known_only=True))
