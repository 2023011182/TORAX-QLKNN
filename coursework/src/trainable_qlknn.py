# Copyright 2026. Licensed under the Apache License, Version 2.0.
"""Explicit trainable QLKNN weights and minimal TORAX 2.0 integration."""
from __future__ import annotations
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import pickle
import shutil
os.environ.setdefault('JAX_ENABLE_X64', 'true')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('JAX_COMPILATION_CACHE_DIR', str(ROOT/'.cache/jax'))
NETWORK_NAMES = ('net_itgleading', 'net_itgqediv', 'net_itgpfediv', 'net_temleading', 'net_temqidiv', 'net_tempfediv', 'net_etgleading', 'net_gamma_max')
OUTPUT_NAMES = ('qi_itg', 'qe_itg', 'pfe_itg', 'qe_tem', 'qi_tem', 'pfe_tem', 'qe_etg', 'gamma_max')
FEATURE_NAMES = ('Zeff', 'Ati', 'Ate', 'An', 'q', 'smag', 'x', 'Ti_Te', 'logNustar')


def install_torax_patch():
    """Patch only explicit weight threading, preserving original physics."""
    spec = importlib.util.find_spec('torax')
    base = Path(next(iter(spec.submodule_search_locations)))
    files = {
        base / '_src/transport_model/qlknn_10d.py': [
            ('      inputs: jax.Array,\n  ) -> jax.Array:',
             '      inputs: jax.Array,\n      params=None,\n  ) -> jax.Array:'),
            ('outputs = self._model.apply(self._params, inputs)',
             'outputs = self._model.apply(self._params if params is None else params, inputs)'),
            ('      inputs: jax.Array,\n  ) -> base_qlknn_model.ModelOutput:',
             '      inputs: jax.Array,\n      params=None,\n  ) -> base_qlknn_model.ModelOutput:'),
        ],
        base / '_src/transport_model/qlknn_transport_model.py': [
            ('  output_mode_contributions: bool = jax.tree.static()',
             '  output_mode_contributions: bool = jax.tree.static()\n  nn_params: object = None  # coursework explicit trainable parameter tree'),
            ('    model_output = model.predict(feature_scan)',
             '    model_output = (model.predict(feature_scan) if transport.nn_params is None\n                    else model.predict(feature_scan, params=transport.nn_params))'),
        ],
    }
    for name in NETWORK_NAMES:
        files[base / '_src/transport_model/qlknn_10d.py'].append((
            f'self.{name}(inputs)',
            f'self.{name}(inputs, None if params is None else params[\'{name}\'])'))
    for path, edits in files.items():
        source = path.read_text()
        if 'coursework explicit trainable' in source or ('params=None,' in source and path.name == 'qlknn_10d.py'):
            continue
        backup = ROOT / 'vendor/torax_original' / path.name
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            shutil.copyfile(path, backup)
        for old, new in edits:
            if source.count(old) != 1:
                raise RuntimeError(f'Expected one occurrence in {path}: {old[:60]!r}')
            source = source.replace(old, new, 1)
        path.write_text(source)
        (ROOT / 'vendor' / (path.name + '.patched')).write_text(source)
    return str(base)


TORAX_PATH = install_torax_patch()
import jax
import jax.numpy as jnp
import numpy as np
from torax._src.config import build_runtime_params
from torax._src.transport_model import qlknn_transport_model


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class TrainProvider(build_runtime_params.RuntimeParamsProvider):
    """Keep weights among dynamic JAX leaves, never static model state."""
    nn_params: object

    def __call__(self, t):
        runtime = super().__call__(t)
        components = dict(runtime.transport.core_transport_model_params)
        count = 0
        for key, value in components.items():
            if isinstance(value, qlknn_transport_model.RuntimeParams):
                components[key] = dataclasses.replace(value, nn_params=self.nn_params)
                count += 1
        if count != 1:
            raise ValueError(f'Expected exactly one QLKNN component, got {count}')
        return dataclasses.replace(runtime, transport=dataclasses.replace(
            runtime.transport, core_transport_model_params=components))


def provider_with_params(base_provider, params):
    """Share original physical config and inject dynamic weights."""
    fields = {f.name: getattr(base_provider, f.name)
              for f in dataclasses.fields(build_runtime_params.RuntimeParamsProvider)}
    return TrainProvider(**fields, nn_params=params)


def load_model(weights_dir):
    """Load original normalization and all eight float64 parameter trees."""
    model = qlknn_transport_model.get_model(str(weights_dir), 'qlknn10D')
    params = {name: jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float64),
                               getattr(model, name)._params)
              for name in NETWORK_NAMES}
    return model, params


def predict(params, inputs, model):
    """Return eight reconstructed physical outputs, shape (N, 8)."""
    out = model.predict(jnp.asarray(inputs, dtype=jnp.float64), params=params)
    return jnp.concatenate([out[name] for name in OUTPUT_NAMES], axis=-1)


def save_params(path, params):
    """Save numeric parameters without model code or credentials."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = jax.tree.map(lambda x: np.asarray(jax.device_get(x)), params)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        pickle.dump(arrays, stream, protocol=5)
    temporary.replace(path)


def load_params(path):
    """Read a trusted cloud checkpoint into JAX arrays."""
    with Path(path).open('rb') as stream:
        arrays = pickle.load(stream)
    return jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.float64), arrays)


def parameter_counts(params):
    """Count trainable parameters per network and in total."""
    counts = {name: sum(x.size for x in jax.tree.leaves(tree)) for name, tree in params.items()}
    counts['total'] = sum(counts.values())
    return counts


def point_loss(params, x, y, mask, scales, model):
    """Training-scale normalized physical-output MSE."""
    safe_y = jnp.where(mask, y, 0.0)
    error = (predict(params, x, model) - safe_y) / jnp.maximum(scales, 1e-12)
    per_output = jnp.sum(jnp.where(mask, error * error, 0.0), axis=0) / jnp.maximum(jnp.sum(mask, axis=0), 1)
    return jnp.mean(per_output[:7]), per_output[7]


def self_check(weights_dir):
    """Verify forward reproduction and every network's auxiliary gradient."""
    model, params = load_model(weights_dir)
    rng = np.random.default_rng(20261210)
    lower = np.array([1., 2., 2., -1., 1., 0., .2, .5, -4.])
    upper = np.array([2.5, 12., 12., 5., 5., 3., .8, 2., -.5])
    x = jnp.asarray(rng.uniform(lower, upper, (256, 9)))
    expected = jnp.concatenate([model.predict(x)[k] for k in OUTPUT_NAMES], axis=1)
    actual = predict(params, x, model)
    target = jax.lax.stop_gradient(actual * 1.01 + .001)
    scales = jnp.maximum(jnp.std(target, axis=0), .01)
    loss = lambda p: sum(point_loss(p, x, target, jnp.ones_like(target, dtype=bool), scales, model))
    val, grads = jax.jit(jax.value_and_grad(loss))(params)
    gradnorm = {name: float(jnp.sqrt(sum(jnp.sum(g*g) for g in jax.tree.leaves(tree))))
                for name, tree in grads.items()}
    report = {'forward_max_abs': float(jnp.max(jnp.abs(actual-expected))),
              'check_loss': float(val), 'gradient_norm': gradnorm,
              'parameter_counts': parameter_counts(params),
              'devices': [str(d) for d in jax.devices()],
              'note': 'Artificial labels only for derivative verification, never training data.'}
    if report['forward_max_abs'] > 1e-12 or not all(np.isfinite(v) and v > 0 for v in gradnorm.values()):
        raise RuntimeError(report)
    (ROOT / 'results/trainable_interface_check.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == '__main__':
    from absl import app
    def main(argv):
        self_check(argv[1])
    app.run(main)


def export_params_json(destination, params, source_dir):
    """Write a native TORAX-compatible JSON weight bundle for equality checks."""
    mapping = dict(zip(NETWORK_NAMES, (
        'efiitg_gb.json','efeitg_gb_div_efiitg_gb.json','pfeitg_gb_div_efiitg_gb.json',
        'efetem_gb.json','efitem_gb_div_efetem_gb.json','pfetem_gb_div_efetem_gb.json',
        'efeetg_gb.json','gam_leq_gb.json')))
    destination = Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    for name,filename in mapping.items():
        config = json.loads((Path(source_dir)/filename).read_text())
        for layer,fields in params[name]['params'].items():
            i = int(layer.split('_')[-1])+1
            config[f'layer{i}/weights/Variable:0'] = np.asarray(fields['kernel']).tolist()
            config[f'layer{i}/biases/Variable:0'] = np.asarray(fields['bias']).tolist()
        (destination/filename).write_text(json.dumps(config))
