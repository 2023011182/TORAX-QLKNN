"""Independent NumPy implementation of the eight QLKNN10D heads.

Read only numeric byte payloads from the SHA-256 pinned NumPy checkpoints.
pickletools disassembles the pickle stream without invoking any pickle globals.
"""
import hashlib
import pickletools

import numpy as np

from audit_experiment import LABELS, checked, data, require

HEADS = {
    "net_itgleading": "efiitg_gb",
    "net_itgqediv": "efeitg_gb_div_efiitg_gb",
    "net_itgpfediv": "pfeitg_gb_div_efiitg_gb",
    "net_temleading": "efetem_gb",
    "net_temqidiv": "efitem_gb_div_efetem_gb",
    "net_tempfediv": "pfetem_gb_div_efetem_gb",
    "net_etgleading": "efeetg_gb",
    "net_gamma_max": "gam_leq_gb",
}
SHAPES = ((9, 128), (128, 128), (128, 128), (128, 1))
OUTPUTS = ("qi_itg", "qe_itg", "pfe_itg", "qe_tem", "qi_tem", "pfe_tem", "qe_etg", "gamma_max")


def numeric_weights(ex, snapshot):
    """This decoder deliberately supports only the archived, little-endian F64 format."""
    f = ex / snapshot["file"]
    checked(ex, f, snapshot["digest"])
    payloads, keys = [], []
    for op, arg, _ in pickletools.genops(f.read_bytes()):
        if op.name in {"BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"}:
            payloads.append(arg)
        if op.name == "SHORT_BINUNICODE" and arg.startswith("net_"):
            keys.append(arg)
    require(keys == sorted(HEADS) and len(payloads) == 64, f"Unsupported checkpoint: {f}")
    source = iter(payloads)
    h = hashlib.sha256()
    heads = {}
    for key in keys:
        layers = []
        for layer_id, (n, m) in enumerate(SHAPES):
            arrays = {}
            for name, shape in (("bias", (m,)), ("kernel", (n, m))):
                buf = next(source)
                a = np.frombuffer(buf, dtype="<f8").reshape(shape)
                require(np.isfinite(a).all(), "Nonfinite parameter")
                keystr = f"['{key}']['params']['Dense_{layer_id}']['{name}']"
                h.update(repr((keystr, "float64", shape)).encode())
                h.update(buf)
                arrays[name] = a
            layers.append((arrays["kernel"], arrays["bias"]))
        heads[key] = layers
    require(h.hexdigest() == snapshot["parameters"], f"Parameter tree digest mismatch: {f.name}")
    return heads


def predict(x, weights, configs, check_original=False):
    outputs = {}
    for key, config in configs.items():
        features = config["feature_names"]
        target, = config["target_names"]
        factor, shift = config["prescale_factor"], config["prescale_bias"]
        z = x * [factor[k] for k in features] + [shift[k] for k in features]
        for i, (kernel, bias) in enumerate(weights[key]):
            if check_original:
                for name, value in (("weights", kernel), ("biases", bias)):
                    original = config[f"layer{i+1}/{name}/Variable:0"]
                    np.testing.assert_array_equal(original, value)
            z = z @ kernel + bias
            if i < 3:
                np.tanh(z, out=z)
        outputs[key] = (z[:, 0] - shift[target]) / factor[target]
    itg = np.maximum(outputs["net_itgleading"], 0)
    tem = np.maximum(outputs["net_temleading"], 0)
    return np.column_stack([
        itg, outputs["net_itgqediv"] * itg, outputs["net_itgpfediv"] * itg,
        tem, outputs["net_temqidiv"] * tem, outputs["net_tempfediv"] * tem,
        np.maximum(outputs["net_etgleading"], 0), outputs["net_gamma_max"],
    ])


def run(root):
    ex = root / "qlk_experiments"
    locked = data(ex / "checks/locked_models.json")["paths"]
    configs = {k: data(ex / "weights/A" / (f + ".json")) for k, f in HEADS.items()}
    # Check all validation networks, including checkpoints that were not selected.
    for init in ("official", "point", "random"):
        for method in ("single", "multi"):
            for update in range(0, 121, 20):
                f = ex / "runs" / init / f"val_{method}_{update:03d}.json"
                numeric_weights(ex, data(f)["snapshot"])
    table, errors = [], []
    with np.load(root / "data/point_test.npz", allow_pickle=False) as test:
        x, y, mask, scales = (test[k] for k in ("X", "Y", "mask", "scales"))
        require(tuple(test["output_names"]) == OUTPUTS, "Wrong output order")
        for c in configs.values():
            require(c["feature_names"] == test["feature_names"].tolist(), "Feature order")
            require(c["hidden_activation"] == ["tanh"] * 3 and c["output_activation"] == "none", "Activation")
    # Inference uses weights and X only. Stored predictions serve only as a check afterwards.
    preds = {k: predict(x, numeric_weights(ex, v["snapshot"]), configs, k == "official")
             for k, v in locked.items()}
    valid = mask.astype(bool) & np.isfinite(y) & np.logical_and.reduce([np.isfinite(v) for v in preds.values()])
    with np.load(ex / "metrics/point_outputs.npz", allow_pickle=False) as baseline:
        np.testing.assert_array_equal(valid, baseline["common"])
        for key, yhat in preds.items():
            expected = baseline[key]
            np.testing.assert_allclose(yhat, expected, rtol=1e-9, atol=1e-10, err_msg=key)
            errors.append(np.max(np.abs(yhat - expected)))
            for i, channel in enumerate(OUTPUTS):
                residual = (yhat - y)[valid[:, i], i]
                rmse = float(np.sqrt(np.mean(residual**2)))
                table.append((LABELS[key], channel, len(residual), rmse, rmse / scales[i]))
    maximum = float(max(errors))
    print(f"OK  42 checkpoint parameter digests. 8 models x 4,000 samples x 8 outputs, max |delta| = {maximum:.3g}")
    return table, maximum
