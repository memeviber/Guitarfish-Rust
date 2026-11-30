import argparse
import io
import json
import struct
import zipfile
import numpy as np


def _to_le_bytes(arr: np.ndarray, dtype_str: str) -> bytes:
    a = np.ascontiguousarray(arr, dtype=dtype_str)
    if dtype_str == "<f4" and not np.isfinite(a).all():
        raise ValueError("Non-finite weights (NaN or Inf) detected!")
    return a.tobytes()


def _quantize_clipped(arr: np.ndarray, scale: float, qmin: int, qmax: int, dtype_str: str, name: str):
    scaled = np.rint(arr.astype(np.float64) * scale)
    clipped_cnt = int(np.sum((scaled < qmin) | (scaled > qmax)))
    if clipped_cnt > 0:
        print(f"Warning: {name} had {clipped_cnt} weights clamped to [{qmin}, {qmax}] (max_abs={np.max(np.abs(arr)):.3f})")
    return np.clip(scaled, qmin, qmax).astype(dtype_str)


def _load_pth_state(path: str):
    import torch
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported .pth checkpoint structure: {path}")
    if "state_dict" in ckpt:
        sd, meta = ckpt["state_dict"], ckpt
    elif "swa_model" in ckpt:
        sd = {
            (k[7:] if k.startswith("module.") else k): v
            for k, v in ckpt["swa_model"].items()
            if k != "n_averaged"
        }
        meta = ckpt
    elif "model" in ckpt:
        sd, meta = ckpt["model"], ckpt
    else:
        sd, meta = ckpt, {}
    cleaned = {(k[7:] if k.startswith("module.") else k): v.detach().cpu().numpy() for k, v in sd.items()}
    return cleaned, meta


def _load_gm_state(path: str):
    with zipfile.ZipFile(path, "r") as zf:
        meta = json.loads(zf.read("metadata.json").decode("utf-8")) if "metadata.json" in zf.namelist() else {}
        with np.load(io.BytesIO(zf.read("weights.npz"))) as w:
            tensors = {k: w[k] for k in w.files}
    return tensors, meta


def pack_v9_int(src_path: str, out_path: str, scale_override=None):
    if src_path.endswith(".gm"):
        t, meta = _load_gm_state(src_path)
        ft = t["ft_weight"][:12288].astype(np.float32)
        ft_bias = t["ft_bias"].astype(np.float32)
        h1_bias, h1 = t["fc1_bias"].astype(np.float32), t["fc1_weight"].astype(np.float32)
        h2_bias, h2 = t["fc2_bias"].astype(np.float32), t["fc2_weight"].astype(np.float32)
        out_bias, out = t["out_biases"].astype(np.float32), t["out_weights"].astype(np.float32)
        wdl_scale = float(scale_override or meta.get("wdl_scale") or (float(t["scale"]) if "scale" in t else 400.0))
        l1 = int(meta.get("l1_size") or ft_bias.shape[0])
    else:
        t, meta = _load_pth_state(src_path)
        ft_bias = t["ft_bias"].astype(np.float32)
        l1 = int(meta.get("l1_size") or ft_bias.shape[0])
        ft = t["ft.weight"][:12288].astype(np.float32).copy()
        if "factorizer.weight" in t:
            fac = t["factorizer.weight"][:768].astype(np.float32)
            ft = (ft.reshape(16, 768, l1) + fac[None, :, :]).reshape(12288, l1)
        h1_bias, h1 = t["fc1.bias"].astype(np.float32), t["fc1.weight"].astype(np.float32)
        h2_bias, h2 = t["fc2.bias"].astype(np.float32), t["fc2.weight"].astype(np.float32)
        out_bias, out = t["out_biases"].astype(np.float32), t["out_weights"].astype(np.float32)
        wdl_scale = float(scale_override or meta.get("scale", 400.0))

    assert l1 > 0 and l1 % 16 == 0, f"L1 size must be a positive multiple of 16 (got {l1})"
    assert ft_bias.shape == (l1,) and ft.shape == (12288, l1)
    assert h1_bias.shape == (32,) and h1.shape == (32, 2 * l1)
    assert h2_bias.shape == (16,) and h2.shape == (16, 32)
    assert out_bias.shape == (8,) and out.shape == (8, 48)

    # Quantization constants matching Model::V9 in src/model.rs
    QA = 255.0
    QH1 = 64.0
    QH2 = 32.0
    max_out_w = max(float(np.max(np.abs(out))), 1e-6)
    Q_OUT = min(64.0, 127.0 / max_out_w)
    header_scale = wdl_scale / Q_OUT

    ft_bias_q = _quantize_clipped(ft_bias, QA, -32767, 32767, "<i2", "ft_bias")
    ft_q = _quantize_clipped(ft, QA, -32767, 32767, "<i2", "ft")
    h1_bias_q = _quantize_clipped(h1_bias, 127.0 * QH1, -2147483647, 2147483647, "<i4", "h1_bias")
    h1_q = _quantize_clipped(h1, QH1, -127, 127, "<i1", "h1")
    h2_bias_q = _quantize_clipped(h2_bias, 127.0 * QH2, -2147483647, 2147483647, "<i4", "h2_bias")
    h2_q = _quantize_clipped(h2, QH2, -127, 127, "<i1", "h2")
    out_bias_q = _quantize_clipped(out_bias, 127.0 * Q_OUT, -2147483647, 2147483647, "<i4", "out_bias")
    out_q = _quantize_clipped(out, Q_OUT, -127, 127, "<i1", "out")

    # Self-verify quantization accuracy against float32 reference
    rng = np.random.default_rng(0)
    fake_acc = rng.uniform(-0.3, 0.9, size=2 * l1).astype(np.float32)
    f_act = np.clip(fake_acc, 0.0, 1.0) ** 2
    f_h1 = np.clip(h1 @ f_act + h1_bias, 0.0, 1.0) ** 2
    f_h2 = np.clip(h2 @ f_h1 + h2_bias, 0.0, 1.0) ** 2
    f_cp = float((out[4] @ np.concatenate([f_h1, f_h2]) + out_bias[4]) * wdl_scale)

    i_acc = np.rint(fake_acc * QA).astype(np.int32)
    i_x = np.clip(i_acc, 0, 255).astype(np.uint32)
    i_act = ((i_x * i_x) >> 9).astype(np.int32)
    i_h1_s = (h1_bias_q + h1_q.astype(np.int32) @ i_act) >> 6
    i_h1_c = np.clip(i_h1_s, 0, 127).astype(np.uint32)
    i_h1 = ((i_h1_c * i_h1_c) // 127).astype(np.int32)
    i_h2_s = (h2_bias_q + h2_q.astype(np.int32) @ i_h1) >> 5
    i_h2_c = np.clip(i_h2_s, 0, 127).astype(np.uint32)
    i_h2 = ((i_h2_c * i_h2_c) // 127).astype(np.int32)
    i_val = int(out_bias_q[4] + out_q[4].astype(np.int32) @ np.concatenate([i_h1, i_h2]))
    i_cp = int((i_val * round(header_scale * 1024.0)) // (127 * 1024))
    print(f"Quantization check (sample, L1={l1}): float32={f_cp:+.1f} cp vs int={i_cp:+d} cp (diff={abs(f_cp - i_cp):.2f} cp)")

    header = b"GFNETV01" + struct.pack("<IIIf", 3, 12288, l1, header_scale)
    payload = b"".join([
        _to_le_bytes(ft_bias_q, "<i2"),
        _to_le_bytes(ft_q, "<i2"),
        _to_le_bytes(h1_bias_q, "<i4"),
        _to_le_bytes(h1_q, "<i1"),
        _to_le_bytes(h2_bias_q, "<i4"),
        _to_le_bytes(h2_q, "<i1"),
        _to_le_bytes(out_bias_q, "<i4"),
        _to_le_bytes(out_q, "<i1"),
    ])
    data = header + payload
    expected_size = 1144 + 24642 * l1
    assert len(data) == expected_size, f"Unexpected V9 Int size: {len(data)} vs {expected_size}"
    with open(out_path, "wb") as f:
        f.write(data)
    print(f"Packed V9-INT (L1={l1}) -> {out_path} ({len(data):,} bytes, Q_OUT={Q_OUT:.2f}, header_scale={header_scale:.4f})")


def pack_v64(src_path: str, out_path: str, scale_override=None):
    if src_path.endswith(".gm"):
        t, meta = _load_gm_state(src_path)
        ft, ft_bias = t["ft_weight"], t["ft_bias"]
        h1_bias, h1 = t["fc1_bias"], t["fc1_weight"]
        h2_bias, h2 = t["fc2_bias"], t["fc2_weight"]
        out_bias, out = t["out_bias"].reshape(1), t["out_weight"].reshape(32)
        scale = float(scale_override or meta.get("wdl_scale", 410.0))
    else:
        t, meta = _load_pth_state(src_path)
        ft, ft_bias = t["ft.weight"], t["ft_bias"]
        h1_bias, h1 = t["fc1.bias"], t["fc1.weight"]
        h2_bias, h2 = t["fc2.bias"], t["fc2.weight"]
        out_bias, out = t["out.bias"].reshape(1), t["out.weight"].reshape(32)
        scale = float(scale_override or meta.get("scale", 410.0))

    if ft.shape == (7105, 1024):
        ft = np.vstack([ft, np.zeros((1, 1024), dtype=np.float32)])

    assert ft_bias.shape == (1024,) and ft.shape == (7106, 1024)
    assert h1_bias.shape == (64,) and h1.shape == (64, 1024)
    assert h2_bias.shape == (32,) and h2.shape == (32, 128)
    assert out_bias.shape == (1,) and out.shape == (32,)

    header = b"GFNETV01" + struct.pack("<IIIf", 2, 7106, 1024, scale)
    payload = b"".join([
        _to_le_bytes(ft_bias, "<f4"),
        _to_le_bytes(ft, "<f4"),
        _to_le_bytes(h1_bias, "<f4"),
        _to_le_bytes(h1, "<f4"),
        _to_le_bytes(h2_bias, "<f4"),
        _to_le_bytes(h2, "<f4"),
        _to_le_bytes(out_bias, "<f4"),
        _to_le_bytes(out, "<f4"),
    ])
    data = header + payload
    assert len(data) == 29_389_336
    with open(out_path, "wb") as f:
        f.write(data)
    print(f"Packed V64 -> {out_path} ({len(data):,} bytes, scale={scale})")


def pack_sf12(nnue_path: str, out_path: str, scale: float = 208.0):
    with open(nnue_path, "rb") as f:
        raw = f.read()
    ver, _, desc_len = struct.unpack_from("<III", raw, 0)
    if ver != 0x7AF32F16:
        raise ValueError(f"Not an SF12 HalfKP .nnue file (version=0x{ver:08X})")
    pos = 12 + desc_len
    ft_bytes = 512 + 41024 * 256 * 2
    fc_bytes = 128 + 32 * 512 + 128 + 32 * 32 + 4 + 32
    expected_total = pos + 4 + ft_bytes + 4 + fc_bytes
    if len(raw) != expected_total:
        raise ValueError(f"Unexpected .nnue size ({len(raw)} vs expected {expected_total})")
    header = b"GFNETV01" + struct.pack("<IIIf", 1, 41024, 256, float(scale))
    data = header + raw[pos + 4 : pos + 4 + ft_bytes] + raw[pos + 8 + ft_bytes :]
    assert len(data) == 21_022_524
    with open(out_path, "wb") as f:
        f.write(data)
    print(f"Packed SF12 -> {out_path} ({len(data):,} bytes, scale={scale})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Convert and quantize NNUE weights to .gfnet (GFNETV01)")
    p.add_argument("--kind", required=True, choices=["v9", "v64", "sf12"])
    p.add_argument("--src", required=True, help="Source weights (.gm, .pth, or .nnue)")
    p.add_argument("--out", required=True, help="Output .gfnet path")
    p.add_argument("--scale", type=float, default=None, help="Optional WDL scale override")
    args = p.parse_args()

    if args.kind == "v9":
        pack_v9_int(args.src, args.out, args.scale)
    elif args.kind == "v64":
        pack_v64(args.src, args.out, args.scale)
    else:
        pack_sf12(args.src, args.out, args.scale or 208.0)