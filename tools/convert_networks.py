#!/usr/bin/env python3
"""Export Stockfish-12 HalfKP or Guitarfish .gm weights to GFNETV01.

This is a one-time offline conversion, not part of UCI startup. Network data
is not used for arbitrary code execution. It validates every required tensor.
"""
import argparse
import io
import json
import struct
import zipfile
from pathlib import Path

import numpy as np

MAGIC = b'GFNETV01'
VERSION = 1
HEADER = '<8sIII f'  # magic, kind, number of features, accumulator width, scale
NET_SIZES = {1: (41024, 256), 2: (7106, 1024), 3: (12288, 512)}


def write_header(out, kind, features, width, scale):
    out.write(struct.pack(HEADER, MAGIC, kind, features, width, float(scale)))


def add_array(out, array, dtype, shape, name):
    arr = np.asarray(array)
    if tuple(arr.shape) != tuple(shape):
        raise ValueError(f'{name}: expected {shape}, got {arr.shape}')
    if not np.isfinite(arr).all():
        raise ValueError(f'{name}: NaN or Inf present')
    result = arr.astype(np.dtype(dtype), copy=False)
    out.write(result.tobytes(order='C'))


def sf12(src, dest):
    data = Path(src).read_bytes()
    if not (21_022_520 <= len(data) <= 21_026_616):
        raise ValueError('Unexpected SF12 file size')
    offset = 0
    def u32():
        nonlocal offset
        if offset + 4 > len(data):
            raise ValueError('Truncated header')
        x = struct.unpack_from('<I', data, offset)[0]
        offset += 4
        return x
    def read(n):
        nonlocal offset
        end = offset + n
        if end > len(data):
            raise ValueError('Truncated weights')
        x = data[offset:end]
        offset = end
        return x

    if (u32(), u32()) != (0x7AF32F16, 0x3E5AA6EE):
        raise ValueError('Not SF12 HalfKP')
    desc = read(u32())
    if b'HalfKP(Friend)[41024->256x2]' not in desc:
        raise ValueError('Not an expected SF12 HalfKP net')
    if u32() != 0x5D69D7B8:
        raise ValueError('Wrong feature hash')
    ft_bias = read(256 * 2)
    ft_w = read(41024 * 256 * 2)
    if u32() != 0x63337156:
        raise ValueError('Wrong dense hash')
    h1_b = read(32 * 4)
    h1_w = read(32 * 512)
    h2_b = read(32 * 4)
    h2_w = read(32 * 32)
    out_b = read(4)
    out_w = read(32)
    if offset != len(data):
        raise ValueError('Unexpected trailing bytes')
    with open(dest, 'wb') as f:
        write_header(f, 1, 41024, 256, 100.0/208.0)
        for item in (ft_bias, ft_w, h1_b, h1_w, h2_b, h2_w, out_b, out_w):
            f.write(item)


def gm(src, dest):
    with zipfile.ZipFile(src) as z:
        names = set(z.namelist())
        if names != {'metadata.json', 'weights.npz'}:
            raise ValueError(f'Unexpected .gm archive entries: {names}')
        meta = json.loads(z.read('metadata.json'))
        with np.load(io.BytesIO(z.read('weights.npz')), allow_pickle=False) as p:
            w = {k: p[k] for k in p.files}
    arch = meta.get('architecture', meta.get('arch'))
    if arch == 'GuitarfishV6_4_KingIn':
        kind, features, width = 2, 7106, 1024
        scale = float(meta.get('wdl_scale', 410.0))
        shapes = [
            ('ft_bias', (width,), '<f4'), ('ft_weight', (features,width), '<f4'),
            ('fc1_bias', (64,), '<f4'), ('fc1_weight', (64,1024), '<f4'),
            ('fc2_bias', (32,), '<f4'), ('fc2_weight', (32,128), '<f4'),
            ('out_bias', (1,), '<f4'), ('out_weight', (32,), '<f4')]
    elif arch == 'GuitarfishV9_Evo':
        kind, features, width = 3, 12288, 512
        if meta.get('num_features') != 12288 or meta.get('num_output_buckets') != 8:
            raise ValueError('Incompatible V9 topology')
        scale = float(meta.get('wdl_scale', 400.0))
        shapes = [
            ('ft_bias', (512,), '<f4'), ('ft_weight', (12288,512), '<f4'),
            ('fc1_bias', (32,), '<f4'), ('fc1_weight', (32,1024), '<f4'),
            ('fc2_bias', (16,), '<f4'), ('fc2_weight', (16,32), '<f4'),
            ('out_biases', (8,), '<f4'), ('out_weights', (8,48), '<f4')]
    else:
        raise ValueError(f'Unsupported .gm architecture: {arch}')
    if not 0 < scale <= 10000:
        raise ValueError('Bad scale')
    with open(dest, 'wb') as f:
        write_header(f, kind, features, width, scale)
        for name, shape, dtype in shapes:
            if name not in w:
                raise ValueError(f'Missing tensor: {name}')
            add_array(f, w[name], dtype, shape, name)
    return kind


def main():
    cli = argparse.ArgumentParser(description='Convert SF12 .nnue / GF .gm to fast, safe .gfnet')
    cli.add_argument('--input', required=True)
    cli.add_argument('--output', required=True)
    args = cli.parse_args()
    src, dest = Path(args.input), Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == '.nnue':
        sf12(src, dest)
        label = 'Stockfish12 HalfKP'
    elif src.suffix.lower() == '.gm':
        model = gm(src, dest)
        label = 'Guitarfish V6.4' if model == 2 else 'Guitarfish V9-EVO'
    else:
        cli.error('Input must be .nnue or .gm')
    print(f'{label}: {dest} ({dest.stat().st_size:,} bytes)')

if __name__ == '__main__':
    main()
