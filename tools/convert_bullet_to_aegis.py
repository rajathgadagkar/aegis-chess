#!/usr/bin/env python3
"""Convert a Bullet merged-f32 checkpoint (quantised.bin) into AegisChess AEGISNN4 (.nnue).

Handles:
  1. Exact horizontal-mirror alignment between Bullet's ChessBucketsMirrored (canonical files a-d)
     and AegisChess's king_mirror_mask (canonical files e-h) via sq -> sq ^ 7 on all 12 piece planes.
  2. Arbitrary --eval-scale output calibration without retraining.
  3. Quantization to AEGISNN4 (QA=255, QB=64, out_weights clipped to [-127, 127] for fast SIMD).
  4. Optional synthetic self-test verifying float32 vs quantized forward-pass equivalence.
"""

import argparse
import os
import struct
import sys
import numpy as np

MAGIC_V4 = b"AEGISNN4"
BASE_INPUT_SIZE = 768
OUTPUT_BUCKETS = 8
QA = 255
QB = 64
SCALE = 400


def convert_bullet_to_aegis(
    in_path: str,
    out_path: str,
    kb: int = 16,
    hidden: int = 1024,
    eval_scale: float = 1.0,
    clip_fast_simd: bool = True,
) -> None:
    if kb not in (4, 8, 16):
        raise ValueError(f"Unsupported king buckets: {kb}")
    if hidden <= 0 or hidden % 64 != 0:
        raise ValueError(f"Hidden size must be a positive multiple of 64, got {hidden}")

    n_ft_w = kb * BASE_INPUT_SIZE * hidden
    n_ft_b = hidden
    n_out_w = OUTPUT_BUCKETS * hidden  # pairwise: (hidden/2 us + hidden/2 them) per bucket
    n_out_b = OUTPUT_BUCKETS
    expected_f32 = n_ft_w + n_ft_b + n_out_w + n_out_b
    expected_bytes = expected_f32 * 4

    actual_bytes = os.path.getsize(in_path)
    padded_bytes = ((expected_bytes + 63) // 64) * 64
    if actual_bytes not in (expected_bytes, padded_bytes):
        raise ValueError(
            f"Size mismatch for {in_path}: got {actual_bytes:,} bytes, "
            f"expected {expected_bytes:,} (or 64B-padded {padded_bytes:,}) bytes "
            f"({expected_f32:,} f32 values for kb={kb}, hidden={hidden})."
        )

    raw = np.fromfile(in_path, dtype="<f4", count=expected_f32)
    off = 0
    l0w = raw[off : off + n_ft_w].reshape(kb, 12, 64, hidden)
    off += n_ft_w
    l0b = raw[off : off + n_ft_b]
    off += n_ft_b
    l1w = raw[off : off + n_out_w].reshape(OUTPUT_BUCKETS, hidden)
    off += n_out_w
    l1b = raw[off : off + n_out_b]
    off += n_out_b
    assert off == expected_f32

    # Horizontal-mirror alignment: Bullet mirrors king files e-h -> a-d,
    # whereas AegisChess mirrors king files a-d -> e-h.
    # Permuting every piece square sq -> sq ^ 7 makes both conventions bit-exact.
    sq_perm = np.arange(64, dtype=np.int64) ^ 7
    l0w_aegis = np.ascontiguousarray(l0w[:, :, sq_perm, :]).reshape(-1)

    ft_w_q = np.rint(l0w_aegis * QA)
    ft_b_q = np.rint(l0b * QA)
    out_w_q = np.rint(l1w * eval_scale * QB)
    out_b_q = np.rint(l1b * eval_scale * QA * QB)

    ft_w_clip = int(np.sum((ft_w_q < -32767) | (ft_w_q > 32767)))
    out_lim = 127 if clip_fast_simd else 32767
    out_w_clip = int(np.sum((out_w_q < -out_lim) | (out_w_q > out_lim)))

    ft_w_i16 = np.clip(ft_w_q, -32767, 32767).astype("<i2")
    ft_b_i16 = np.clip(ft_b_q, -32767, 32767).astype("<i2")
    out_w_i16 = np.clip(out_w_q, -out_lim, out_lim).astype("<i2")
    out_b_i32 = np.clip(out_b_q, -2147483647, 2147483647).astype("<i4")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(MAGIC_V4)
        f.write(struct.pack("<IIII", kb, BASE_INPUT_SIZE, hidden, OUTPUT_BUCKETS))
        f.write(ft_w_i16.tobytes())
        f.write(ft_b_i16.tobytes())
        f.write(out_w_i16.tobytes())
        f.write(out_b_i32.tobytes())

    out_sz = os.path.getsize(out_path)
    print(f"Converted {in_path} -> {out_path} ({out_sz:,} bytes / {out_sz / 1e6:.2f} MB)")
    print(
        f"  Arch: AEGISNN4 ({kb}x{BASE_INPUT_SIZE} -> {hidden})x2 Pairwise -> {OUTPUT_BUCKETS} | "
        f"eval_scale={eval_scale:.3f}"
    )
    print(
        f"  FT weights: max|q|={int(np.max(np.abs(ft_w_q)))}, clipped={ft_w_clip} | "
        f"Out weights: max|q|={int(np.max(np.abs(out_w_q)))}, clipped@{out_lim}={out_w_clip} "
        f"(fast_simd={'ON' if int(np.max(np.abs(out_w_i16))) <= 127 else 'OFF'})"
    )
    print(f"  Out biases (cp): {[round(float(b) * eval_scale * SCALE, 1) for b in l1b]}")


def run_self_test() -> None:
    rng = np.random.default_rng(42)
    kb, hidden = 16, 1024
    l0w = rng.normal(0.0, 0.08, size=(kb, 12, 64, hidden)).astype("<f4")
    l0b = rng.normal(0.0, 0.05, size=(hidden,)).astype("<f4")
    l1w = rng.normal(0.0, 0.25, size=(OUTPUT_BUCKETS, hidden)).astype("<f4")
    l1b = rng.normal(0.0, 0.05, size=(OUTPUT_BUCKETS,)).astype("<f4")

    tmp_in = "/tmp/_bullet_selftest_raw.bin"
    tmp_out = "/tmp/_bullet_selftest_aegis.nnue"
    with open(tmp_in, "wb") as f:
        f.write(l0w.tobytes())
        f.write(l0b.tobytes())
        f.write(l1w.tobytes())
        f.write(l1b.tobytes())

    convert_bullet_to_aegis(tmp_in, tmp_out, kb=kb, hidden=hidden, eval_scale=0.85)

    # Verify float32 forward pass (Bullet convention) vs quantized AEGISNN4 forward pass (Aegis convention)
    with open(tmp_out, "rb") as f:
        assert f.read(8) == MAGIC_V4
        r_kb, r_in, r_hid, r_bkt = struct.unpack("<IIII", f.read(16))
        assert (r_kb, r_in, r_hid, r_bkt) == (kb, BASE_INPUT_SIZE, hidden, OUTPUT_BUCKETS)
        ft_w = np.frombuffer(f.read(kb * BASE_INPUT_SIZE * hidden * 2), dtype="<i2").reshape(kb, 12, 64, hidden)
        ft_b = np.frombuffer(f.read(hidden * 2), dtype="<i2")
        out_w = np.frombuffer(f.read(OUTPUT_BUCKETS * hidden * 2), dtype="<i2").reshape(OUTPUT_BUCKETS, hidden)
        out_b = np.frombuffer(f.read(OUTPUT_BUCKETS * 4), dtype="<i4")

    # Simulate a position with 20 active pieces in bucket 2
    bucket = 4
    active_planes = rng.integers(0, 12, size=20)
    active_sqs_aegis = rng.integers(0, 64, size=20)
    active_sqs_bullet = active_sqs_aegis ^ 7

    # Float32 Bullet reference
    acc_us_f = l0b.copy()
    acc_th_f = l0b.copy()
    for pl, sq_b in zip(active_planes, active_sqs_bullet):
        acc_us_f += l0w[2, pl, sq_b]
        acc_th_f += l0w[3, pl, sq_b]
    h = hidden // 2
    pw_us_f = np.clip(acc_us_f[:h], 0.0, 1.0) * np.clip(acc_us_f[h:], 0.0, 1.0)
    pw_th_f = np.clip(acc_th_f[:h], 0.0, 1.0) * np.clip(acc_th_f[h:], 0.0, 1.0)
    cp_f32 = (float(np.dot(np.concatenate([pw_us_f, pw_th_f]), l1w[bucket]) + l1b[bucket]) * 0.85) * SCALE

    # Quantized Aegis C++ exact formula
    acc_us_q = ft_b.astype(np.int32).copy()
    acc_th_q = ft_b.astype(np.int32).copy()
    for pl, sq_a in zip(active_planes, active_sqs_aegis):
        acc_us_q += ft_w[2, pl, sq_a]
        acc_th_q += ft_w[3, pl, sq_a]
    pw_us_q = np.clip(acc_us_q[:h], 0, QA) * np.clip(acc_us_q[h:], 0, QA)
    pw_th_q = np.clip(acc_th_q[:h], 0, QA) * np.clip(acc_th_q[h:], 0, QA)
    q_sum = int(np.dot(pw_us_q.astype(np.int64), out_w[bucket, :h].astype(np.int64))) + int(
        np.dot(pw_th_q.astype(np.int64), out_w[bucket, h:].astype(np.int64))
    )
    cp_q = int(((q_sum // QA) + int(out_b[bucket])) * SCALE // (QA * QB))

    diff = abs(cp_f32 - cp_q)
    print(f"Self-test: float32={cp_f32:+.2f} cp vs AEGISNN4={cp_q:+d} cp (diff={diff:.2f} cp)")
    assert diff < 10.0, f"Quantization mismatch too large: {diff:.2f} cp"
    os.remove(tmp_in)
    os.remove(tmp_out)
    print("Self-test PASSED!")


def main() -> None:
    p = argparse.ArgumentParser(description="Convert Bullet merged-f32 quantised.bin to AegisChess AEGISNN4 .nnue")
    p.add_argument("--in", dest="in_path", help="Input Bullet quantised.bin (merged float32)")
    p.add_argument("--out", dest="out_path", help="Output AegisChess .nnue file")
    p.add_argument("--kb", type=int, default=16, help="King buckets (default: 16)")
    p.add_argument("--hidden", type=int, default=1024, help="Feature transformer width (default: 1024)")
    p.add_argument("--eval-scale", type=float, default=1.0, help="Output scale multiplier (default: 1.0)")
    p.add_argument("--no-clip-fast-simd", action="store_true", help="Allow |out_weight| > 127 (disables fast int16 SIMD)")
    p.add_argument("--self-test", action="store_true", help="Run roundtrip numerical equivalence test")
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.in_path or not args.out_path:
        p.error("--in and --out are required unless --self-test is set")

    convert_bullet_to_aegis(
        in_path=args.in_path,
        out_path=args.out_path,
        kb=args.kb,
        hidden=args.hidden,
        eval_scale=args.eval_scale,
        clip_fast_simd=not args.no_clip_fast_simd,
    )


if __name__ == "__main__":
    main()
