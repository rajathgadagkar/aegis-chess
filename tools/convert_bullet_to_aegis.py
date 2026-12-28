#!/usr/bin/env python3
"""Convert Bullet merged-f32 checkpoint(s) (quantised.bin) into AegisChess AEGISNN4 or AEGISNN6 (.nnue).

Supports:
  1. AEGISNN4 (`--arch v4`): (kb x 768 -> H)x2 Pairwise -> 8
  2. AEGISNN6 (`--arch v6`): (kb x 768 -> H)x2 Pairwise -> L1(16|32) SCReLU -> 8 + Direct Skip + 8-Bucket PSQT
  3. SWA checkpoint averaging (`--in ckpt1.bin ckpt2.bin ...`): averages float32 weights before quantization.
  4. Exact horizontal-mirror alignment between Bullet's ChessBucketsMirrored (canonical files a-d)
     and AegisChess's king_mirror_mask (canonical files e-h) via sq -> sq ^ 7 on all 12 piece planes.
  5. Arbitrary --eval-scale output calibration without retraining.
  6. Synthetic self-tests (`--self-test`) verifying float32 vs quantized C++-exact forward passes for both v4 & v6.
"""

import argparse
import os
import struct
import numpy as np

MAGIC_V4 = b"AEGISNN4"
MAGIC_V6 = b"AEGISNN6"
BASE_INPUT_SIZE = 768
OUTPUT_BUCKETS = 8
QA = 255
QB = 64
Q_ACT = 127
Q_PSQT = 1024
SCALE = 400


def _load_f32_average(in_paths: list[str], expected_f32: int) -> np.ndarray:
    expected_bytes = expected_f32 * 4
    padded_bytes = ((expected_bytes + 63) // 64) * 64
    acc = np.zeros(expected_f32, dtype=np.float64)
    for path in in_paths:
        actual_bytes = os.path.getsize(path)
        if actual_bytes not in (expected_bytes, padded_bytes):
            raise ValueError(
                f"Size mismatch for {path}: got {actual_bytes:,} bytes, "
                f"expected {expected_bytes:,} (or 64B-padded {padded_bytes:,}) bytes "
                f"({expected_f32:,} f32 values)."
            )
        acc += np.fromfile(path, dtype="<f4", count=expected_f32).astype(np.float64)
    return (acc / len(in_paths)).astype(np.float32)


def convert_bullet_to_aegis_v4(
    in_paths: list[str],
    out_path: str,
    kb: int = 16,
    hidden: int = 1024,
    eval_scale: float = 1.0,
    clip_fast_simd: bool = True,
) -> None:
    if kb not in (4, 8, 16, 32):
        raise ValueError(f"Unsupported king buckets: {kb}")
    if hidden <= 0 or hidden % 64 != 0:
        raise ValueError(f"Hidden size must be a positive multiple of 64, got {hidden}")

    n_ft_w = kb * BASE_INPUT_SIZE * hidden
    n_ft_b = hidden
    n_out_w = OUTPUT_BUCKETS * hidden
    n_out_b = OUTPUT_BUCKETS
    expected_f32 = n_ft_w + n_ft_b + n_out_w + n_out_b

    raw = _load_f32_average(in_paths, expected_f32)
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
    swa_tag = f" [SWA x{len(in_paths)}]" if len(in_paths) > 1 else ""
    print(f"Converted{swa_tag} -> {out_path} ({out_sz:,} bytes / {out_sz / 1e6:.2f} MB)")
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


def convert_bullet_to_aegis_v6(
    in_paths: list[str],
    out_path: str,
    kb: int = 16,
    hidden: int = 1024,
    l1_size: int = 16,
    eval_scale: float = 1.0,
) -> None:
    if kb not in (4, 8, 16, 32):
        raise ValueError(f"Unsupported king buckets: {kb}")
    if hidden <= 0 or hidden % 64 != 0:
        raise ValueError(f"Hidden size must be a positive multiple of 64, got {hidden}")
    if l1_size not in (16, 32):
        raise ValueError(f"L1 size must be 16 or 32 for AEGISNN6, got {l1_size}")

    n_ft_w = kb * BASE_INPUT_SIZE * hidden
    n_ft_b = hidden
    n_psqt = kb * BASE_INPUT_SIZE * OUTPUT_BUCKETS
    n_l1_w = OUTPUT_BUCKETS * l1_size * hidden
    n_l1_b = OUTPUT_BUCKETS * l1_size
    n_l2_w = OUTPUT_BUCKETS * l1_size
    n_l2_b = OUTPUT_BUCKETS
    n_skip_w = OUTPUT_BUCKETS * hidden
    n_skip_b = OUTPUT_BUCKETS
    expected_f32 = n_ft_w + n_ft_b + n_psqt + n_l1_w + n_l1_b + n_l2_w + n_l2_b + n_skip_w + n_skip_b

    raw = _load_f32_average(in_paths, expected_f32)
    off = 0
    l0w = raw[off : off + n_ft_w].reshape(kb, 12, 64, hidden)
    off += n_ft_w
    l0b = raw[off : off + n_ft_b]
    off += n_ft_b
    psqtw = raw[off : off + n_psqt].reshape(kb, 12, 64, OUTPUT_BUCKETS)
    off += n_psqt
    l1w = raw[off : off + n_l1_w].reshape(OUTPUT_BUCKETS, l1_size, hidden)
    off += n_l1_w
    l1b = raw[off : off + n_l1_b].reshape(OUTPUT_BUCKETS, l1_size)
    off += n_l1_b
    l2w = raw[off : off + n_l2_w].reshape(OUTPUT_BUCKETS, l1_size)
    off += n_l2_w
    l2b = raw[off : off + n_l2_b]
    off += n_l2_b
    skipw = raw[off : off + n_skip_w].reshape(OUTPUT_BUCKETS, hidden)
    off += n_skip_w
    skipb = raw[off : off + n_skip_b]
    off += n_skip_b
    assert off == expected_f32

    # Horizontal-mirror alignment (Bullet canonical a-d -> Aegis canonical e-h)
    sq_perm = np.arange(64, dtype=np.int64) ^ 7
    l0w_aegis = np.ascontiguousarray(l0w[:, :, sq_perm, :]).reshape(-1)
    psqtw_aegis = np.ascontiguousarray(psqtw[:, :, sq_perm, :]).reshape(-1)

    # Quantization matching src/nnue.cpp AEGISNN6 exact forward pass:
    #   v_q   = (u0 * u1) >> 9                      (scale: Q_ACT = 127)
    #   z1[j] = l1_b + sum(v_q * l1_w)              (scale: Q_ACT * QB)
    #   h1[j] = clamp(z1[j] >> 6, 0, Q_ACT)         (scale: Q_ACT)
    #   l2    = sum(h1^2 * l2_w) / Q_ACT            (scale: Q_ACT * QB)
    #   skip  = sum(v_q * skip_w)                   (scale: Q_ACT * QB)
    #   psqt  = (psqt_us - psqt_them) * (Q_ACT*QB) / (2 * Q_PSQT)
    #           (Bullet uses psqt_stm - psqt_ntm without 0.5, so scale by 2 * Q_PSQT * eval_scale)
    #   out   = (l2 + skip + out_bias + psqt) * SCALE / (Q_ACT * QB)
    ft_w_q = np.rint(l0w_aegis * QA)
    ft_b_q = np.rint(l0b * QA)
    psqt_q = np.rint(psqtw_aegis * (2.0 * eval_scale * Q_PSQT))
    l1_w_q = np.rint(l1w * QB)
    l1_b_q = np.rint(l1b * (Q_ACT * QB))
    l2_w_q = np.rint(l2w * (eval_scale * QB))
    skip_w_q = np.rint(skipw * (eval_scale * QB))
    out_b_f = l2b + skipb
    out_b_q = np.rint(out_b_f * (eval_scale * Q_ACT * QB))

    ft_w_clip = int(np.sum((ft_w_q < -32767) | (ft_w_q > 32767)))
    psqt_clip = int(np.sum((psqt_q < -32767) | (psqt_q > 32767)))
    l1_w_clip = int(np.sum((l1_w_q < -127) | (l1_w_q > 127)))

    ft_w_i16 = np.clip(ft_w_q, -32767, 32767).astype("<i2")
    ft_b_i16 = np.clip(ft_b_q, -32767, 32767).astype("<i2")
    psqt_i16 = np.clip(psqt_q, -32767, 32767).astype("<i2")
    l1_w_i8 = np.clip(l1_w_q, -127, 127).astype("<i1")
    l1_b_i32 = np.clip(l1_b_q, -2147483647, 2147483647).astype("<i4")
    l2_w_i16 = np.clip(l2_w_q, -32767, 32767).astype("<i2")
    skip_w_i16 = np.clip(skip_w_q, -32767, 32767).astype("<i2")
    out_b_i32 = np.clip(out_b_q, -2147483647, 2147483647).astype("<i4")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(MAGIC_V6)
        f.write(struct.pack("<IIIII", kb, BASE_INPUT_SIZE, hidden, l1_size, OUTPUT_BUCKETS))
        f.write(ft_w_i16.tobytes())
        f.write(ft_b_i16.tobytes())
        f.write(psqt_i16.tobytes())
        f.write(l1_w_i8.tobytes())
        f.write(l1_b_i32.tobytes())
        f.write(l2_w_i16.tobytes())
        f.write(skip_w_i16.tobytes())
        f.write(out_b_i32.tobytes())

    out_sz = os.path.getsize(out_path)
    swa_tag = f" [SWA x{len(in_paths)}]" if len(in_paths) > 1 else ""
    print(f"Converted{swa_tag} -> {out_path} ({out_sz:,} bytes / {out_sz / 1e6:.2f} MB)")
    print(
        f"  Arch: AEGISNN6 ({kb}x{BASE_INPUT_SIZE} -> {hidden})x2 Pairwise -> L1({l1_size}) SCReLU -> "
        f"{OUTPUT_BUCKETS} + Skip + PSQT | eval_scale={eval_scale:.3f}"
    )
    print(
        f"  FT max|q|={int(np.max(np.abs(ft_w_q)))} (clip={ft_w_clip}) | "
        f"PSQT max|q|={int(np.max(np.abs(psqt_q)))} (clip={psqt_clip}) | "
        f"L1 max|q|={int(np.max(np.abs(l1_w_q)))} (clip@127={l1_w_clip})"
    )
    print(f"  Out biases (cp): {[round(float(b) * eval_scale * SCALE, 1) for b in out_b_f]}")


def run_self_test() -> None:
    rng = np.random.default_rng(42)
    kb, hidden, l1_size = 16, 1024, 16
    bucket = 4
    active_planes = rng.integers(0, 12, size=20)
    active_sqs_aegis = rng.integers(0, 64, size=20)
    active_sqs_bullet = active_sqs_aegis ^ 7
    h = hidden // 2

    # --- Test 1: AEGISNN4 ---
    l0w = rng.normal(0.0, 0.08, size=(kb, 12, 64, hidden)).astype("<f4")
    l0b = rng.normal(0.0, 0.05, size=(hidden,)).astype("<f4")
    l1w = rng.normal(0.0, 0.25, size=(OUTPUT_BUCKETS, hidden)).astype("<f4")
    l1b = rng.normal(0.0, 0.05, size=(OUTPUT_BUCKETS,)).astype("<f4")

    tmp_in = "/tmp/_bullet_selftest_v4.bin"
    tmp_out = "/tmp/_bullet_selftest_v4.nnue"
    with open(tmp_in, "wb") as f:
        for arr in (l0w, l0b, l1w, l1b):
            f.write(arr.tobytes())
    convert_bullet_to_aegis_v4([tmp_in], tmp_out, kb=kb, hidden=hidden, eval_scale=0.85)

    with open(tmp_out, "rb") as f:
        assert f.read(8) == MAGIC_V4
        assert struct.unpack("<IIII", f.read(16)) == (kb, BASE_INPUT_SIZE, hidden, OUTPUT_BUCKETS)
        ft_w = np.frombuffer(f.read(kb * BASE_INPUT_SIZE * hidden * 2), dtype="<i2").reshape(kb, 12, 64, hidden)
        ft_b = np.frombuffer(f.read(hidden * 2), dtype="<i2")
        out_w = np.frombuffer(f.read(OUTPUT_BUCKETS * hidden * 2), dtype="<i2").reshape(OUTPUT_BUCKETS, hidden)
        out_b = np.frombuffer(f.read(OUTPUT_BUCKETS * 4), dtype="<i4")

    acc_us_f, acc_th_f = l0b.copy(), l0b.copy()
    for pl, sq_b in zip(active_planes, active_sqs_bullet):
        acc_us_f += l0w[2, pl, sq_b]
        acc_th_f += l0w[3, pl, sq_b]
    pw_f = np.concatenate([
        np.clip(acc_us_f[:h], 0.0, 1.0) * np.clip(acc_us_f[h:], 0.0, 1.0),
        np.clip(acc_th_f[:h], 0.0, 1.0) * np.clip(acc_th_f[h:], 0.0, 1.0),
    ])
    cp_f32 = (float(np.dot(pw_f, l1w[bucket]) + l1b[bucket]) * 0.85) * SCALE

    acc_us_q, acc_th_q = ft_b.astype(np.int32).copy(), ft_b.astype(np.int32).copy()
    for pl, sq_a in zip(active_planes, active_sqs_aegis):
        acc_us_q += ft_w[2, pl, sq_a]
        acc_th_q += ft_w[3, pl, sq_a]
    pw_us_q = np.clip(acc_us_q[:h], 0, QA) * np.clip(acc_us_q[h:], 0, QA)
    pw_th_q = np.clip(acc_th_q[:h], 0, QA) * np.clip(acc_th_q[h:], 0, QA)
    q_sum = int(np.dot(pw_us_q.astype(np.int64), out_w[bucket, :h].astype(np.int64))) + int(
        np.dot(pw_th_q.astype(np.int64), out_w[bucket, h:].astype(np.int64))
    )
    cp_q = int(((q_sum // QA) + int(out_b[bucket])) * SCALE // (QA * QB))
    diff_v4 = abs(cp_f32 - cp_q)
    print(f"Self-test V4: float32={cp_f32:+.2f} cp vs AEGISNN4={cp_q:+d} cp (diff={diff_v4:.2f} cp)")
    assert diff_v4 < 10.0, f"V4 mismatch: {diff_v4:.2f} cp"
    os.remove(tmp_in)
    os.remove(tmp_out)

    # --- Test 2: AEGISNN6 ---
    psqtw = rng.normal(0.0, 0.06, size=(kb, 12, 64, OUTPUT_BUCKETS)).astype("<f4")
    l1w6 = rng.normal(0.0, 0.15, size=(OUTPUT_BUCKETS, l1_size, hidden)).astype("<f4")
    l1b6 = rng.normal(0.0, 0.05, size=(OUTPUT_BUCKETS, l1_size)).astype("<f4")
    l2w6 = rng.normal(0.0, 0.25, size=(OUTPUT_BUCKETS, l1_size)).astype("<f4")
    l2b6 = rng.normal(0.0, 0.04, size=(OUTPUT_BUCKETS,)).astype("<f4")
    skipw6 = rng.normal(0.0, 0.12, size=(OUTPUT_BUCKETS, hidden)).astype("<f4")
    skipb6 = rng.normal(0.0, 0.03, size=(OUTPUT_BUCKETS,)).astype("<f4")

    tmp_in6 = "/tmp/_bullet_selftest_v6.bin"
    tmp_out6 = "/tmp/_bullet_selftest_v6.nnue"
    with open(tmp_in6, "wb") as f:
        for arr in (l0w, l0b, psqtw, l1w6, l1b6, l2w6, l2b6, skipw6, skipb6):
            f.write(arr.tobytes())
    convert_bullet_to_aegis_v6([tmp_in6], tmp_out6, kb=kb, hidden=hidden, l1_size=l1_size, eval_scale=0.35)

    with open(tmp_out6, "rb") as f:
        assert f.read(8) == MAGIC_V6
        assert struct.unpack("<IIIII", f.read(20)) == (kb, BASE_INPUT_SIZE, hidden, l1_size, OUTPUT_BUCKETS)
        ft_w6 = np.frombuffer(f.read(kb * BASE_INPUT_SIZE * hidden * 2), dtype="<i2").reshape(kb, 12, 64, hidden)
        ft_b6 = np.frombuffer(f.read(hidden * 2), dtype="<i2")
        psqt_q6 = np.frombuffer(f.read(kb * BASE_INPUT_SIZE * OUTPUT_BUCKETS * 2), dtype="<i2").reshape(kb, 12, 64, OUTPUT_BUCKETS)
        l1_w6 = np.frombuffer(f.read(OUTPUT_BUCKETS * l1_size * hidden), dtype="<i1").reshape(OUTPUT_BUCKETS, l1_size, hidden)
        l1_b6 = np.frombuffer(f.read(OUTPUT_BUCKETS * l1_size * 4), dtype="<i4").reshape(OUTPUT_BUCKETS, l1_size)
        l2_w6 = np.frombuffer(f.read(OUTPUT_BUCKETS * l1_size * 2), dtype="<i2").reshape(OUTPUT_BUCKETS, l1_size)
        sk_w6 = np.frombuffer(f.read(OUTPUT_BUCKETS * hidden * 2), dtype="<i2").reshape(OUTPUT_BUCKETS, hidden)
        ob_6 = np.frombuffer(f.read(OUTPUT_BUCKETS * 4), dtype="<i4")

    # Float32 Bullet reference
    psqt_us_f = sum(psqtw[2, pl, sq_b, bucket] for pl, sq_b in zip(active_planes, active_sqs_bullet))
    psqt_th_f = sum(psqtw[3, pl, sq_b, bucket] for pl, sq_b in zip(active_planes, active_sqs_bullet))
    z1_f = l1b6[bucket] + l1w6[bucket] @ pw_f
    h1_f = np.clip(z1_f, 0.0, 1.0) ** 2
    out_f = float(np.dot(h1_f, l2w6[bucket]) + l2b6[bucket] + np.dot(pw_f, skipw6[bucket]) + skipb6[bucket] + (psqt_us_f - psqt_th_f))
    cp_f32_v6 = out_f * 0.35 * SCALE

    # Quantized C++ exact formula
    v_q = np.concatenate([(pw_us_q >> 9), (pw_th_q >> 9)]).astype(np.int64)
    z1_q = l1_b6[bucket].astype(np.int64) + (l1_w6[bucket].astype(np.int64) @ v_q)
    h1_q = np.clip(z1_q >> 6, 0, Q_ACT)
    l2_sum = int(np.dot(h1_q * h1_q, l2_w6[bucket].astype(np.int64)))
    skip_sum = int(np.dot(v_q, sk_w6[bucket].astype(np.int64)))
    psqt_us_q = sum(int(psqt_q6[2, pl, sq_a, bucket]) for pl, sq_a in zip(active_planes, active_sqs_aegis))
    psqt_th_q = sum(int(psqt_q6[3, pl, sq_a, bucket]) for pl, sq_a in zip(active_planes, active_sqs_aegis))
    psqt_scaled = int(((psqt_us_q - psqt_th_q) * (Q_ACT * QB)) / (2 * Q_PSQT))
    total_q = int(l2_sum / Q_ACT) + skip_sum + int(ob_6[bucket]) + psqt_scaled
    cp_q_v6 = int(total_q * SCALE / (Q_ACT * QB))

    diff_v6 = abs(cp_f32_v6 - cp_q_v6)
    print(f"Self-test V6: float32={cp_f32_v6:+.2f} cp vs AEGISNN6={cp_q_v6:+d} cp (diff={diff_v6:.2f} cp)")
    assert diff_v6 < 10.0, f"V6 mismatch: {diff_v6:.2f} cp"
    os.remove(tmp_in6)
    os.remove(tmp_out6)
    print("All self-tests PASSED!")


def main() -> None:
    p = argparse.ArgumentParser(description="Convert Bullet merged-f32 quantised.bin(s) to AegisChess .nnue")
    p.add_argument("--in", dest="in_paths", nargs="+", help="Input Bullet quantised.bin file(s); multiple files are SWA-averaged")
    p.add_argument("--out", dest="out_path", help="Output AegisChess .nnue file")
    p.add_argument("--arch", choices=["v4", "v6"], default="v4", help="Target architecture: v4 (AEGISNN4) or v6 (AEGISNN6)")
    p.add_argument("--kb", type=int, default=16, help="King buckets (default: 16)")
    p.add_argument("--hidden", type=int, default=1024, help="Feature transformer width (default: 1024)")
    p.add_argument("--l1", type=int, default=16, help="L1 hidden width for v6 (16 or 32, default: 16)")
    p.add_argument("--eval-scale", type=float, default=1.0, help="Output scale multiplier (default: 1.0)")
    p.add_argument("--no-clip-fast-simd", action="store_true", help="Allow |out_weight| > 127 in v4")
    p.add_argument("--self-test", action="store_true", help="Run roundtrip numerical equivalence tests for v4 and v6")
    args = p.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.in_paths or not args.out_path:
        p.error("--in and --out are required unless --self-test is set")

    if args.arch == "v6":
        convert_bullet_to_aegis_v6(
            in_paths=args.in_paths,
            out_path=args.out_path,
            kb=args.kb,
            hidden=args.hidden,
            l1_size=args.l1,
            eval_scale=args.eval_scale,
        )
    else:
        convert_bullet_to_aegis_v4(
            in_paths=args.in_paths,
            out_path=args.out_path,
            kb=args.kb,
            hidden=args.hidden,
            eval_scale=args.eval_scale,
            clip_fast_simd=not args.no_clip_fast_simd,
        )


if __name__ == "__main__":
    main()
