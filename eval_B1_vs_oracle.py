import os
import argparse
import numpy as np
import soundfile as sf

EPS = 1e-12

def read_mono(path):
    y, sr = sf.read(path, always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    return y, sr

def db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), EPS))

def rms_dbfs(y):
    r = np.sqrt(np.mean(y**2) + EPS)
    return 20.0 * np.log10(r + EPS)

def peak_dbfs(y):
    p = np.max(np.abs(y)) + EPS
    return 20.0 * np.log10(p)

def crest_db(y):
    return peak_dbfs(y) - rms_dbfs(y)

def short_time_rms_db(y, sr, win_ms=50.0, hop_ms=10.0):
    win = int(round(sr * win_ms / 1000.0))
    hop = int(round(sr * hop_ms / 1000.0))
    win = max(16, win)
    hop = max(1, hop)
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)), mode="constant")

    n = 1 + (len(y) - win) // hop
    rms = np.empty(n, dtype=np.float32)
    for i in range(n):
        seg = y[i*hop : i*hop + win]
        rms[i] = np.sqrt(np.mean(seg**2) + EPS)
    rms_db = 20.0 * np.log10(rms + EPS)
    return rms_db

def dr_proxy_db(y, sr):
    """Dynamic range proxy: p95(short-RMS dB) - p10(short-RMS dB)."""
    rdb = short_time_rms_db(y, sr)
    return float(np.percentile(rdb, 95) - np.percentile(rdb, 10))

def rms_var_db2(y, sr):
    """Variance of short-time RMS in dB (proxy for loudness modulation)."""
    rdb = short_time_rms_db(y, sr)
    return float(np.var(rdb))

def try_lufs(y, sr):
    """Optional ITU-ish LUFS via pyloudnorm if installed."""
    try:
        import pyloudnorm as pyln
        meter = pyln.Meter(sr)  # ITU-R BS.1770 meter
        return float(meter.integrated_loudness(y))
    except Exception:
        return None

def fmt(x, w=8, p=2):
    if x is None:
        return "   (n/a)"
    return f"{x:>{w}.{p}f}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", type=str, required=True)
    ap.add_argument("--b1", type=str, required=True)
    ap.add_argument("--oracle_time", type=str, required=True)
    ap.add_argument("--oracle_tf", type=str, required=True)
    ap.add_argument("--win_ms", type=float, default=50.0)
    ap.add_argument("--hop_ms", type=float, default=10.0)
    args = ap.parse_args()

    files = [
        ("mix", args.mix),
        ("b1", args.b1),
        ("oracle_time", args.oracle_time),
        ("oracle_tf", args.oracle_tf),
    ]

    rows = []
    sr_ref = None
    minlen = None

    # read and align (crop all to min length, ensure same sr)
    signals = {}
    for name, path in files:
        y, sr = read_mono(path)
        if sr_ref is None:
            sr_ref = sr
        elif sr != sr_ref:
            raise ValueError(f"Sample-rate mismatch: {name} has {sr}, expected {sr_ref}. Resample first.")
        signals[name] = y
        minlen = len(y) if minlen is None else min(minlen, len(y))

    for k in signals:
        signals[k] = signals[k][:minlen]

    # compute
    for name, _ in files:
        y = signals[name]
        pk = peak_dbfs(y)
        r = rms_dbfs(y)
        cr = crest_db(y)

        # Use user-provided win/hop (override defaults inside helpers)
        # We'll temporarily re-implement short-time with args
        rdb = short_time_rms_db(y, sr_ref, win_ms=args.win_ms, hop_ms=args.hop_ms)
        drp = float(np.percentile(rdb, 95) - np.percentile(rdb, 10))
        var = float(np.var(rdb))
        lufs = try_lufs(y, sr_ref)

        rows.append((name, pk, r, cr, drp, var, lufs))

    # pretty print
    print("\n=== B1 vs Oracle Evaluation ===")
    print(f"Aligned length: {minlen} samples  |  sr = {sr_ref} Hz")
    print(f"Short-time RMS: win={args.win_ms} ms, hop={args.hop_ms} ms\n")

    header = (
        f"{'signal':<12}"
        f"{'peak(dBFS)':>12}"
        f"{'rms(dBFS)':>12}"
        f"{'crest(dB)':>10}"
        f"{'DR_p95-10(dB)':>16}"
        f"{'var_RMS(dB^2)':>16}"
        f"{'LUFS':>10}"
    )
    print(header)
    print("-" * len(header))

    for (name, pk, r, cr, drp, var, lufs) in rows:
        print(
            f"{name:<12}"
            f"{fmt(pk,12,2)}"
            f"{fmt(r,12,2)}"
            f"{fmt(cr,10,2)}"
            f"{fmt(drp,16,2)}"
            f"{fmt(var,16,2)}"
            f"{fmt(lufs,10,2)}"
        )

    # compare deltas vs mix
    mix_rms = dict((n, r) for (n, _, r, _, _, _, _) in rows)["mix"]
    mix_dr  = dict((n, drp) for (n, _, _, _, drp, _, _) in rows)["mix"]

    print("\n--- Delta vs mix (positive means larger) ---")
    for (name, pk, r, cr, drp, var, lufs) in rows:
        if name == "mix":
            continue
        print(
            f"{name:<12}"
            f"ΔRMS={r - mix_rms:+.2f} dB, "
            f"ΔDR={drp - mix_dr:+.2f} dB"
        )

    print("\nNote: LUFS prints only if `pyloudnorm` is installed. "
          "Install with: pip install pyloudnorm\n")

if __name__ == "__main__":
    main()
