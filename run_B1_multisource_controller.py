import os, math, argparse
import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn as nn

# headless-safe plotting
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPS = 1e-12

# -------------------------
# EnvelopeNet (same as before)
# -------------------------
class ConvBlock(nn.Module):
    def __init__(self, cin, cout, k=3, d=1):
        super().__init__()
        pad = (k - 1) // 2 * d
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, kernel_size=k, dilation=d, padding=pad),
            nn.GroupNorm(8 if cout >= 8 else 1, cout),
            nn.SiLU(),
        )
    def forward(self, x): return self.net(x)

class EnvelopeNet(nn.Module):
    def __init__(self, n_mels=64, hidden=192, depth=6):
        super().__init__()
        layers = [ConvBlock(n_mels, hidden, k=5, d=1)]
        dils = [1, 2, 4, 8, 16, 32][:max(1, depth-1)]
        for d in dils:
            layers.append(ConvBlock(hidden, hidden, k=3, d=d))
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Conv1d(hidden, 3 * n_mels, kernel_size=1)
        self.skip = nn.Conv1d(n_mels, 3 * n_mels, kernel_size=1)
        self.n_mels = n_mels
    def forward(self, x):
        h = self.backbone(x)
        y = self.head(h) + self.skip(x)
        B, C, T = y.shape
        return y.view(B, 3, self.n_mels, T)

# -------------------------
def read_mono(path, target_sr):
    y, sr = sf.read(path, always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr, res_type="soxr_hq").astype(np.float32)
    return y

def logmel_power(y, sr, n_fft, hop, win, n_mels, fmin, fmax):
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop, win_length=win,
        window="hann", center=True, power=2.0, n_mels=n_mels,
        fmin=fmin, fmax=fmax
    )
    return np.log(S + 1e-8).astype(np.float32)  # (mels,T)

# -------------------------
# Compressor utilities
# -------------------------
def soft_knee_gain_db(level_db, thr_db, ratio, knee_db):
    x = level_db
    t = thr_db
    k = max(1e-6, knee_db)
    g = np.zeros_like(x, dtype=np.float32)
    below = x <= (t - k/2)
    above = x >= (t + k/2)
    mid = (~below) & (~above)
    g[below] = 0.0
    g[above] = (t + (x[above] - t) / ratio) - x[above]
    g[mid] = (1.0/ratio - 1.0) * ((x[mid] - t + k/2)**2) / (2*k)
    return g  # <=0

def ar_smooth_db(gain_db, frame_rate, attack_ms, release_ms):
    a = math.exp(-1.0 / max(1.0, (attack_ms/1000.0) * frame_rate))
    r = math.exp(-1.0 / max(1.0, (release_ms/1000.0) * frame_rate))
    y = np.empty_like(gain_db, dtype=np.float32)
    y[0] = gain_db[0]
    for t in range(1, len(gain_db)):
        prev = y[t-1]; cur = gain_db[t]
        coeff = a if (cur < prev) else r
        y[t] = coeff * prev + (1.0 - coeff) * cur
    return y

def ensure_dir(p):
    if p is None: return
    os.makedirs(p, exist_ok=True)

def safe_stem(path):
    base = os.path.basename(path)
    stem = os.path.splitext(base)[0]
    return stem

# -------------------------
def make_plots(plot_dir, tag, sr, hop, pred_level_db, thr_triplet, g_db, M_mel, M_f, W):
    """
    pred_level_db: (3,T)
    g_db: (3,T)
    M_mel: (3,mels,T)
    M_f: (3,F,T)
    W: (F,T) effective TF weight
    """
    ensure_dir(plot_dir)
    T = pred_level_db.shape[1]
    t = np.arange(T) * (hop / sr)

    # ---- Plot 1: envelopes, gains, average masks ----
    plt.figure(figsize=(13, 10))

    # envelopes
    plt.subplot(3,1,1)
    plt.plot(t, pred_level_db[0], label="speech env (dB proxy)")
    plt.plot(t, pred_level_db[1], label="music env (dB proxy)")
    plt.plot(t, pred_level_db[2], label="noise env (dB proxy)")
    plt.axhline(thr_triplet[0], linestyle="--", label="thr_s", alpha=0.7)
    plt.axhline(thr_triplet[1], linestyle="--", label="thr_m", alpha=0.7)
    plt.axhline(thr_triplet[2], linestyle="--", label="thr_n", alpha=0.7)
    plt.ylabel("Level (dB)")
    plt.title("Predicted source envelopes (scalar mean over mels)")
    plt.legend(ncols=3)

    # gains
    plt.subplot(3,1,2)
    plt.plot(t, g_db[0], label="speech gain (dB)")
    plt.plot(t, g_db[1], label="music gain (dB)")
    plt.plot(t, g_db[2], label="noise gain (dB)")
    plt.ylabel("Gain (dB)")
    plt.title("Per-source gain curves (after AR smoothing)")
    plt.legend(ncols=3)

    # avg masks (freq-avg)
    plt.subplot(3,1,3)
    Mf_avg = M_f.mean(axis=1)  # (3,T)
    plt.plot(t, Mf_avg[0], label="avg speech mask")
    plt.plot(t, Mf_avg[1], label="avg music mask")
    plt.plot(t, Mf_avg[2], label="avg noise mask")
    plt.ylabel("Avg mask weight")
    plt.xlabel("Time (s)")
    plt.title("Average TF mask weights (mean over frequency bins)")
    plt.legend(ncols=3)

    p1 = os.path.join(plot_dir, f"{tag}_envelopes_gains_masks.png")
    plt.tight_layout()
    plt.savefig(p1, dpi=150)
    plt.close()

    # ---- Plot 2: Effective TF weight heatmap ----
    plt.figure(figsize=(13, 5))
    plt.imshow(W, aspect="auto", origin="lower")
    plt.colorbar(label="Effective TF gain weight (linear)")
    plt.title("Effective TF weight W(f,t) applied to |X(f,t)|")
    plt.xlabel("Time frame")
    plt.ylabel("Frequency bin")
    p2 = os.path.join(plot_dir, f"{tag}_tf_weight_heatmap.png")
    plt.tight_layout()
    plt.savefig(p2, dpi=150)
    plt.close()

    # ---- Plot 3: Mask sum sanity ----
    plt.figure(figsize=(13, 4))
    msum = M_f.sum(axis=0)  # (F,T)
    plt.plot(msum.mean(axis=0), label="mean_f sum_k M_k(f,t)")
    plt.ylim(0.95, 1.05)
    plt.title("Mask partition check: sum_k M_k(f,t) ≈ 1")
    plt.xlabel("Time frame")
    plt.ylabel("Sum")
    plt.legend()
    p3 = os.path.join(plot_dir, f"{tag}_mask_sum_check.png")
    plt.tight_layout()
    plt.savefig(p3, dpi=150)
    plt.close()

    return p1, p2, p3

# -------------------------
def oracle_upperbounds(out_wav, sr, n_fft, hop, win, s, m, n, g_lin):
    """
    Upper bound variants:
      (A) time-domain: y = g_s(t)*s + g_m(t)*m + g_n(t)*n   (gain per frame via hop)
      (B) TF oracle IRM: apply gains through ideal ratio masks on STFT magnitude
    """
    # align lengths
    L = min(len(s), len(m), len(n))
    s, m, n = s[:L], m[:L], n[:L]

    # frame gains -> sample gains (piecewise constant over hop)
    T = g_lin.shape[1]
    gS, gM, gN = g_lin[0], g_lin[1], g_lin[2]
    # expand to samples
    gs = np.repeat(gS, hop)
    gm = np.repeat(gM, hop)
    gn = np.repeat(gN, hop)
    # pad/crop to length
    def fit_len(g):
        if len(g) < L:
            g = np.pad(g, (0, L - len(g)), mode="edge")
        return g[:L]
    gs, gm, gn = fit_len(gs), fit_len(gm), fit_len(gn)

    y_time = (gs * s + gm * m + gn * n).astype(np.float32)

    # TF oracle IRM
    S = librosa.stft(s, n_fft=n_fft, hop_length=hop, win_length=win, window="hann", center=True)
    Mx = librosa.stft(m, n_fft=n_fft, hop_length=hop, win_length=win, window="hann", center=True)
    N = librosa.stft(n, n_fft=n_fft, hop_length=hop, win_length=win, window="hann", center=True)
    X = S + Mx + N

    magS = np.abs(S).astype(np.float32)
    magM = np.abs(Mx).astype(np.float32)
    magN = np.abs(N).astype(np.float32)
    magX = np.abs(X).astype(np.float32)
    phsX = np.exp(1j * np.angle(X)).astype(np.complex64)

    denom = (magS + magM + magN + EPS)
    Ms = magS / denom
    Mm = magM / denom
    Mn = magN / denom

    # match g_lin to STFT time frames
    Tstft = magX.shape[1]
    g_lin2 = g_lin
    if g_lin2.shape[1] != Tstft:
        if g_lin2.shape[1] > Tstft:
            g_lin2 = g_lin2[:, :Tstft]
        else:
            pad = Tstft - g_lin2.shape[1]
            g_lin2 = np.pad(g_lin2, ((0,0),(0,pad)), mode="edge")

    Gs = g_lin2[0][None, :]
    Gm = g_lin2[1][None, :]
    Gn = g_lin2[2][None, :]

    W = (Gs * Ms + Gm * Mm + Gn * Mn).astype(np.float32)  # (F,T)

    Y = (magX * W) * phsX
    y_tf = librosa.istft(Y, hop_length=hop, win_length=win, window="hann", center=True, length=L).astype(np.float32)

    # write
    base = os.path.splitext(out_wav)[0]
    out_time = base + "_oracle_time.wav"
    out_tf = base + "_oracle_tf.wav"
    sf.write(out_time, y_time, sr)
    sf.write(out_tf, y_tf, sr)
    return out_time, out_tf

# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--in_wav", type=str, required=True)
    ap.add_argument("--out_wav", type=str, required=True)

    ap.add_argument("--beta", type=float, default=1.0, help="softmax sharpness for masks")

    # speech compressor
    ap.add_argument("--thr_s", type=float, default=-30.0)
    ap.add_argument("--ratio_s", type=float, default=4.0)

    # music compressor (mild)
    ap.add_argument("--thr_m", type=float, default=-24.0)
    ap.add_argument("--ratio_m", type=float, default=2.0)

    # noise controller (mild)
    ap.add_argument("--thr_n", type=float, default=-35.0)
    ap.add_argument("--ratio_n", type=float, default=1.5)

    ap.add_argument("--knee_db", type=float, default=6.0)
    ap.add_argument("--atk_ms", type=float, default=5.0)
    ap.add_argument("--rel_ms", type=float, default=120.0)

    # plotting
    ap.add_argument("--plot_dir", type=str, default=None, help="If set, saves diagnostic plots here")
    ap.add_argument("--tag", type=str, default=None, help="Plot filename tag (default: stem of input wav)")

    # oracle upper bound
    ap.add_argument("--oracle_dir", type=str, default=None,
                    help="Folder containing speech.wav, music.wav, noise.wav to compute oracle upper bounds")

    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    a = ckpt["args"]
    sr = int(a["sr"])
    n_mels = int(a["n_mels"])
    n_fft = int(a["n_fft"])
    hop = int(a["hop"])
    win = int(a["win"])
    fmin = int(a["fmin"])
    fmax = int(a["fmax"])
    hidden = int(a["hidden"])
    depth = int(a["depth"])

    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")

    model = EnvelopeNet(n_mels=n_mels, hidden=hidden, depth=depth).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    x = read_mono(args.in_wav, sr)

    # STFT of mixture for resynthesis control
    X = librosa.stft(x, n_fft=n_fft, hop_length=hop, win_length=win, window="hann", center=True)
    mag = np.abs(X).astype(np.float32)
    phs = np.exp(1j * np.angle(X)).astype(np.complex64)

    # predict per-mel envelopes from mixture
    Xm = logmel_power(x, sr, n_fft, hop, win, n_mels, fmin, fmax)  # (mels,T)
    Xm_n = (Xm - Xm.mean(axis=1, keepdims=True)) / (Xm.std(axis=1, keepdims=True) + 1e-5)
    Xt = torch.from_numpy(Xm_n).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(Xt).squeeze(0).cpu().numpy()  # (3,mels,T)
    # pred is log-mel power proxy per source

    # --- soft mel masks (3,mels,T)
    beta = float(args.beta)
    ex = np.exp(beta * (pred - pred.max(axis=0, keepdims=True)))  # stabilize over sources
    M_mel = ex / (ex.sum(axis=0, keepdims=True) + EPS)

    # --- per-source scalar envelopes: mean over mel
    e = pred.mean(axis=1)  # (3,T)

    # convert to dB proxy for compressor
    level_db = 10.0 * (e / np.log(10.0))  # (3,T)
    frame_rate = sr / hop

    g_s = ar_smooth_db(soft_knee_gain_db(level_db[0], args.thr_s, args.ratio_s, args.knee_db),
                       frame_rate, args.atk_ms, args.rel_ms)
    g_m = ar_smooth_db(soft_knee_gain_db(level_db[1], args.thr_m, args.ratio_m, args.knee_db),
                       frame_rate, args.atk_ms, args.rel_ms)
    g_n = ar_smooth_db(soft_knee_gain_db(level_db[2], args.thr_n, args.ratio_n, args.knee_db),
                       frame_rate, args.atk_ms, args.rel_ms)

    g_db = np.stack([g_s, g_m, g_n], axis=0)  # (3,T)
    g_lin = (10.0 ** (g_db / 20.0)).astype(np.float32)  # amplitude gains

    # --- lift mel masks to linear-frequency masks (approx via mel basis)
    mel_basis = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax).astype(np.float32)
    B = mel_basis
    Bn = B / (B.sum(axis=0, keepdims=True) + EPS)  # normalize per frequency bin
    F = B.shape[1]
    T = M_mel.shape[2]
    M_f = np.zeros((3, F, T), dtype=np.float32)
    for k in range(3):
        M_f[k] = (Bn.T @ M_mel[k])  # (F,T)

    # ensure masks sum to 1 (small drift possible)
    Msum = M_f.sum(axis=0, keepdims=True) + EPS
    M_f = M_f / Msum

    # match STFT time frames (librosa center=True used everywhere, so T should match)
    if M_f.shape[2] != mag.shape[1]:
        Tstft = mag.shape[1]
        if M_f.shape[2] > Tstft:
            M_f = M_f[:, :, :Tstft]
            g_lin = g_lin[:, :Tstft]
            g_db = g_db[:, :Tstft]
            level_db = level_db[:, :Tstft]
        else:
            pad = Tstft - M_f.shape[2]
            M_f = np.pad(M_f, ((0,0),(0,0),(0,pad)), mode="edge")
            g_lin = np.pad(g_lin, ((0,0),(0,pad)), mode="edge")
            g_db = np.pad(g_db, ((0,0),(0,pad)), mode="edge")
            level_db = np.pad(level_db, ((0,0),(0,pad)), mode="edge")

    # Apply control in TF: Y = sum_k (g_k(t) * M_k(f,t)) * X
    G = g_lin[:, None, :]  # (3,1,T)
    W = (G * M_f).sum(axis=0)  # (F,T)
    Y = (mag * W) * phs
    y = librosa.istft(Y, hop_length=hop, win_length=win, window="hann", center=True, length=len(x)).astype(np.float32)

    os.makedirs(os.path.dirname(args.out_wav) or ".", exist_ok=True)
    sf.write(args.out_wav, y, sr)

    # metrics + plot outputs
    tag = args.tag or safe_stem(args.in_wav)
    if args.plot_dir is not None:
        p1, p2, p3 = make_plots(
            plot_dir=args.plot_dir,
            tag=tag,
            sr=sr,
            hop=hop,
            pred_level_db=level_db,
            thr_triplet=(args.thr_s, args.thr_m, args.thr_n),
            g_db=g_db,
            M_mel=M_mel,
            M_f=M_f,
            W=W,
        )
        # write metrics file
        ensure_dir(args.plot_dir)
        with open(os.path.join(args.plot_dir, f"{tag}_metrics.txt"), "w") as f:
            f.write(f"Saved out_wav: {args.out_wav}\n")
            f.write(f"Mean gain (dB): speech {g_s.mean():.2f} | music {g_m.mean():.2f} | noise {g_n.mean():.2f}\n")
            f.write(f"Mask sum mean over TF: {M_f.sum(axis=0).mean():.6f}\n")
            f.write(f"Plots:\n  {p1}\n  {p2}\n  {p3}\n")

        print("Plots saved to:", args.plot_dir)

    print("Saved:", args.out_wav)
    print("Mean gain (dB): speech %.2f | music %.2f | noise %.2f" % (g_s.mean(), g_m.mean(), g_n.mean()))

    # ---- Oracle upper bounds (if stems exist) ----
    if args.oracle_dir is not None:
        sp = os.path.join(args.oracle_dir, "speech.wav")
        mp = os.path.join(args.oracle_dir, "music.wav")
        npth = os.path.join(args.oracle_dir, "noise.wav")
        if not (os.path.exists(sp) and os.path.exists(mp) and os.path.exists(npth)):
            raise FileNotFoundError(
                f"--oracle_dir must contain speech.wav, music.wav, noise.wav. Missing one of:\n{sp}\n{mp}\n{npth}"
            )
        s = read_mono(sp, sr)
        m = read_mono(mp, sr)
        n = read_mono(npth, sr)
        out_time, out_tf = oracle_upperbounds(args.out_wav, sr, n_fft, hop, win, s, m, n, g_lin)
        print("Saved oracle upper bounds:")
        print(" ", out_time)
        print(" ", out_tf)

if __name__ == "__main__":
    main()
