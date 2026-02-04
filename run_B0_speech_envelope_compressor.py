import os, json, math, argparse
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

EPS = 1e-12

# -------------------------
# Same model as Stage A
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
# Feature: log-mel power (as in eval)
# -------------------------
def logmel_power(y, sr, n_fft, hop, win, n_mels, fmin, fmax):
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop, win_length=win,
        window="hann", center=True, power=2.0, n_mels=n_mels,
        fmin=fmin, fmax=fmax
    )
    return np.log(S + 1e-8).astype(np.float32)  # (mels, T)

def read_mono(path, target_sr):
    y, sr = sf.read(path, always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr, res_type="soxr_hq").astype(np.float32)
    return y

# -------------------------
# Compressor curve + smoothing
# -------------------------
def soft_knee_gain_db(level_db, thr_db=-20.0, ratio=4.0, knee_db=6.0):
    """
    level_db: array (T,)
    returns gain_db <= 0
    Standard soft-knee approximation.
    """
    x = level_db
    t = thr_db
    k = max(1e-6, knee_db)

    g = np.zeros_like(x, dtype=np.float32)

    # regions
    below = x <= (t - k/2)
    above = x >= (t + k/2)
    mid = (~below) & (~above)

    # below: no compression
    g[below] = 0.0

    # above: linear compression
    # out = t + (x - t)/ratio; gain = out - x
    g[above] = (t + (x[above] - t) / ratio) - x[above]

    # knee: quadratic transition
    # from Giannoulis et al. style soft knee
    # gain = (1/ratio - 1) * (x - t + k/2)^2 / (2k)
    g[mid] = (1.0/ratio - 1.0) * ((x[mid] - t + k/2)**2) / (2*k)

    return g

def ar_smooth_db(gain_db, frame_rate, attack_ms=5.0, release_ms=80.0):
    a = math.exp(-1.0 / max(1.0, (attack_ms/1000.0) * frame_rate))
    r = math.exp(-1.0 / max(1.0, (release_ms/1000.0) * frame_rate))
    y = np.empty_like(gain_db, dtype=np.float32)
    y[0] = gain_db[0]
    for t in range(1, len(gain_db)):
        prev = y[t-1]
        cur = gain_db[t]
        # for gain (negative), "more reduction" is smaller number
        # if cur < prev => increasing compression => attack
        coeff = a if (cur < prev) else r
        y[t] = coeff * prev + (1.0 - coeff) * cur
    return y

# -------------------------
# Apply time-varying gain (OLA)
# -------------------------
def apply_frame_gain(x, gain_lin, hop, win_len):
    """
    x: (N,)
    gain_lin: (T,) where T = 1 + floor((N - win_len)/hop) (approx if centered)
    We'll do an STFT-like framing with Hann window and overlap-add.
    """
    w = np.hanning(win_len).astype(np.float32)
    N = len(x)
    # frame count for left-aligned framing
    T = 1 + max(0, (N - win_len) // hop)
    if len(gain_lin) != T:
        # crop or pad gains to match
        if len(gain_lin) > T:
            gain_lin = gain_lin[:T]
        else:
            gain_lin = np.pad(gain_lin, (0, T - len(gain_lin)), mode="edge")

    y = np.zeros(N, dtype=np.float32)
    ws = np.zeros(N, dtype=np.float32)

    for t in range(T):
        i = t * hop
        frame = x[i:i+win_len]
        if len(frame) < win_len:
            frame = np.pad(frame, (0, win_len - len(frame)))
        frame = frame * w * gain_lin[t]
        y[i:i+win_len] += frame[:max(0, min(win_len, N - i))]
        ws[i:i+win_len] += w[:max(0, min(win_len, N - i))]**2

    y = y / (ws + 1e-8)
    return y

# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True, help="Stage-A best.pt or last.pt")
    ap.add_argument("--in_wav", type=str, required=True, help="Input mixture wav")
    ap.add_argument("--out_wav", type=str, required=True)
    ap.add_argument("--plot_png", type=str, default="b0_debug.png")

    # compressor params (in dB)
    ap.add_argument("--thr_db", type=float, default=-20.0)
    ap.add_argument("--ratio", type=float, default=4.0)
    ap.add_argument("--knee_db", type=float, default=6.0)
    ap.add_argument("--makeup_db", type=float, default=0.0)

    ap.add_argument("--gain_attack_ms", type=float, default=5.0)
    ap.add_argument("--gain_release_ms", type=float, default=80.0)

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

    # load mixture
    x = read_mono(args.in_wav, sr)

    # feature
    X = logmel_power(x, sr, n_fft, hop, win, n_mels, fmin, fmax)  # (mels,T)
    Xn = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-5)
    Xt = torch.from_numpy(Xn).unsqueeze(0).to(device)  # (1,mels,T)

    # predict envelopes
    with torch.no_grad():
        pred = model(Xt).squeeze(0).cpu().numpy()  # (3,mels,T)

    # speech envelope detector: mean over mel bands
    e_s = pred[0].mean(axis=0)  # (T,)  mean log-mel envelope

    # Convert to "level dB" proxy:
    # Your envelope is log(power). We can just scale/shift. A simple proxy:
    level_db = 10.0 * (e_s / np.log(10.0))  # convert natural log power -> dB power

    # compression curve
    gain_db = soft_knee_gain_db(level_db, thr_db=args.thr_db, ratio=args.ratio, knee_db=args.knee_db)
    frame_rate = sr / hop
    gain_db_sm = ar_smooth_db(gain_db, frame_rate, attack_ms=args.gain_attack_ms, release_ms=args.gain_release_ms)
    gain_db_sm = gain_db_sm + args.makeup_db
    gain_lin = (10.0 ** (gain_db_sm / 20.0)).astype(np.float32)  # amplitude gain

    # align gain frames with waveform framing (left-aligned)
    # logmel uses center=True in librosa; this causes a half-window shift.
    # For simplicity in B0: apply gain using left-aligned framing and crop gain length accordingly.
    win_len = win
    # Compute expected number of frames for left-aligned framing
    T_ola = 1 + max(0, (len(x) - win_len) // hop)
    if len(gain_lin) > T_ola:
        gain_lin_use = gain_lin[:T_ola]
    else:
        gain_lin_use = np.pad(gain_lin, (0, T_ola - len(gain_lin)), mode="edge")

    y = apply_frame_gain(x, gain_lin_use, hop=hop, win_len=win_len)

    # write output
    os.makedirs(os.path.dirname(args.out_wav) or ".", exist_ok=True)
    sf.write(args.out_wav, y, sr)

    # debug plot
    t = np.arange(len(gain_db_sm)) / frame_rate
    plt.figure(figsize=(10, 6))
    plt.subplot(2,1,1)
    plt.plot(t, level_db, label="pred speech level (proxy dB)")
    plt.axhline(args.thr_db, linestyle="--", label="threshold")
    plt.ylabel("Level (dB proxy)")
    plt.legend()

    plt.subplot(2,1,2)
    plt.plot(t, gain_db_sm, label="gain dB (smoothed + makeup)")
    plt.ylabel("Gain (dB)")
    plt.xlabel("Time (s)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.plot_png, dpi=150)
    plt.close()

    print("Saved:", args.out_wav)
    print("Plot :", args.plot_png)
    if device.type == "cpu" and args.device == "cuda":
        print("Note: CUDA not available; ran on CPU.")

if __name__ == "__main__":
    main()
