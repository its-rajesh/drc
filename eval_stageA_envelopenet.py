import os, json, argparse
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
import librosa
import matplotlib.pyplot as plt

EPS = 1e-8

# -------------------------
# Analyzer (same as training)
# -------------------------
def logmel_power(y, sr, n_fft, hop, win, n_mels, fmin, fmax):
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop, win_length=win,
        window="hann", center=True, power=2.0, n_mels=n_mels,
        fmin=fmin, fmax=fmax
    )
    return np.log(S + EPS).astype(np.float32)  # (mels, T)

def attack_release_smooth(x, frame_rate, attack_ms=5.0, release_ms=100.0):
    a = np.exp(-1.0 / max(1.0, (attack_ms/1000.0) * frame_rate)).astype(np.float32)
    r = np.exp(-1.0 / max(1.0, (release_ms/1000.0) * frame_rate)).astype(np.float32)
    y = np.empty_like(x, dtype=np.float32)
    y[:, 0] = x[:, 0]
    for t in range(1, x.shape[1]):
        prev = y[:, t-1]
        cur = x[:, t]
        coeff = np.where(cur > prev, a, r).astype(np.float32)
        y[:, t] = coeff * prev + (1.0 - coeff) * cur
    return y

def compute_env(y, sr, n_fft, hop, win, n_mels, fmin, fmax, attack_ms, release_ms):
    L = logmel_power(y, sr, n_fft, hop, win, n_mels, fmin, fmax)
    frame_rate = sr / hop
    return attack_release_smooth(L, frame_rate, attack_ms, release_ms)

def read_mono(path, target_sr, n_samples):
    y, sr = sf.read(path, always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr, res_type="soxr_hq").astype(np.float32)
    # exact length
    if len(y) < n_samples:
        reps = int(np.ceil(n_samples / max(1, len(y))))
        y = np.tile(y, reps)[:n_samples]
    elif len(y) > n_samples:
        y = y[:n_samples]
    return y

# -------------------------
# Model (same as training)
# -------------------------
import torch.nn as nn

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
        y = self.head(h) + self.skip(x)  # (B, 3*mels, T)
        B, C, T = y.shape
        return y.view(B, 3, self.n_mels, T)

# -------------------------
# Metrics
# -------------------------
def mae(a, b):
    return float(np.mean(np.abs(a - b)))

def corrcoef_flat(a, b):
    a = a.reshape(-1)
    b = b.reshape(-1)
    a = a - a.mean()
    b = b - b.mean()
    denom = (np.sqrt((a*a).mean()) * np.sqrt((b*b).mean()) + 1e-12)
    return float((a*b).mean() / denom)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True, help="path to best.pt or last.pt")
    ap.add_argument("--split", type=str, default="test", choices=["train","val","test"])
    ap.add_argument("--device", type=str, default="cuda")

    # If you want to override analyzer settings (normally we read from ckpt args)
    ap.add_argument("--n_plot", type=int, default=5)
    ap.add_argument("--plot_dir", type=str, default="stageA_eval_plots")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    manifest = data_root / f"{args.split}_manifest.jsonl"
    if not manifest.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest}")

    ckpt = torch.load(args.ckpt, map_location="cpu")
    a = ckpt["args"]  # training args saved in checkpoint

    sr = int(a["sr"])
    seg_dur = float(a["seg_dur"])
    n_samples = int(round(sr * seg_dur))

    n_mels = int(a["n_mels"])
    n_fft  = int(a["n_fft"])
    hop    = int(a["hop"])
    win    = int(a["win"])
    fmin   = int(a["fmin"])
    fmax   = int(a["fmax"])
    attack_ms  = float(a["attack_ms"])
    release_ms = float(a["release_ms"])
    hidden = int(a["hidden"])
    depth  = int(a["depth"])

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = EnvelopeNet(n_mels=n_mels, hidden=hidden, depth=depth).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # load manifest lines
    items = []
    with open(manifest, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))

    src_names = ["speech", "music", "noise"]
    mae_sum = np.zeros(3, dtype=np.float64)
    cor_sum = np.zeros(3, dtype=np.float64)

    os.makedirs(args.plot_dir, exist_ok=True)
    plot_indices = set(np.linspace(0, len(items)-1, num=min(args.n_plot, len(items)), dtype=int).tolist())

    for i, it in enumerate(items):
        mix = read_mono(it["mix"], sr, n_samples)
        sp  = read_mono(it["speech"], sr, n_samples)
        mu  = read_mono(it["music"], sr, n_samples)
        nz  = read_mono(it["noise"], sr, n_samples)

        # input feature
        x = logmel_power(mix, sr, n_fft, hop, win, n_mels, fmin, fmax)
        x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-5)

        # gt envelopes
        y_sp = compute_env(sp, sr, n_fft, hop, win, n_mels, fmin, fmax, attack_ms, release_ms)
        y_mu = compute_env(mu, sr, n_fft, hop, win, n_mels, fmin, fmax, attack_ms, release_ms)
        y_nz = compute_env(nz, sr, n_fft, hop, win, n_mels, fmin, fmax, attack_ms, release_ms)
        y = np.stack([y_sp, y_mu, y_nz], axis=0)  # (3,mels,T)

        # predict
        xt = torch.from_numpy(x).unsqueeze(0).to(device)  # (1,mels,T)
        with torch.no_grad():
            p = model(xt).squeeze(0).cpu().numpy()  # (3,mels,T)

        for s in range(3):
            mae_sum[s] += mae(p[s], y[s])
            cor_sum[s] += corrcoef_flat(p[s], y[s])

        # optional plots (use average over mel to show time-tracks)
        if i in plot_indices:
            t_true = y.mean(axis=1)  # (3,T)
            t_pred = p.mean(axis=1)  # (3,T)
            T = t_true.shape[1]
            tt = np.arange(T) * (hop / sr)

            plt.figure(figsize=(10, 6))
            for s in range(3):
                plt.plot(tt, t_true[s], label=f"{src_names[s]} true")
                plt.plot(tt, t_pred[s], linestyle="--", label=f"{src_names[s]} pred")
            plt.xlabel("Time (s)")
            plt.ylabel("Mean log-mel envelope")
            plt.title(f"{args.split} example {i}")
            plt.legend(ncol=2, fontsize=8)
            plt.tight_layout()
            outp = Path(args.plot_dir) / f"{args.split}_ex_{i:05d}.png"
            plt.savefig(outp, dpi=150)
            plt.close()

        if (i + 1) % 200 == 0:
            print(f"[{args.split}] {i+1}/{len(items)}")

    mae_avg = mae_sum / len(items)
    cor_avg = cor_sum / len(items)

    print("\n=== Stage-A EnvelopeNet Eval ===")
    print(f"Split: {args.split} | N={len(items)}")
    for s in range(3):
        print(f"{src_names[s]:>6s}: MAE={mae_avg[s]:.4f} | Corr={cor_avg[s]:.4f}")
    print(f"Plots saved to: {args.plot_dir} (n_plot={min(args.n_plot, len(items))})")

if __name__ == "__main__":
    main()
