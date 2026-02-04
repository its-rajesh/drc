import os, json, time, math
from pathlib import Path
import argparse
import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

EPS = 1e-8

# -------------------------
# Envelope analyzer
# -------------------------
def logmel_power(y, sr, n_fft, hop, win, n_mels, fmin, fmax):
    # Power mel-spectrogram
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop, win_length=win,
        window="hann", center=True, power=2.0, n_mels=n_mels,
        fmin=fmin, fmax=fmax
    )  # (mels, frames)
    return np.log(S + EPS).astype(np.float32)

def attack_release_smooth(x, sr_frames, attack_ms=5.0, release_ms=100.0):
    """
    x: (B, T) in log domain (or linear). We smooth along T.
    Classic compressor detector:
        if rising -> attack coeff
        else -> release coeff
    sr_frames = frame_rate = sr/hop  (frames per second)
    """
    a = math.exp(-1.0 / max(1.0, (attack_ms/1000.0) * sr_frames))
    r = math.exp(-1.0 / max(1.0, (release_ms/1000.0) * sr_frames))

    y = np.empty_like(x, dtype=np.float32)
    y[:, 0] = x[:, 0]
    for t in range(1, x.shape[1]):
        prev = y[:, t-1]
        cur = x[:, t]
        coeff = np.where(cur > prev, a, r).astype(np.float32)
        y[:, t] = coeff * prev + (1.0 - coeff) * cur
    return y

def compute_envelope_from_wave(y, sr, n_fft, hop, win, n_mels, fmin, fmax, attack_ms, release_ms):
    L = logmel_power(y, sr, n_fft, hop, win, n_mels, fmin, fmax)  # (mels, T)
    frame_rate = sr / hop
    E = attack_release_smooth(L, frame_rate, attack_ms=attack_ms, release_ms=release_ms)
    return E  # (mels, T), float32


# -------------------------
# Dataset
# -------------------------
class SMNEnvelopeDataset(Dataset):
    """
    Reads manifest.jsonl lines with paths to mix/speech/music/noise wavs.
    Produces:
      x_feat: (n_mels, T)
      y_env:  (3, n_mels, T)  [speech,music,noise]
    """
    def __init__(self, manifest_path, sr=16000, seg_dur=4.0,
                 n_fft=512, hop=160, win=400, n_mels=64, fmin=50, fmax=8000,
                 attack_ms=5.0, release_ms=100.0,
                 normalize_feat=True):
        self.sr = sr
        self.seg_dur = seg_dur
        self.n = int(round(sr * seg_dur))
        self.n_fft, self.hop, self.win = n_fft, hop, win
        self.n_mels, self.fmin, self.fmax = n_mels, fmin, fmax
        self.attack_ms, self.release_ms = attack_ms, release_ms
        self.normalize_feat = normalize_feat

        self.items = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                self.items.append(json.loads(line))
        if len(self.items) == 0:
            raise RuntimeError(f"Empty manifest: {manifest_path}")

    def __len__(self):
        return len(self.items)

    def _read_mono(self, path):
        y, sr = sf.read(path, always_2d=False)
        if y.ndim == 2:
            y = y.mean(axis=1)
        y = y.astype(np.float32)
        if sr != self.sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.sr, res_type="soxr_hq").astype(np.float32)
        # ensure exact length (pad/crop)
        if len(y) < self.n:
            reps = int(np.ceil(self.n / max(1, len(y))))
            y = np.tile(y, reps)[:self.n]
        elif len(y) > self.n:
            y = y[:self.n]
        return y

    def __getitem__(self, idx):
        it = self.items[idx]
        mix = self._read_mono(it["mix"])
        sp  = self._read_mono(it["speech"])
        mu  = self._read_mono(it["music"])
        nz  = self._read_mono(it["noise"])

        # Input feature from MIX
        x = logmel_power(mix, self.sr, self.n_fft, self.hop, self.win, self.n_mels, self.fmin, self.fmax)  # (mels,T)
        if self.normalize_feat:
            # per-utterance normalization (helps training)
            x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-5)

        # Targets: envelopes from STEMS
        e_sp = compute_envelope_from_wave(sp, self.sr, self.n_fft, self.hop, self.win, self.n_mels, self.fmin, self.fmax,
                                          self.attack_ms, self.release_ms)
        e_mu = compute_envelope_from_wave(mu, self.sr, self.n_fft, self.hop, self.win, self.n_mels, self.fmin, self.fmax,
                                          self.attack_ms, self.release_ms)
        e_nz = compute_envelope_from_wave(nz, self.sr, self.n_fft, self.hop, self.win, self.n_mels, self.fmin, self.fmax,
                                          self.attack_ms, self.release_ms)

        # Stack: (3, mels, T)
        y = np.stack([e_sp, e_mu, e_nz], axis=0).astype(np.float32)

        return torch.from_numpy(x), torch.from_numpy(y)


# -------------------------
# Model: EnvelopeNet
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
    def forward(self, x):
        return self.net(x)

class EnvelopeNet(nn.Module):
    """
    Input:  (B, n_mels, T)
    Output: (B, 3, n_mels, T)
    """
    def __init__(self, n_mels=64, hidden=192, depth=6):
        super().__init__()
        layers = [ConvBlock(n_mels, hidden, k=5, d=1)]
        # dilations for long context
        dils = [1, 2, 4, 8, 16, 32][:max(1, depth-1)]
        for d in dils:
            layers.append(ConvBlock(hidden, hidden, k=3, d=d))
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Conv1d(hidden, 3 * n_mels, kernel_size=1)

        # small residual from input helps
        self.skip = nn.Conv1d(n_mels, 3 * n_mels, kernel_size=1)

        self.n_mels = n_mels

    def forward(self, x):
        # x: (B, mels, T)
        h = self.backbone(x)
        y = self.head(h) + self.skip(x)  # (B, 3*mels, T)
        B, C, T = y.shape
        y = y.view(B, 3, self.n_mels, T)
        return y


# -------------------------
# Losses
# -------------------------
def env_loss(pred, target):
    # L1 in log domain (targets are log-mel smoothed)
    return torch.mean(torch.abs(pred - target))

def smooth_loss(pred):
    # penalize time-diff to avoid jitter: mean |Δ_t|
    dt = pred[..., 1:] - pred[..., :-1]
    return torch.mean(torch.abs(dt))


# -------------------------
# Train / Eval
# -------------------------
@torch.no_grad()
def evaluate(model, loader, device, lambda_smooth):
    model.eval()
    tot, tot_env, tot_sm = 0.0, 0.0, 0.0
    n = 0
    for x, y in loader:
        x = x.to(device)          # (B,mels,T)
        y = y.to(device)          # (B,3,mels,T)
        p = model(x)
        le = env_loss(p, y)
        ls = smooth_loss(p)
        loss = le + lambda_smooth * ls
        bs = x.size(0)
        tot += float(loss) * bs
        tot_env += float(le) * bs
        tot_sm += float(ls) * bs
        n += bs
    return tot/n, tot_env/n, tot_sm/n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True,
                    help="Folder containing train_manifest.jsonl, val_manifest.jsonl, test_manifest.jsonl")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--seg_dur", type=float, default=4.0)

    # analyzer
    ap.add_argument("--n_mels", type=int, default=64)
    ap.add_argument("--n_fft", type=int, default=512)
    ap.add_argument("--hop", type=int, default=160)   # 10 ms @ 16k
    ap.add_argument("--win", type=int, default=400)   # 25 ms @ 16k
    ap.add_argument("--fmin", type=int, default=50)
    ap.add_argument("--fmax", type=int, default=8000)
    ap.add_argument("--attack_ms", type=float, default=5.0)
    ap.add_argument("--release_ms", type=float, default=100.0)

    # model
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--depth", type=int, default=6)

    # train
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lambda_smooth", type=float, default=0.05)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out_dir", type=str, default="stageA_runs")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    train_m = data_root / "train_manifest.jsonl"
    val_m   = data_root / "val_manifest.jsonl"
    test_m  = data_root / "test_manifest.jsonl"
    for p in [train_m, val_m, test_m]:
        if not p.exists():
            raise FileNotFoundError(f"Missing: {p}")

    os.makedirs(args.out_dir, exist_ok=True)
    run_name = f"envnet_m{args.n_mels}_h{args.hidden}_d{args.depth}_atk{args.attack_ms}_rel{args.release_ms}"
    run_dir = Path(args.out_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_ds = SMNEnvelopeDataset(
        train_m, sr=args.sr, seg_dur=args.seg_dur,
        n_fft=args.n_fft, hop=args.hop, win=args.win,
        n_mels=args.n_mels, fmin=args.fmin, fmax=args.fmax,
        attack_ms=args.attack_ms, release_ms=args.release_ms
    )
    val_ds = SMNEnvelopeDataset(
        val_m, sr=args.sr, seg_dur=args.seg_dur,
        n_fft=args.n_fft, hop=args.hop, win=args.win,
        n_mels=args.n_mels, fmin=args.fmin, fmax=args.fmax,
        attack_ms=args.attack_ms, release_ms=args.release_ms
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    model = EnvelopeNet(n_mels=args.n_mels, hidden=args.hidden, depth=args.depth).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_val = 1e9
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {ep}/{args.epochs}", leave=False)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            pred = model(x)
            le = env_loss(pred, y)
            ls = smooth_loss(pred)
            loss = le + args.lambda_smooth * ls

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            running += float(loss)
            pbar.set_postfix(loss=float(loss), env=float(le), sm=float(ls))

        val_loss, val_env, val_sm = evaluate(model, val_loader, device, args.lambda_smooth)
        dt = time.time() - t0

        # save latest
        ckpt = {
            "epoch": ep,
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "args": vars(args),
            "val_loss": val_loss,
        }
        torch.save(ckpt, run_dir / "last.pt")

        # save best
        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, run_dir / "best.pt")

        print(f"Epoch {ep:03d} | time {dt/60:.1f} min | "
              f"val {val_loss:.4f} (env {val_env:.4f}, sm {val_sm:.4f}) | best {best_val:.4f}")

    print("Done. Checkpoints:", run_dir)


if __name__ == "__main__":
    main()
