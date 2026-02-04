#!/usr/bin/env python3
"""
make_smn_dataset.py
Create single-channel supervised mixtures: speech + music + noise.

Inputs:
  - LibriSpeech (speech): .flac files
  - MUSDB18HQ (music): per-track folder with bass.wav, drums.wav, other.wav, vocals.wav
  - DEMAND (noise): scene folders with ch01.wav ... ch16.wav (multichannel recordings)

Outputs:
  out_root/{train,val,test}/ex_000000/{mix,speech,music,noise}.wav + meta.json
  out_root/{train,val,test}_manifest.jsonl

Example:
  python make_smn_dataset.py ^
    --librispeech "C:\\Users\\rrame12\\Desktop\\Datasets\\LibriSpeech" ^
    --musdb "C:\\Users\\rrame12\\Desktop\\Datasets\\musdb18hq" ^
    --demand "C:\\Users\\rrame12\\Desktop\\Datasets\\demand" ^
    --out "C:\\Users\\rrame12\\Desktop\\Datasets\\smn_envelope" ^
    --sr 16000 --seg_dur 4.0 --n_train 20000 --n_val 1000 --n_test 1000 ^
    --speech_snr_db "0,15" --music_snr_db "-5,10" --seed 0

Notes:
  - SNR ranges are relative to speech RMS:
      scale music/noise to achieve desired speech-vs-(music/noise) SNR
  - Uses random crops; if a source is shorter than segment length, it loops.
"""

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import List, Tuple, Optional
import time
import sys


import numpy as np
import soundfile as sf

try:
    import librosa
except Exception as e:
    raise RuntimeError("Please install librosa: pip install librosa") from e


EPS = 1e-12


# ----------------------- audio utils -----------------------

def read_audio_mono(path: Path, target_sr: int) -> Tuple[np.ndarray, int]:
    """Read audio file and return mono float32 in [-1, 1], resampled to target_sr."""
    y, sr = sf.read(str(path), always_2d=False)
    if y.ndim == 2:
        y = np.mean(y, axis=1)
    y = y.astype(np.float32)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr, res_type="soxr_hq")
        sr = target_sr
    return y, sr


def loop_or_crop(y: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Return length-n segment from y: random crop if long, loop if short."""
    if len(y) == 0:
        return np.zeros(n, dtype=np.float32)
    if len(y) >= n:
        start = int(rng.integers(0, len(y) - n + 1))
        return y[start:start+n].astype(np.float32)
    # loop
    reps = int(math.ceil(n / len(y)))
    yy = np.tile(y, reps)[:n]
    # small random offset to avoid repeating boundaries always at same spot
    if len(y) > 256:
        off = int(rng.integers(0, len(y)))
        yy = np.roll(yy, -off)[:n]
    return yy.astype(np.float32)


def rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(y*y) + EPS))


def scale_to_snr(ref: np.ndarray, other: np.ndarray, snr_db: float) -> np.ndarray:
    """
    Scale 'other' to achieve SNR (in dB) relative to 'ref':
        snr_db = 20*log10(rms(ref)/rms(other_scaled))
    """
    r_ref = rms(ref)
    r_oth = rms(other)
    if r_oth < 1e-8:
        return other
    desired_r_oth = r_ref / (10.0 ** (snr_db / 20.0))
    g = desired_r_oth / (r_oth + EPS)
    return (other * g).astype(np.float32)


def peak_normalize(y: np.ndarray, peak: float = 0.98) -> np.ndarray:
    p = float(np.max(np.abs(y)) + EPS)
    if p <= peak:
        return y
    return (y * (peak / p)).astype(np.float32)


# ----------------------- dataset scanning -----------------------

def list_librispeech_flacs(root: Path) -> List[Path]:
    return sorted(root.rglob("*.flac"))

def list_musdb_tracks(musdb_root: Path, split: str) -> List[Path]:
    """Return list of track directories within musdb_root/{train,test}."""
    tracks_dir = musdb_root / split
    if not tracks_dir.exists():
        raise FileNotFoundError(f"Missing MUSDB split folder: {tracks_dir}")
    return sorted([p for p in tracks_dir.iterdir() if p.is_dir()])

def list_demand_scenes(demand_root: Path) -> List[Path]:
    """Each scene is a folder like DKITCHEN, SCAFE, etc."""
    scenes = sorted([p for p in demand_root.iterdir() if p.is_dir()])
    # filter out non-scene folders if any
    scenes = [p for p in scenes if any((p / f"ch{c:02d}.wav").exists() for c in range(1, 17))]
    return scenes

def pick_demand_channel(scene_dir: Path, rng: np.random.Generator) -> Path:
    chs = [scene_dir / f"ch{c:02d}.wav" for c in range(1, 17) if (scene_dir / f"ch{c:02d}.wav").exists()]
    if not chs:
        raise FileNotFoundError(f"No ch*.wav found in {scene_dir}")
    return chs[int(rng.integers(0, len(chs)))]


# ----------------------- main generation -----------------------

def parse_range(s: str) -> Tuple[float, float]:
    lo, hi = s.split(",")
    return float(lo), float(hi)

def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def write_example(out_dir: Path, sr: int, mix: np.ndarray, speech: np.ndarray, music: np.ndarray, noise: np.ndarray, meta: dict) -> None:
    ensure_dir(out_dir)
    sf.write(str(out_dir / "mix.wav"), mix, sr)
    sf.write(str(out_dir / "speech.wav"), speech, sr)
    sf.write(str(out_dir / "music.wav"), music, sr)
    sf.write(str(out_dir / "noise.wav"), noise, sr)
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

def generate_split(
    split_name: str,
    n_examples: int,
    out_root: Path,
    sr: int,
    seg_dur: float,
    librispeech_files: List[Path],
    musdb_tracks: List[Path],
    demand_scenes: List[Path],
    speech_snr_rng: Tuple[float, float],
    music_snr_rng: Tuple[float, float],
    include_musdb_vocals_in_music: bool,
    seed: int,
) -> Path:
    rng = np.random.default_rng(seed)
    n = int(round(sr * seg_dur))

    split_dir = out_root / split_name
    ensure_dir(split_dir)
    manifest_path = out_root / f"{split_name}_manifest.jsonl"
    if manifest_path.exists():
        manifest_path.unlink()

    # >>> ADD THESE <<<
    print(f"\n===== Generating {split_name.upper()} split =====")
    print(f"Examples: {n_examples} | SR={sr} | seg_dur={seg_dur}s")
    print(f"Speech files: {len(librispeech_files)} | Music tracks: {len(musdb_tracks)} | Noise scenes: {len(demand_scenes)}")
    sys.stdout.flush()

    t_start = time.time()
    t_last_print = t_start


    for i in range(n_examples):
        ex_id = f"ex_{i:06d}"
        ex_dir = split_dir / ex_id

        # --- pick sources ---
        sp_path = librispeech_files[int(rng.integers(0, len(librispeech_files)))]
        mu_track = musdb_tracks[int(rng.integers(0, len(musdb_tracks)))]
        nz_scene = demand_scenes[int(rng.integers(0, len(demand_scenes)))]
        nz_path = pick_demand_channel(nz_scene, rng)

        # --- load & segment ---
        speech_full, _ = read_audio_mono(sp_path, sr)

        # music: sum stems to create "music" source (you can choose to exclude musdb vocals if you want speech separate)
        bass, _ = read_audio_mono(mu_track / "bass.wav", sr)
        drums, _ = read_audio_mono(mu_track / "drums.wav", sr)
        other, _ = read_audio_mono(mu_track / "other.wav", sr)
        vocals, _ = read_audio_mono(mu_track / "vocals.wav", sr)

        if include_musdb_vocals_in_music:
            music_full = (bass + drums + other + vocals).astype(np.float32)
        else:
            music_full = (bass + drums + other).astype(np.float32)

        noise_full, _ = read_audio_mono(nz_path, sr)

        speech = loop_or_crop(speech_full, n, rng)
        music  = loop_or_crop(music_full,  n, rng)
        noise  = loop_or_crop(noise_full,  n, rng)

        # --- level setting ---
        # Reference: keep speech at its natural RMS but mild normalization to avoid outliers
        # (optional) normalize speech RMS to a fixed target
        target_speech_rms = 0.06
        rs = rms(speech)
        if rs > 1e-6:
            speech = (speech * (target_speech_rms / rs)).astype(np.float32)

        # Choose SNRs relative to speech
        snr_music = float(rng.uniform(*music_snr_rng))
        snr_noise = float(rng.uniform(*speech_snr_rng))  # naming: speech vs noise SNR

        music = scale_to_snr(speech, music, snr_music)
        noise = scale_to_snr(speech, noise, snr_noise)

        mix = (speech + music + noise).astype(np.float32)

        # prevent clipping
        mix = peak_normalize(mix, peak=0.98)
        # also scale stems by same factor to keep exact additivity after normalization
        # (compute factor from before/after)
        # NOTE: peak_normalize returns same array if no scaling; safe.
        # We'll recompute factor precisely:
        peak_before = float(np.max(np.abs(speech + music + noise)) + EPS)
        peak_after = float(np.max(np.abs(mix)) + EPS)
        factor = peak_after / peak_before
        speech = (speech * factor).astype(np.float32)
        music  = (music  * factor).astype(np.float32)
        noise  = (noise  * factor).astype(np.float32)

        # small numerical check: mix ≈ sum
        recon_err = float(np.mean((mix - (speech + music + noise))**2))

        meta = {
            "id": ex_id,
            "split": split_name,
            "sr": sr,
            "seg_dur": seg_dur,
            "n_samples": n,
            "paths": {
                "speech_src": str(sp_path),
                "music_track": str(mu_track),
                "noise_src": str(nz_path),
            },
            "snr_db": {
                "speech_vs_music": snr_music,
                "speech_vs_noise": snr_noise,
            },
            "include_musdb_vocals_in_music": include_musdb_vocals_in_music,
            "mix_reconstruction_mse": recon_err,
        }

        write_example(ex_dir, sr, mix, speech, music, noise, meta)

        # append manifest line
        line = {
            "id": ex_id,
            "dir": str(ex_dir),
            "mix": str(ex_dir / "mix.wav"),
            "speech": str(ex_dir / "speech.wav"),
            "music": str(ex_dir / "music.wav"),
            "noise": str(ex_dir / "noise.wav"),
            "meta": str(ex_dir / "meta.json"),
        }
        with open(manifest_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")

        now = time.time()
        if now - t_last_print >= 10 or i == 0:
            elapsed = now - t_start
            done = i + 1
            rate = done / max(elapsed, 1e-6)
            remaining = (n_examples - done) / max(rate, 1e-6)

            print(
                f"[{split_name}] {done:6d}/{n_examples} "
                f"({100*done/n_examples:5.1f}%) | "
                f"{rate:5.2f} ex/s | "
                f"ETA {remaining/60:6.1f} min"
            )
            sys.stdout.flush()
            t_last_print = now


    total_time = time.time() - t_start
    print(f"Finished {split_name} in {total_time/60:.1f} min "
        f"({n_examples/total_time:.2f} ex/s)")
    print(f"Saved manifest: {manifest_path}")
    sys.stdout.flush()

    return manifest_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--librispeech", type=str, required=True)
    ap.add_argument("--musdb", type=str, required=True)
    ap.add_argument("--demand", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)

    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--seg_dur", type=float, default=4.0)

    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--n_val", type=int, default=1000)
    ap.add_argument("--n_test", type=int, default=1000)

    ap.add_argument("--speech_snr_db", type=str, default="0,15", help="range for speech vs noise SNR (dB), e.g. '0,15'")
    ap.add_argument("--music_snr_db", type=str, default="-5,10", help="range for speech vs music SNR (dB), e.g. '-5,10'")

    ap.add_argument("--include_musdb_vocals_in_music", type=int, default=1, help="1 include vocals in music; 0 exclude")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    librispeech_root = Path(args.librispeech)
    musdb_root = Path(args.musdb)
    demand_root = Path(args.demand)
    out_root = Path(args.out)
    ensure_dir(out_root)

    speech_files = list_librispeech_flacs(librispeech_root)
    if not speech_files:
        raise RuntimeError(f"No .flac found under {librispeech_root}")
    demand_scenes = list_demand_scenes(demand_root)
    if not demand_scenes:
        raise RuntimeError(f"No DEMAND scenes found under {demand_root}")

    # Split strategy:
    # - music: use MUSDB train for train/val, MUSDB test for test
    musdb_train_tracks = list_musdb_tracks(musdb_root, "train")
    musdb_test_tracks  = list_musdb_tracks(musdb_root, "test")

    # speech: random; recommended improvement: speaker-disjoint splits (you can add later)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(speech_files)
    # simple: use 90/5/5 speech split (speaker-disjoint is better, but this works now)
    n_sp = len(speech_files)
    sp_train = speech_files[: int(0.90 * n_sp)]
    sp_val   = speech_files[int(0.90 * n_sp): int(0.95 * n_sp)]
    sp_test  = speech_files[int(0.95 * n_sp):]

    speech_snr_rng = parse_range(args.speech_snr_db)
    music_snr_rng  = parse_range(args.music_snr_db)

    include_v = bool(args.include_musdb_vocals_in_music)

    # Train
    generate_split(
        "train", args.n_train, out_root, args.sr, args.seg_dur,
        sp_train, musdb_train_tracks, demand_scenes,
        speech_snr_rng, music_snr_rng, include_v,
        seed=args.seed + 0
    )
    # Val
    generate_split(
        "val", args.n_val, out_root, args.sr, args.seg_dur,
        sp_val, musdb_train_tracks, demand_scenes,
        speech_snr_rng, music_snr_rng, include_v,
        seed=args.seed + 1
    )
    # Test (music disjoint by MUSDB test)
    generate_split(
        "test", args.n_test, out_root, args.sr, args.seg_dur,
        sp_test, musdb_test_tracks, demand_scenes,
        speech_snr_rng, music_snr_rng, include_v,
        seed=args.seed + 2
    )

    print("\nDone.")
    print(f"Dataset root: {out_root}")
    print("Splits: train/, val/, test/ and *_manifest.jsonl")


if __name__ == "__main__":
    main()
