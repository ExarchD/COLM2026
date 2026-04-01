"""
build_latent_cache.py
=====================
One-time extraction of SAE latent activations, saved as a sparse HDF5
file for fast hypothesis testing.

Usage — LJSpeech only, binary activations (original behaviour)
-----
    python build_latent_cache.py \
        --sae_checkpoint /path/to/checkpoint.ckpt \
        --manifest       ../manifests/sae_analysis_manifest.csv \
        --textgrid_dir   ../LJSpeech/textgrids \
        --output         latent_cache.h5 \
        --dataset        ljspeech \
        --activation     binary

Usage — full dataset, float16 activations
-----
    python build_latent_cache.py \
        --sae_checkpoint /path/to/checkpoint.ckpt \
        --manifest       ../manifests/sae_analysis_manifest.csv \
        --output         latent_cache_full.h5 \
        --dataset        full \
        --activation     raw

Flags
-----
    --dataset   ljspeech  (default) — only rows where dataset=='ljspeech',
                                      aligned via TextGrids (phone + word level)
                full                — all rows in the manifest,
                                      aligned via align_audio (word level only)

    --activation binary   (default) — store 1 for every active (frame, latent)
                 raw                — store the float16 activation value instead

On re-run, if the output .h5 and .spans.pkl both exist the script exits
immediately.  Delete them to force a rebuild.

HDF5 layout — binary mode
-----------
    /meta/
        n_utterances, n_latents, top_k
        attrs: created, dataset, activation_mode

    /utterances/utt_N/
        frames    int16[K]   — frame indices where a latent fired
        latents   int16[K]   — corresponding latent indices
        n_frames  scalar int
        attrs: file_path str — absolute path to the source audio file

HDF5 layout — raw mode  (adds one dataset per utterance)
-----------
    /utterances/utt_N/
        frames    int16[K]
        latents   int16[K]
        values    float16[K] — activation value at each (frame, latent) pair
        n_frames  scalar int
        attrs: file_path str — absolute path to the source audio file

NOTE: for --dataset full, phone_spans_by_utt will be empty (no phone tier
available from align_audio).  Word-position flags (word_final etc.) still
work.  Phone-sequence hypotheses will match zero spans.
"""

import argparse
import os
import pickle
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import whisper
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ---------------------------------------------------------------------------
# SAE model
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'SAE_training'))
from model import Autoencoder


# ===========================================================================
# CLI
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Build sparse HDF5 latent cache from SAE checkpoint."
    )
    p.add_argument("--sae_checkpoint", required=True,
                   help="Path to the SAE .ckpt file.")
    p.add_argument("--manifest", required=True,
                   help="Path to sae_analysis_manifest.csv.")
    p.add_argument("--textgrid_dir", default="../LJSpeech/textgrids",
                   help="TextGrid directory (ljspeech mode only).")
    p.add_argument("--output", default="latent_cache.h5",
                   help="Output HDF5 file path.")
    p.add_argument(
        "--dataset",
        choices=["ljspeech", "full"],
        default="ljspeech",
        help=(
            "'ljspeech' — only dataset=='ljspeech' rows, TextGrid alignment "
            "(phone + word level).  "
            "'full' — all manifest rows, align_audio alignment (word level only)."
        ),
    )
    p.add_argument(
        "--activation",
        choices=["binary", "raw"],
        default="binary",
        help=(
            "'binary' — store 1 per active (frame, latent) pair.  "
            "'raw'    — store float16 activation value instead."
        ),
    )
    p.add_argument("--embedding_dim", type=int, default=512)
    p.add_argument("--latent_dim",    type=int, default=None)
    p.add_argument("--top_k",         type=int, default=None)
    p.add_argument("--pool_size",     type=int, default=None)
    p.add_argument("--l1_weight",     type=float, default=None)
    p.add_argument("--num_workers",   type=int, default=4)
    return p


def infer_hyperparams(args):
    """Try to infer top_k / latent_dim / l1 / pool from checkpoint filename."""
    pattern = r"topk_(\d+)_latent_(\d+)_l1_([0-9.]+)_pool_(\d+)"
    m = re.search(pattern, args.sae_checkpoint)
    if m:
        t, lat, l1, pool = m.groups()
        if args.top_k      is None: args.top_k      = int(t)
        if args.latent_dim is None: args.latent_dim = int(lat)
        if args.l1_weight  is None: args.l1_weight  = float(l1)
        if args.pool_size  is None: args.pool_size  = int(pool)
    else:
        print("⚠️  Could not infer hyperparameters from checkpoint name.")
    return args


# ===========================================================================
# Audio dataset
# ===========================================================================

class AudioDataset(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path   = self.paths[idx]
        audio  = whisper.load_audio(path)
        length = int(len(audio) / 16000 / 30 * 1500)
        mel    = whisper.log_mel_spectrogram(whisper.pad_or_trim(audio))
        return mel, length, path


# ===========================================================================
# Alignment — LJSpeech / TextGrid path
# ===========================================================================

def normalize_phone(ph: str) -> str:
    return re.sub(r"\d$", "", ph)


def load_aligned_data_textgrid(df: pd.DataFrame, textgrid_dir: str) -> dict:
    """
    Parse TextGrids for every row in df.
    Returns aligned_data keyed by positional index (0 ... len-1).
    Provides both phone-level and word-level boundaries.
    """
    from textgrid import TextGrid

    tg_dir       = Path(textgrid_dir)
    aligned_data = {}
    n_missing    = 0

    for pos_idx, (_, row) in enumerate(
        tqdm(df.iterrows(), total=len(df), desc="📑 Parsing TextGrids")
    ):
        wav_path  = Path(row["path"])
        grid_path = tg_dir / (wav_path.stem + ".TextGrid")
        entry     = {"file": str(wav_path), "phones": [], "words": [], "segments": []}

        if not grid_path.exists():
            n_missing += 1
            aligned_data[pos_idx] = entry
            continue

        try:
            tg         = TextGrid.fromFile(str(grid_path))
            phone_tier = next(
                (t for t in tg.tiers if "phon" in t.name.lower()), None
            )
            word_tier  = next(
                (t for t in tg.tiers if "word" in t.name.lower()), None
            )

            if phone_tier:
                for interval in phone_tier.intervals:
                    label = interval.mark.strip()
                    if label:
                        entry["segments"].append({
                            "type":  "phone",
                            "label": label,
                            "start": float(interval.minTime),
                            "end":   float(interval.maxTime),
                        })
                        entry["phones"].append(label)

            if word_tier:
                for interval in word_tier.intervals:
                    label = interval.mark.strip()
                    if label:
                        entry["words"].append({
                            "word":  label,
                            "start": float(interval.minTime),
                            "end":   float(interval.maxTime),
                        })

        except Exception as e:
            print(f"⚠️  Error reading {grid_path.name}: {e}")

        aligned_data[pos_idx] = entry

    if n_missing:
        print(f"⚠️  {n_missing} TextGrids not found (utterances will have no spans).")

    return aligned_data


# ===========================================================================
# Alignment — full dataset / align_audio path
# ===========================================================================

def load_aligned_data_aligner(df: pd.DataFrame, device: torch.device) -> dict:
    """
    Align every row in df using align_audio (word-level only).
    Returns aligned_data keyed by positional index (0 ... len-1).

    NOTE: no phone tier is available here — phone_spans will be empty
    for every utterance produced by this path.
    """
    import librosa
    from alignment import load_align_model, align_audio

    print("🔤 Loading forced-alignment model ...")
    align_model  = load_align_model("en", str(device))
    aligned_data = {}
    n_failed     = 0

    for pos_idx, (_, row) in enumerate(
        tqdm(df.iterrows(), total=len(df), desc="🔤 Aligning utterances")
    ):
        entry         = {"file": str(row["path"]), "phones": [], "words": [], "segments": []}
        transcription = str(row.get("transcription", "")).strip()

        if not transcription:
            print(f"⚠️  utt {pos_idx}: empty transcription, skipping.")
            aligned_data[pos_idx] = entry
            continue

        try:
            wav, sr = librosa.load(row["path"], sr=None)
            wav_t   = torch.tensor(wav, dtype=torch.float32)
            result  = align_audio(wav_t, sr, transcription, align_model)

            for seg in result.get("word_segments", []):
                word  = seg.get("word", "").strip()
                start = seg.get("start")
                end   = seg.get("end")
                if word and start is not None and end is not None:
                    entry["words"].append({
                        "word":  word,
                        "start": float(start),
                        "end":   float(end),
                    })

        except Exception as e:
            print(f"⚠️  utt {pos_idx} alignment failed: {e}")
            n_failed += 1

        aligned_data[pos_idx] = entry

    if n_failed:
        print(f"⚠️  {n_failed} utterances failed alignment.")

    return aligned_data


# ===========================================================================
# Build span dicts
# ===========================================================================

def build_span_dicts(aligned_data: dict) -> tuple[dict, dict]:
    """
    Convert aligned_data into:

        phone_spans_by_utt[utt_idx] = [
            (label, frame_start, frame_end, time_start, time_end), ...
        ]
        word_times_by_utt[utt_idx] = [
            (word, time_start, time_end), ...
        ]

    For utterances aligned via align_audio, phone_spans will be empty.
    """
    phone_spans_by_utt = {}
    word_times_by_utt  = {}

    for utt_idx, utt in tqdm(
        aligned_data.items(),
        total=len(aligned_data),
        desc="🗂️  Building span dicts",
    ):
        phone_spans = [
            (
                normalize_phone(s["label"]),
                int(s["start"] / 0.02),
                int(s["end"]   / 0.02),
                s["start"],
                s["end"],
            )
            for s in utt.get("segments", [])
            if s.get("type") == "phone"
        ]
        phone_spans_by_utt[utt_idx] = phone_spans
        word_times_by_utt[utt_idx]  = [
            (w["word"], w["start"], w["end"])
            for w in utt.get("words", [])
            if w.get("word")
        ]

    return phone_spans_by_utt, word_times_by_utt


# ===========================================================================
# HDF5 write helpers
# ===========================================================================

def write_utterance_binary(utt_grp, utt_idx: int,
                           latents_slice: torch.Tensor, n_frames: int,
                           file_path: str):
    """Store sparse (frame, latent) pairs as int16, plus source file path."""
    frame_idx, lat_idx = latents_slice.bool().nonzero(as_tuple=True)

    grp = utt_grp.create_group(f"utt_{utt_idx}")
    grp.create_dataset("frames",
                       data=frame_idx.cpu().to(torch.int16).numpy(),
                       compression="gzip", compression_opts=4)
    grp.create_dataset("latents",
                       data=lat_idx.cpu().to(torch.int16).numpy(),
                       compression="gzip", compression_opts=4)
    grp.create_dataset("n_frames", data=n_frames)
    grp.attrs["file_path"] = file_path


def write_utterance_raw(utt_grp, utt_idx: int,
                        latents_slice: torch.Tensor, n_frames: int,
                        file_path: str):
    """
    Store sparse (frame, latent, value) triples.
    Only non-zero entries are kept; values cast to float16.
    """
    frame_idx, lat_idx = latents_slice.nonzero(as_tuple=True)
    values = latents_slice[frame_idx, lat_idx].cpu().to(torch.float16).numpy()

    grp = utt_grp.create_group(f"utt_{utt_idx}")
    grp.create_dataset("frames",
                       data=frame_idx.cpu().to(torch.int16).numpy(),
                       compression="gzip", compression_opts=4)
    grp.create_dataset("latents",
                       data=lat_idx.cpu().to(torch.int16).numpy(),
                       compression="gzip", compression_opts=4)
    grp.create_dataset("values",
                       data=values,
                       compression="gzip", compression_opts=4)
    grp.create_dataset("n_frames", data=n_frames)
    grp.attrs["file_path"] = file_path


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = parse_args()
    args   = parser.parse_args()
    args   = infer_hyperparams(args)

    output_path = Path(args.output)
    spans_path  = output_path.with_suffix(".spans.pkl")

    # ------------------------------------------------------------------
    # Short-circuit
    # ------------------------------------------------------------------
    if output_path.exists() and spans_path.exists():
        print(f"✅ Cache already exists at '{output_path}'.")
        print(f"✅ Spans already exist at  '{spans_path}'.")
        print("   Delete these files and re-run to force a rebuild.")
        return

    # ------------------------------------------------------------------
    # Load manifest
    # ------------------------------------------------------------------
    print(f"📋 Loading manifest from {args.manifest} ...")
    df_all = pd.read_csv(args.manifest)

    if args.dataset == "ljspeech":
        df = df_all[df_all["dataset"] == "ljspeech"].reset_index(drop=True)
        print(f"   {len(df_all)} total rows → {len(df)} ljspeech rows retained.")
    else:
        df = df_all.reset_index(drop=True)
        print(f"   {len(df)} total rows retained (full dataset).")

    if df.empty:
        raise ValueError("No rows found after filtering — check your manifest.")

    if "file_index" not in df.columns:
        df["file_index"] = df.index

    # ------------------------------------------------------------------
    # Device + models
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Device: {device}")

    print("🧠 Loading Whisper backbone ...")
    backbone = whisper.load_model("base").to(device).eval()

    print("🧠 Loading SAE ...")
    model = Autoencoder(
        n_latents     = args.latent_dim,
        n_inputs      = args.embedding_dim,
        k             = args.top_k,
        tied          = False,
        normalize     = True,
        learning_rate = 1e-4,
        l1_weight     = args.l1_weight,
        pool_size     = args.pool_size,
        model         = backbone,
    )
    ckpt = torch.load(args.sae_checkpoint, map_location=device)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.to(device).eval()
    print(
        f"   latent_dim={args.latent_dim}, top_k={args.top_k}, "
        f"pool={args.pool_size}, l1={args.l1_weight}"
    )

    # ------------------------------------------------------------------
    # DataLoader
    # ------------------------------------------------------------------
    audio_dataset = AudioDataset(df["path"].tolist())
    loader = DataLoader(
        audio_dataset,
        batch_size         = 1,
        num_workers        = args.num_workers,
        pin_memory         = (device.type == "cuda"),
        persistent_workers = False,
    )

    # ------------------------------------------------------------------
    # Write HDF5 incrementally
    # ------------------------------------------------------------------
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_fn = write_utterance_binary if args.activation == "binary" else write_utterance_raw

    print(
        f"\n💾 Writing latent cache → '{output_path}'  "
        f"[dataset={args.dataset}  activation={args.activation}]"
    )

    file_paths_by_utt = {}  # also collected for the spans pickle

    with h5py.File(output_path, "w") as f:
        meta_grp  = f.create_group("meta")
        utt_grp   = f.create_group("utterances")
        n_written = 0

        pbar = tqdm(loader, desc="⚡ Extracting latents", unit="utt",
                    total=len(audio_dataset))
        for utt_idx, (mels, lens, paths) in enumerate(pbar):
            mels      = mels.to(device)
            lens      = lens.to(device)
            file_path = paths[0]  # batch_size=1; unwrap the list

            with torch.no_grad():
                enc           = model.backbone(mels)[0]
                _, latents, _ = model(enc)

            n_frames      = int(lens[0].item())
            latents_slice = latents[:n_frames, :]  # (n_frames, n_latents)

            write_fn(utt_grp, utt_idx, latents_slice, n_frames, file_path)
            file_paths_by_utt[utt_idx] = file_path
            n_written += 1

        # Metadata
        meta_grp.create_dataset("n_utterances", data=n_written)
        meta_grp.create_dataset("n_latents",    data=args.latent_dim)
        meta_grp.create_dataset("top_k",        data=args.top_k)
        meta_grp.attrs["created"]         = datetime.now(timezone.utc).isoformat()
        meta_grp.attrs["dataset"]         = args.dataset
        meta_grp.attrs["activation_mode"] = args.activation

    print(f"✅ Latent cache complete: {n_written} utterances → '{output_path}'.")

    # ------------------------------------------------------------------
    # Alignment
    # ------------------------------------------------------------------
    if args.dataset == "ljspeech":
        print("\n📑 Building alignments from TextGrids ...")
        aligned_data = load_aligned_data_textgrid(df, args.textgrid_dir)
    else:
        print("\n🔤 Running forced alignment on full dataset ...")
        aligned_data = load_aligned_data_aligner(df, device)

    phone_spans_by_utt, word_times_by_utt = build_span_dicts(aligned_data)

    print(f"\n💾 Saving span dicts → '{spans_path}' ...")
    with open(spans_path, "wb") as f:
        pickle.dump(
            {
                "phone_spans_by_utt": phone_spans_by_utt,
                "word_times_by_utt":  word_times_by_utt,
                "file_paths_by_utt":  file_paths_by_utt,
                "dataset":            args.dataset,
                "activation_mode":    args.activation,
            },
            f,
        )
    print(f"✅ Spans saved.")

    if args.dataset == "full":
        print(
            "\n⚠️  Note: phone-sequence hypotheses are not supported for "
            "--dataset full (align_audio provides word level only)."
        )

    print("\n🎉 All done. You can now run hypothesis tests without re-extracting.")


if __name__ == "__main__":
    main()