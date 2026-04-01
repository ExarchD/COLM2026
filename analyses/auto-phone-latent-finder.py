import os, sys, gc, re, pickle, psutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from IPython.display import HTML, display, Audio
from heapq import nlargest
import whisper
from torch.utils.data import Dataset, DataLoader
import argparse, re, os, sys

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Whisper+SAE latent extraction + TextGrid alignment"
    )

    parser.add_argument(
        "--sae_checkpoint",
        type=str,
        required=True,
        help="Path to the SAE checkpoint (.ckpt)"
    )

    # Optional overrides (auto-inferred if None)
    parser.add_argument("--latent_dim", type=int, default=None)
    parser.add_argument("--embedding_dim", type=int, default=512)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--pool_size", type=int, default=None)
    parser.add_argument("--l1_weight", type=float, default=None)
    parser.add_argument("--step_size", type=float, default=1.0)

    parser.add_argument(
        "--done_file",
        type=str,
        default=None,
        help="Optional: file to write when processing completes"
    )

    parser.add_argument(
        "--wav_dir",
        type=str,
        default="/opt/modeling/dpluth/data/ljspeech/LJSpeech-1.1/wavs",
        required=True,
        help="Path to the .wav files for getting activation levels"
    )

    args = parser.parse_args()

    ckpt = args.sae_checkpoint
    wav_dir = args.wav_dir
    # ==========================================================
    # 🔍 Try to infer hyperparameters from filename
    # ==========================================================
    pattern = r"topk_(\d+)_latent_(\d+)_l1_([0-9.]+)_pool_(\d+)"
    match = re.search(pattern, ckpt)

    if match:
        t, lat, l1, pool = match.groups()
        t, lat, l1, pool = int(t), int(lat), float(l1), int(pool)

        if args.top_k is None:
            args.top_k = t
        if args.latent_dim is None:
            args.latent_dim = lat
        if args.l1_weight is None:
            args.l1_weight = l1
        if args.pool_size is None:
            args.pool_size = pool
    else:
        print("⚠️ Could not infer hyperparameters from checkpoint name.")

    # ==========================================================
    # 🔍 Auto-generate done_file or result prefixes
    # ==========================================================
    # Example checkpoint path:
    #  /opt/.../version_2/checkpoints/epoch=9-step=40000.ckpt
    ckpt_dir = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(ckpt))))
    print(f"File will be saved as: {ckpt_dir}")
    # If done_file is not provided, create it:
    if args.done_file is None:
        args.done_file = f"results/processed_latents_{ckpt_dir}.txt"

    # Attach checkpoint directory for downstream file naming
    args.ckpt_dir = ckpt_dir

    return args

# Parse CLI arguments
args = parse_args()

# ==========================================================
# 🔧 Apply args to your existing configuration
# ==========================================================
sae_checkpoint = args.sae_checkpoint
latent_dim     = args.latent_dim
embedding_dim  = args.embedding_dim
top_k          = args.top_k
pool_size      = args.pool_size
l1_weight      = args.l1_weight
step_size      = args.step_size
ckpt_dir       = args.ckpt_dir
done_file      = args.done_file
wav_dir        = args.wav_dir
print("\n===== CONFIGURATION =====")
print(f"Checkpoint:      {sae_checkpoint}")
print(f"Latent dim:      {latent_dim}")
print(f"Embedding dim:   {embedding_dim}")
print(f"Top-k:           {top_k}")
print(f"Pool size:       {pool_size}")
print(f"L1 weight:       {l1_weight}")
print(f"Step size:       {step_size}")
print(f"ckpt_dir tag:    {ckpt_dir}")
print(f"Done file:       {done_file}")
print("==========================\n")




textgrid_dir = "../LJSpeech/textgrids"
#ckpt_path = (
#    "/opt/modeling/dpluth/projects/SparseAutoencoder/whisper/grid_search/"
#    "topk_45_latent_16000_l1_0_pool_1_ceilingd/version_2/checkpoints/"
#    "epoch=9-step=400000.ckpt"
#)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 Using device: {device}")

# ==========================================================
# Import SAE + utilities
# ==========================================================
import sys
import os

# Add the SAE_training directory to Python's path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'SAE_training'))


from model import Autoencoder, TopK
from modules.utils import align_df

# ==========================================================
# Build manifest from LJSpeech
# ==========================================================
manifest_path = "../LJSpeech/manifests/ljspeech_manifest_final.csv"
os.makedirs("results", exist_ok=True)

if not os.path.exists(manifest_path):
    print("📋 Creating manifest from LJSpeech directory...")
    files = sorted(Path(wav_dir).glob("*.wav"))
    df = pd.DataFrame(
        {
            "path": [str(f) for f in files],
            "source": [f.stem for f in files],
        }
    )
    df.to_csv(manifest_path, index=False)
else:
    df = pd.read_csv(manifest_path)

print(f"📂 Manifest contains {len(df)} wav files.")

# ==========================================================
# 🧪 Limit to 1000 files before encoding
# ==========================================================
#max_files = 1000
#if len(df) > max_files:
#    df = df.sample(n=max_files, random_state=42).reset_index(drop=True)
#    print(f"⚡ Randomly selected {max_files} files for testing.")

# Save subset to new manifest so DataLoader uses it
subset_manifest_path = "../LJSpeech/manifests/ljspeech_manifest_subset.csv"
df.to_csv(manifest_path, index=False)


# ==========================================================
# Dataset and loader
# ==========================================================
class AudioDataset(Dataset):
    def __init__(self, data_file):
        self.df = pd.read_csv(data_file)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        path = self.df.path.iloc[idx]
        audio = whisper.load_audio(path)
        length = int(len(audio) / 16000 / 30 * 1500)
        padded_audio = whisper.pad_or_trim(audio)
        mel = whisper.log_mel_spectrogram(padded_audio)
        return mel, length, path


dataset = AudioDataset(manifest_path) #change to manifest_path when running full
eval_loader = DataLoader(
    dataset,
    num_workers=4,
    batch_size=1,
    persistent_workers=False,
    pin_memory=(device == "cuda"),
)
print(f"✅ Loaded {len(dataset)} audio files for evaluation.")

# ==========================================================
# Load Whisper backbone and SAE model
# ==========================================================
print("🧠 Loading Whisper + SAE...")
backbone = whisper.load_model("base").to(device).eval()


model = Autoencoder(
    n_latents=latent_dim,
    n_inputs=embedding_dim,
    activation=TopK(k=top_k),
    tied=False,
    normalize=True,
    learning_rate=1e-4,
    l1_weight=l1_weight,
    pool_size=pool_size,
    model=backbone,
)


ckpt = torch.load(sae_checkpoint, map_location=device)


model.load_state_dict(ckpt["state_dict"], strict=False)
model.to(device).eval()

print(f"✅ SAE + Whisper loaded successfully.")
print(f"🔢 SAE config: latents={latent_dim}, top_k={top_k}, pool={pool_size}, l1={l1_weight}")

# ==========================================================
# Inference: extract latents from LJSpeech wav files
# ==========================================================
decoding_options = whisper.DecodingOptions(language="en")

latents_file = Path(f"results/ljspeech_latents_{ckpt_dir}_final2.pkl")
texts_file = Path(f"results/ljspeech_text_{ckpt_dir}_final2.pkl")

if not latents_file.exists():
    all_latents, texts = [], []
    print("🔍 Encoding and collecting latents...")
    for itr, batch in enumerate(tqdm(eval_loader)):
        mels, lens, path = batch
        mels, lens = mels.to(device), lens.to(device)

        with torch.no_grad():
            enc = model.backbone(mels)[0]
            decoded_text = backbone.decode(enc, decoding_options).text
            _, latents, _ = model(enc)

        texts.append(decoded_text)
        all_latents.append(latents[:lens].cpu().numpy().astype(bool))

    print(f"✅ Collected {len(all_latents)} utterances with latent dim {latent_dim}.")
    #with open(latents_file, "wb") as f:
        #pickle.dump(all_latents, f)
    #with open(texts_file, "wb") as f:
        #pickle.dump(texts, f)
else:
    print("✅ Found cached LJSpeech latent/text data.")
    with open(latents_file, "rb") as f:
        all_latents = pickle.load(f)
    with open(texts_file, "rb") as f:
        texts = pickle.load(f)

print("Finished latent extraction.")


# ==========================================================
# Combine with metadata
# ==========================================================
df = pd.read_csv(manifest_path) #change to manifest_path later
df = df.reset_index(names="file_index")
df["sentence"] = texts
df["sentence"] = df["sentence"].str.replace("-", " ")


# ==========================================================
# Load phone-level alignments from TextGrids
# ==========================================================
from textgrid import TextGrid

print("📑 Loading TextGrid alignments from:", textgrid_dir)
aligned_data = {}

for i, row in tqdm(df.iterrows(), total=len(df), desc="Parsing TextGrids"):
    wav_path = Path(row["path"])
    grid_path = Path(textgrid_dir) / (wav_path.stem + ".TextGrid")

    entry = {
        "file": str(wav_path),
        "phones": [],
        "words": [],
        "segments": []
    }

    if not grid_path.exists():
        print(f"⚠️ Missing TextGrid for {wav_path.name}, skipping.")
        aligned_data[i] = entry
        continue

    try:
        tg = TextGrid.fromFile(str(grid_path))
        # Look for common tier names (case-insensitive)
        phone_tier = next((t for t in tg.tiers if "phon" in t.name.lower()), None)
        word_tier = next((t for t in tg.tiers if "word" in t.name.lower()), None)

        segments = []
        if phone_tier:
            for interval in phone_tier.intervals:
                label = interval.mark.strip()
                if label:
                    segments.append({
                        "type": "phone",
                        "label": label,
                        "start": float(interval.minTime),
                        "end": float(interval.maxTime)
                    })
                    entry["phones"].append(label)

        if word_tier:
            for interval in word_tier.intervals:
                label = interval.mark.strip()
                if label:
                    entry["words"].append({
                        "word": label,
                        "start": float(interval.minTime),
                        "end": float(interval.maxTime)
                    })

        entry["segments"] = segments
        aligned_data[i] = entry

    except Exception as e:
        print(f"⚠️ Error reading {grid_path.name}: {e}")
        aligned_data[i] = entry
        continue

# Cache results
#aligned_cache = Path(f"results/ljspeech_textgrid_aligned_{ckpt_dir}.pkl")
#with open(aligned_cache, "wb") as f:
    #pickle.dump(aligned_data, f)

print(f"✅ Loaded TextGrid alignments for {len(aligned_data)} utterances.")


# ==========================================================
# Visualization (character-level activation)
# ==========================================================
def draw_activation(df, stacked, inv_lat, num_samples):
    print(f"🎨 Visualizing latent {inv_lat}...")
    scale_max = np.max(stacked[:, inv_lat])
    print(f"   Max activation scale: {scale_max:.4f}")

    total = 0
    for i in range(len(df)):
        max_act = np.max(all_latents[i][:, inv_lat])
        if max_act < 0.3 * scale_max:
            continue
        if total >= num_samples:
            break

        text_segments, activation_values = [], []
        if "segments" not in aligned_data[i]:
            continue
        for segment in aligned_data[i]["segments"]:
            for char in segment["chars"]:
                if "start" not in char or "end" not in char:
                    continue
                start = int(char["start"] / 0.02)
                end = int(char["end"] / 0.02)
                mean_val = np.mean(all_latents[i][start:end, inv_lat])
                activation_values.append(mean_val)
                text_segments.append(char["char"])

        if not activation_values or np.mean(activation_values) <= 0.01 * scale_max:
            continue

        latent_array = np.array(activation_values)
        normalized = np.clip(latent_array / scale_max, 0, 1)
        r, g, b = (255, 180, 80)  # orange highlight

        html_parts = []
        for text, norm_val in zip(text_segments, normalized):
            alpha = norm_val
            background_color = f"rgba({r},{g},{b},{alpha})"
            text_color = "white" if alpha > 0.4 else "#E0E0E0"
            html_parts.append(
                f'<span style="background-color:{background_color}; color:{text_color};">{text}</span>'
            )

        final_html = "".join(html_parts)
        source = df.iloc[i]["source"]
        html = f"""
        <div style="
            font-family: monospace;
            font-size: 14px;
            white-space: pre-wrap;
            background-color: rgba(25,25,25,0.9);
            border: 1px solid rgba(80,80,80,0.4);
            border-radius: 8px;
            padding: 6px;
            margin: 4px 0;">
            <b style="color:rgba({r},{g},{b},1.0);">Latent {inv_lat}</b><br>
            {final_html}<br>
            <small style="color:#AAAAAA;">Source: {source}</small>
        </div>
        """
        display(HTML(html))
        display(Audio(df.iloc[i]["path"]))
        total += 1

    print(f"   → Displayed {total} samples for latent {inv_lat}\n")


# ==========================================================
# Memory utility
# ==========================================================
def print_memory(tag=""):
    cpu_mem = psutil.virtual_memory().used / 1e9
    gpu_mem = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    print(f"💾 {tag} CPU: {cpu_mem:.2f} GB | GPU: {gpu_mem:.2f} GB")


import numpy as np
from collections import Counter, defaultdict
from tqdm import tqdm
import json, os, re, gc

JSON_PATH = f"results/latent_full_summary_{ckpt_dir}.json"

##############################################################
# JSON utilities
##############################################################

def load_existing_json():
    if os.path.exists(JSON_PATH):
        with open(JSON_PATH, "r", encoding="utf8") as f:
            return json.load(f)
    return {}

def save_json(cache):
    with open(JSON_PATH, "w", encoding="utf8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)

##############################################################
# GLOBAL CACHES
##############################################################
PHONES_BY_UTT = {}
WORD_TIMES_BY_UTT = {}
PHONE_SPANS_BY_UTT = {}

##############################################################
# Normalization helper
##############################################################

def normalize_phone(ph: str) -> str:
    """Remove final stress digit: EY1 -> EY"""
    return re.sub(r"\d$", "", ph)

##############################################################
# PREPROCESS UTTERANCES
##############################################################
def find_shared_supersequence_from_contexts(per_seq_results):
    """
    Find shared contiguous subsequence across full contexts
    (left + seq + right), with sequence-level deduplication:
    Each full context contributes *at most one* vote per subsequence.

    Acceptance:
        • length == 1 → > 75%
        • length == 2 → >= 60%
        • length >= 3 → >= 30% (and >= 3 examples)
    """

    # Build full contexts
    full_contexts = []
    for item in per_seq_results:
        L = item["left"][::-1]   # natural order
        M = item["sequence"]
        R = item["right"]
        full = [*L, *M, *R]
        if full:
            full_contexts.append(tuple(full))

    if not full_contexts:
        return []

    N = len(full_contexts)

    subseq_counts = Counter()

    # =====================================================
    # NEW: DE-DUPLICATE subsequences per context
    # =====================================================
    for fc in full_contexts:
        L = len(fc)
        seen_subseqs = set()      # per-context deduplication

        # generate all contiguous subsequences
        for start in range(L):
            for end in range(start + 1, L + 1):
                subseq = fc[start:end]
                seen_subseqs.add(subseq)

        # Add each subsequence ONCE for this context
        for subseq in seen_subseqs:
            subseq_counts[subseq] += 1

    # Sort subsequences by descending length
    subseqs_by_length = sorted(
        subseq_counts.items(),
        key=lambda x: -len(x[0])
    )

    # =====================================================
    # Acceptance logic
    # =====================================================
    for subseq, count in subseqs_by_length:
        L = len(subseq)

        if L == 1:
            if count >= N * 0.75:
                return list(subseq)

        elif L == 2:
            if count >= N * 0.60:
                return list(subseq)

        else:
            if count >= N * 0.30:
                return list(subseq)

    return []





def preprocess_utterances(aligned_data):
    global PHONES_BY_UTT, WORD_TIMES_BY_UTT, PHONE_SPANS_BY_UTT
    PHONES_BY_UTT = {}
    WORD_TIMES_BY_UTT = {}
    PHONE_SPANS_BY_UTT = {}

    for utt_idx, utt in enumerate(aligned_data.values()):
        # Phones
        phone_spans = []
        for s in utt.get("segments", []):
            if s.get("type") == "phone":
                phone_spans.append((
                    normalize_phone(s["label"]),
                    int(s["start"] / 0.02),
                    int(s["end"] / 0.02),
                    s["start"],
                    s["end"],
                ))
        PHONE_SPANS_BY_UTT[utt_idx] = phone_spans
        PHONES_BY_UTT[utt_idx] = [ph for (ph, *_ ) in phone_spans]

        # Words
        WORD_TIMES_BY_UTT[utt_idx] = [
            (w["word"], w["start"], w["end"])
            for w in utt.get("words", [])
            if w.get("word")
        ]

##############################################################
# LOW-LEVEL EXPANDED CONTEXT FOR SINGLE SEQUENCE
##############################################################

def find_expanded_context(r, max_window=5, abs_threshold=0.60, drop_ratio=0.70):
    """
    Extract stable multi-phone left/right context for **one** target seq.
    Uses r["all_contexts"] and global PHONES_BY_UTT.
    """
    seqs = r.get("top_sequences", [])
    if not seqs:
        return {}

    target_seq = tuple(seqs[0]["sequence"])
    occurrences = [
        x for x in r.get("all_contexts", [])
        if tuple(x["seq"]) == target_seq
    ]
    if not occurrences:
        return {}

    def compute_support(occ_list, k, direction):
        counts = Counter()
        valid = 0

        for item in occ_list:
            utt = item["utt_idx"]
            start = item["global_start"]
            end = item["global_end"]
            phones = PHONES_BY_UTT.get(utt)
            if phones is None:
                continue

            if direction == "left":
                if start - k >= 0:
                    ctx = tuple(phones[start-k:start])
                    counts[ctx] += 1
                    valid += 1
            else:
                if end + 1 + k <= len(phones):
                    ctx = tuple(phones[end+1:end+1+k])
                    counts[ctx] += 1
                    valid += 1

        if valid == 0:
            return {}
        return {ctx: n/valid for ctx, n in counts.items()}

    def expand(direction):
        best_prev = None
        stable_ctx = []
        stable_sup = 0.0

        for k in range(1, max_window+1):
            sup = compute_support(occurrences, k, direction)
            if not sup:
                break

            ctx, val = max(sup.items(), key=lambda x: x[1])

            if k == 1:
                if val < abs_threshold:
                    break
                best_prev = val
                stable_ctx = ctx
                stable_sup = val
                continue

            if val < best_prev * drop_ratio:
                break

            best_prev = val
            stable_ctx = ctx
            stable_sup = val

        return list(stable_ctx), stable_sup

    left_ctx, left_sup = expand("left")
    right_ctx, right_sup = expand("right")

    return {
        "preceding": left_ctx[::-1],             # reverse so nearest phone is last
        "preceding_support": round(left_sup,4),
        "following": right_ctx,
        "following_support": round(right_sup,4),
    }

##############################################################
# UTILITIES FOR SHARED PREFIX/SUFFIX DETECTION
##############################################################

def longest_shared_suffix(seqs, min_count=2):
    """Longest suffix shared by >= min_count sequences."""
    if not seqs:
        return []

    seqs = [tuple(s) for s in seqs]
    max_len = min(len(s) for s in seqs)

    for L in range(max_len, 0, -1):
        counts = Counter(s[-L:] for s in seqs if len(s) >= L)
        suffix, count = counts.most_common(1)[0]
        if count >= min_count:
            return list(suffix)
    return []


def longest_shared_prefix(seqs, min_count=2):
    """Longest prefix shared by >= min_count sequences."""
    if not seqs:
        return []
    seqs = [tuple(s) for s in seqs]
    max_len = min(len(s) for s in seqs)

    for L in range(max_len, 0, -1):
        counts = Counter(s[:L] for s in seqs if len(s) >= L)
        prefix, count = counts.most_common(1)[0]
        if count >= min_count:
            return list(prefix)
    return []

##############################################################
# MULTI-SEQUENCE CONTEXT ANALYSIS (FIXED)
##############################################################

import copy

import copy  # you can keep this import if used elsewhere

def expanded_context_for_sequence(r, seq):
    """
    Compute expanded left/right context for a given sequence, with caching.

    seq: list or tuple of phones.
    Caches the result in r["expanded_cache"] to avoid recomputation.
    """
    key = tuple(seq)
    cache = r.setdefault("expanded_cache", {})

    # If already computed, return from cache
    if key in cache:
        return cache[key]

    # Temporarily override top_sequences for this latent
    old_top = r.get("top_sequences", None)
    r["top_sequences"] = [{"sequence": list(seq)}]

    ctx = find_expanded_context(r)

    # Restore original top_sequences
    r["top_sequences"] = old_top

    # Store in cache
    cache[key] = ctx
    return ctx


def compute_shared_context(left_candidates, right_candidates):
    """
    Determine shared left/right contexts using robust logic:

      For each side:
        • none_count = number of sequences with no context
        • shared = longest shared prefix/suffix across nonempty contexts
        • shared_count = how many sequences truly contain shared
        • A shared context is accepted ONLY IF:
              1) shared_count > none_count        (shared beats empty)
              2) shared_count > total/2           (shared majority)
        Otherwise: no shared context.
    """

    def choose_shared(candidates, use_suffix=True):
        total = len(candidates)
        none_count = sum(1 for c in candidates if not c)
        nonempty = [c for c in candidates if c]

        # If absolutely no non-empty contexts → (none)
        if not nonempty:
            return []

        # Step 1: longest shared prefix/suffix among nonempty contexts
        if use_suffix:
            shared = longest_shared_suffix(nonempty, min_count=2)
        else:
            shared = longest_shared_prefix(nonempty, min_count=2)

        # If no shared pattern → (none)
        if not shared:
            return []

        shared_t = tuple(shared)

        # Step 2: how many candidates ACTUALLY contain this shared prefix/suffix?
        def has_shared(c):
            if not c:
                return False
            L = len(shared_t)
            ct = tuple(c)
            if use_suffix:
                return len(ct) >= L and ct[-L:] == shared_t
            else:
                return len(ct) >= L and ct[:L] == shared_t

        shared_count = sum(has_shared(c) for c in candidates)

        # ================================
        # FINAL ACCEPTANCE RULES
        # ================================
        # Rule A: Shared must beat NONE
        if shared_count <= none_count:
            return []

        # Rule B: Shared must be majority among ALL sequences
        if shared_count <= total / 2:
            return []

        # Passed both → accept
        return shared

    shared_left  = choose_shared(left_candidates,  use_suffix=True)
    shared_right = choose_shared(right_candidates, use_suffix=False)
    return shared_left, shared_right


def multi_sequence_context_analysis(r, top_k=5):
    """
    For the top-K sequences:
      • compute per-sequence expanded L/R context
      • detect shared context using hybrid majority+prefix/suffix rules
    """
    seqs = [ts["sequence"] for ts in r.get("top_sequences", [])[:top_k]]
    if not seqs:
        return {}

    per_seq_results = []
    left_candidates = []
    right_candidates = []

    for seq in seqs:
        ctx = expanded_context_for_sequence(r, seq)
        L = ctx.get("preceding", [])      # reversed inside find_expanded_context
        R = ctx.get("following", [])

        # Save natural-order version of left context for suffix detection
        left_candidates.append(L[::-1] if L else [])
        right_candidates.append(R if R else [])

        per_seq_results.append({
            "sequence": seq,
            "left": L,
            "right": R,
            "left_support": ctx.get("preceding_support", 0.0),
            "right_support": ctx.get("following_support", 0.0),
        })

    # AFTER shared left/right detection:
    shared_left, shared_right = compute_shared_context(left_candidates, right_candidates)

    # NEW: full-window supersequence
    shared_super = find_shared_supersequence_from_contexts(per_seq_results)

    # === NEW LOGIC: Remove supersequence if redundant with shared left/right ===
    if shared_super:
        if shared_super == shared_left or shared_super == shared_right:
            # supersequence adds no new information → discard it
            shared_super = []

    return {
        "per_sequence": per_seq_results,
        "shared_left": shared_left,
        "shared_right": shared_right,
        "shared_supersequence": shared_super,
    }


##############################################################
# PATTERN GUESSER (FIXED)
##############################################################

def guess_latent_pattern(r, top_k=5):
    """
    Heuristic interpretation of a latent:
      1) If there is a clearly dominant top sequence (any length) → phone-based pattern.
      2) Else, if a shared environment exists → environment-based pattern.
      3) Else → latent is diffuse / no pattern.
    """
    seqs = r.get("top_sequences", [])
    if not seqs:
        return "⚠️ No activations detected."

    # -----------------------------
    # 1. Top sequence stats
    # -----------------------------
    top_seq = tuple(seqs[0]["sequence"])
    top_support = seqs[0]["support_value"]
    second_support = seqs[1]["support_value"] if len(seqs) > 1 else 0.0
    margin = top_support - second_support

    # Dominant phone rule:
    #   - ANY length is allowed (monophone or multi-phone)
    #   - >=50% OR >=20 point margin
    strong_phone = (top_support >= 50.0 or margin >= 20.0)

    # -----------------------------
    # 2. Shared environment summary
    # -----------------------------
    multi = r.get("multi_context", {}) or {}
    shared_left  = multi.get("shared_left", [])
    shared_right = multi.get("shared_right", [])
    has_shared_env = bool(shared_left or shared_right)
    shared_super = multi.get("shared_supersequence", [])
    has_shared_super = bool(shared_super)


    seq_str = " ".join(top_seq)

    # =========================================================
    # CASE 1: Strong phone latent → describe the phone (+ env)
    # =========================================================
    if strong_phone:
        # IMPORTANT: explicitly expand context for the dominant phone
        expanded = expanded_context_for_sequence(r, list(top_seq))

        L = expanded.get("preceding", [])
        R = expanded.get("following", [])

        if L or R:
            left  = " ".join(L[::-1]) if L else ""
            right = " ".join(R)       if R else ""

            if L and R:
                return f"Fires on {seq_str} in [{left}] _ [{right}]"
            if L:
                return f"Fires on {seq_str} after [{left}]"
            if R:
                return f"Fires on {seq_str} before [{right}]"

        # No stable environment but strong phone present
        return f"Fires on {seq_str}"

    # CASE 1.5: shared supersequence (multi-phone pattern)
    if has_shared_super:
        return f"Fires on multi-phone pattern [{' '.join(shared_super)}] (supersequence)"


    # =========================================================
    # CASE 2: No strong phone, but clear shared environment
    # =========================================================
    if has_shared_env:
        L = " ".join(shared_left) if shared_left else ""
        R = " ".join(shared_right) if shared_right else ""

        if shared_left and shared_right:
            return f"Fires in [{L}] _ [{R}] context (environment-driven)"
        if shared_left:
            return f"Fires after [{L}] (environment-driven)"
        if shared_right:
            return f"Fires before [{R}] (environment-driven)"

    # =========================================================
    # CASE 3: No clear phone and no clear shared environment
    # =========================================================
    return "⚪ No clear phone or environment pattern (diffuse latent)."


def collect_per_sequence_expanded_contexts(r, top_k=5):
    """
    For each of the top-K sequences, compute expanded left/right context
    and return a clean list for printing.
    Reuses the same cached expanded_context_for_sequence().
    """
    seqs = [ts["sequence"] for ts in r.get("top_sequences", [])[:top_k]]
    results = []

    for seq in seqs:
        ctx = expanded_context_for_sequence(r, seq)
        L = ctx.get("preceding", [])
        R = ctx.get("following", [])
        L_sup = ctx.get("preceding_support", 0.0)
        R_sup = ctx.get("following_support", 0.0)

        results.append({
            "sequence": seq,
            "left": L,
            "right": R,
            "left_support": L_sup,
            "right_support": R_sup,
        })

    return results



##############################################################
# SUMMARY RENDERER 
##############################################################
def render_latent_summary(results, latent_idx, n_words=10):
    if latent_idx not in results:
        return f"❌ Latent {latent_idx} not found."

    r = results[latent_idx]
    lines = []
    append = lines.append

    append(f"=== 🧠 Latent {latent_idx} Summary ===")

    # 1. Top sequences
    append("\n📈 Top phone/n-phone sequences:")
    if r.get("top_sequences"):
        for item in r["top_sequences"]:
            seq_str = " ".join(item["sequence"])
            append(f"  • {seq_str:10s} → {item['count']}")
    else:
        append("  (no sequences found)")

    # 2. Adjacent environments
    append("\n🔹 Most frequent adjacent sequences:")
    combined = []
    for item in r.get("top_environments_before", []):
        seq_str = " ".join(item["sequence"])
        combined.append((f"{item['preceding']} {seq_str}",
                         item["count"],
                         item["support_value"]))
    for item in r.get("top_environments_after", []):
        seq_str = " ".join(item["sequence"])
        combined.append((f"{seq_str} {item['following']}",
                         item["count"],
                         item["support_value"]))

    if combined:
        for seq_text, count_str, support in sorted(combined, key=lambda x: x[2], reverse=True)[:10]:
            append(f"  • {seq_text:25s} ({count_str})")
    else:
        append("  (none)")

    # 3. Word contexts
    append("\n🗣️  Frequent word contexts:")
    words_raw = r.get("words")
    words_detail = r.get("words_detailed")
    if not words_raw or not words_detail:
        append("  (no word contexts found)")
    else:
        for key, summary_count in words_raw.most_common(n_words):
            phones = words_detail[key][0]["phones"]
            n = len(words_detail[key])

            activ_counts = [0]*len(phones)
            prev_word, next_word = None, None
            crosses_left = crosses_right = False

            for ex in words_detail[key]:
                for pos in ex["activated_positions"]:
                    activ_counts[pos] += 1
                if ex["crosses_left"]:
                    crosses_left = True
                    prev_word = ex["prev_word"]
                if ex["crosses_right"]:
                    crosses_right = True
                    next_word = ex["next_word"]

            activ_rate = [c/n for c in activ_counts]
            phone_str = " ".join([f"*{p}*" if a>0.10 else p
                                   for p,a in zip(phones,activ_rate)])

            word_print = key.split("(")[0].strip()
            if crosses_left and prev_word:
                word_print = f"{prev_word} + {word_print}"
            if crosses_right and next_word:
                word_print = f"{word_print} + {next_word}"

            append(f"  • {word_print:20s} ({phone_str}) ({summary_count})")

    # 4. Shared multi-sequence context
    multi = r.get("multi_context")
    if multi:
        append("\n🌐 Shared multi-sequence context:")
        
        L = multi.get("shared_left", [])
        R = multi.get("shared_right", [])
        superseq = multi.get("shared_supersequence", [])

        append(f"   • Shared left:  {' '.join(L) if L else '(none)'}")
        append(f"   • Shared right: {' '.join(R) if R else '(none)'}")

        # NEW: shared supersequence (correct place)
        if superseq:
            append(f"   • Shared supersequence: {' '.join(superseq)}")

    # 5. Expanded context for each top-K phone sequence
    append("\n🌿 Expanded left/right context per sequence:")
    expanded_list = collect_per_sequence_expanded_contexts(r, top_k=10)
    
    if not expanded_list:
        append("   (none)")
    else:
        for info in expanded_list:
            seq_str = " ".join(info["sequence"])
        
            L = " ".join(info["left"][::-1]) if info["left"] else "(none)"
            R = " ".join(info["right"]) if info["right"] else "(none)"
        
            L_sup = info["left_support"]
            R_sup = info["right_support"]
        
            append(f"• Sequence: {seq_str}")
            append(f"    Left:    {L:15s} (support {L_sup})")
            append(f"    Right:   {R:15s} (support {R_sup})\n")

    # 6. Summary guess
    append(f"\n🔍 Summary guess: {guess_latent_pattern(r)}")

    return "\n".join(lines)

##############################################################
# MAIN BATCH SUMMARIZER (WITH multi_context INCLUDED)
##############################################################

def summarize_latents_in_batches(
    all_latents,
    aligned_data,
    batch_size=500,
    activation_threshold=0,
    top_n_sequences=5,
):
    print("🔧 Preprocessing utterances...")
    preprocess_utterances(aligned_data)

    n_latents = all_latents[0].shape[1]
    saved = load_existing_json()

    print(f"🔍 Running batch summary for {n_latents} latents (batch={batch_size})")

    for batch_start in range(0, n_latents, batch_size):
        batch_end = min(batch_start+batch_size, n_latents)
        batch = range(batch_start, batch_end)
        batch_to_compute = [j for j in batch if str(j) not in saved]

        if not batch_to_compute:
            continue

        print(f"\n🟦 Processing batch {batch_start}–{batch_end-1} ({len(batch_to_compute)} latents)")

        batch_results = {
            j: dict(
                phone_sequences=Counter(),
                words=Counter(),
                words_detailed=defaultdict(list),
                environments_before=Counter(),
                environments_after=Counter(),
                all_contexts=[],
            )
            for j in batch_to_compute
        }

        print("Accumulating latents...")
        # PASS 1 — accumulate
        for utt_idx, lat_arr in tqdm(enumerate(all_latents), total=len(all_latents), desc="Accumulating"):
            phones = PHONE_SPANS_BY_UTT.get(utt_idx, [])
            word_times = WORD_TIMES_BY_UTT.get(utt_idx, [])
            word_index = {w: i for i, w in enumerate(word_times)}

            if not phones or lat_arr.ndim != 2:
                continue

            lat_arr_batch = lat_arr[:, batch_to_compute]
            phone_means = np.zeros((len(phones), len(batch_to_compute)), dtype=np.float32)

            for i, (_, s,e, *_ ) in enumerate(phones):
                if e>s and s < lat_arr_batch.shape[0]:
                    seg = lat_arr_batch[s:e]
                    if len(seg)>0:
                        phone_means[i] = seg.mean(axis=0)

            active_mask = phone_means > activation_threshold

            for idx_in_batch, latent_j in enumerate(batch_to_compute):
                active_vec = active_mask[:,idx_in_batch]
                if not np.any(active_vec):
                    continue

                idxs = np.flatnonzero(active_vec)
                splits = np.where(np.diff(idxs)>1)[0]+1
                spans = np.split(idxs, splits)

                r = batch_results[latent_j]

                for span in spans:
                    seq_labels = tuple(phones[k][0] for k in span)
                    start_t, end_t = phones[span[0]][3], phones[span[-1]][4]

                    left = phones[span[0]-1][0] if span[0]>0 else "#"
                    right = phones[span[-1]+1][0] if span[-1] < len(phones)-1 else "#"

                    r["phone_sequences"][seq_labels]+=1
                    r["environments_before"][(seq_labels,left)]+=1
                    r["environments_after"][(seq_labels,right)]+=1

                    r["all_contexts"].append({
                        "seq": seq_labels,
                        "global_start": span[0],
                        "global_end": span[-1],
                        "utt_idx": utt_idx
                    })

                    # word-level detail
                    if word_times:
                        words_spanned = [
                            w for w in word_times
                            if not (w[2] < start_t or w[1] > end_t)
                        ]
                        for w in words_spanned:
                            word_label, ws, we = w
                            full_idx = word_index[w]
                            prev_word = word_times[full_idx-1][0] if full_idx>0 else None
                            next_word = word_times[full_idx+1][0] if full_idx < len(word_times)-1 else None

                            word_phone_idxs = [
                                i for i,p in enumerate(phones)
                                if not (p[4]<ws or p[3]>we)
                            ]
                            word_phones = [phones[i][0] for i in word_phone_idxs]

                            crosses_left  = start_t < ws
                            crosses_right = end_t > we

                            activated_positions = [
                                i for i,gidx in enumerate(word_phone_idxs)
                                if gidx in span
                            ]

                            key = f"{word_label} ({' '.join(word_phones)})"
                            r["words"][key]+=1
                            r["words_detailed"][key].append({
                                "phones": word_phones,
                                "activated_positions": activated_positions,
                                "prev_word": prev_word,
                                "next_word": next_word,
                                "crosses_left": crosses_left,
                                "crosses_right": crosses_right,
                            })

        print("Computing top sequences and environments...")               
        # PASS 2: compute top sequences & environments + multi-context

        for j in tqdm(batch_to_compute, desc="Latent analysis", unit="latent"):
            r = batch_results[j]

            # --------- Top sequences (faster than most_common) ----------
            seq_counts = r["phone_sequences"]
            total_spans = sum(seq_counts.values()) or 1

            top_seq_items = nlargest(
                top_n_sequences,
                seq_counts.items(),
                key=lambda kv: kv[1]
            )

            r["top_sequences"] = [
                {
                    "sequence": seq,
                    "count": f"{cnt} ({round(cnt / total_spans * 100, 2)}%)",
                    "support_value": round(cnt / total_spans * 100, 2),
                }
                for seq, cnt in top_seq_items
            ]

            # --------- Environments BEFORE ----------
            before = r["environments_before"]
            tb = sum(before.values()) or 1
            top_before = nlargest(
                top_n_sequences,
                before.items(),
                key=lambda kv: kv[1]
            )

            r["top_environments_before"] = [
                {
                    "sequence": seq,
                    "preceding": left,
                    "count": f"{cnt} ({round(cnt / tb * 100, 2)}%)",
                    "support_value": round(cnt / tb * 100, 2),
                }
                for (seq, left), cnt in top_before
            ]

            # --------- Environments AFTER ----------
            after = r["environments_after"]
            ta = sum(after.values()) or 1
            top_after = nlargest(
                top_n_sequences,
                after.items(),
                key=lambda kv: kv[1]
            )

            r["top_environments_after"] = [
                {
                    "sequence": seq,
                    "following": right,
                    "count": f"{cnt} ({round(cnt / ta * 100, 2)}%)",
                    "support_value": round(cnt / ta * 100, 2),
                }
                for (seq, right), cnt in top_after
            ]

            # --------- Multi-sequence shared context ----------
            # Uses cached expanded_context_for_sequence internally
            r["multi_context"] = multi_sequence_context_analysis(
                r, top_k=top_n_sequences
            )


        print("Storing summaries...")
        # PASS 3: store summaries
        for j in tqdm(batch_to_compute, desc="Store Summaries", unit="latent"):
            saved[str(j)] = render_latent_summary(batch_results, j)

        save_json(saved)

        del batch_results
        gc.collect()

    print("✅ DONE WITH ALL BATCHES.")
    return saved


summaries = summarize_latents_in_batches(
    all_latents,
    aligned_data,
    batch_size=1000,      # or 1000
    activation_threshold=0.,
    top_n_sequences=10,
)