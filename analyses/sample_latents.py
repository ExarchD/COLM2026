"""
sample_labels.py
────────────────────────────────────────────────────────────────────────────────
GPT has already labeled every latent and saved results to latent_labels.csv.
This script randomly samples 100 of those labeled latents (excluding diffuse)
and saves the subset to latent_labels_sample100.csv for review.

Usage:
    python sample_labels.py

Outputs:
    ./latent_analysis/latent_labels_sample100.csv
"""

import random
import pandas as pd
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
OUTPUT_DIR   = Path("./latent_analysis")
INPUT_CSV    = OUTPUT_DIR / "latent_labels.csv"
OUTPUT_CSV   = OUTPUT_DIR / "latent_labels_sample100.csv"

N_SAMPLE    = 100
RANDOM_SEED = 42    # set None for a different sample each run

# ──────────────────────────────────────────────────────────────────────────────
# Sample
# ──────────────────────────────────────────────────────────────────────────────
print(f"📂 Loading labels from {INPUT_CSV}...")
labels_df = pd.read_csv(INPUT_CSV)
print(f"   {len(labels_df)} labeled latents total")

filtered_df = labels_df[
    (labels_df["category"].str.lower() != "diffuse")
]
print(f"   {len(filtered_df)} latents after filtering (non-diffuse")

rng        = random.Random(RANDOM_SEED)
sample_ids = rng.sample(filtered_df["latent_id"].tolist(), min(N_SAMPLE, len(filtered_df)))

sample_df  = (
    labels_df[labels_df["latent_id"].isin(sample_ids)]
    .sort_values("latent_id")
    .reset_index(drop=True)
)
sample_df.to_csv(OUTPUT_CSV, index=False)

print(f"✅ Sampled {len(sample_df)} latents → {OUTPUT_CSV}")
print("\n🏆 Preview:")
print(sample_df[["latent_id", "label", "confidence", "category"]].head(10).to_string(index=False))