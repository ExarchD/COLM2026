# Sparse Autoencoder for Phonetic Feature Discovery in Speech

A research project that trains Sparse Autoencoders (SAEs) on top of [OpenAI Whisper](https://github.com/openai/whisper) encoder representations to extract interpretable, sparse latent factors corresponding to phonetic and linguistic features in speech audio.

---

## Overview

This project applies sparse autoencoder mechanistic interpretability techniques to speech representations. By training an SAE on top of Whisper's frozen encoder, the goal is to discover latent dimensions that selectively activate for specific phonetic units (phones), words, and morphemes — making speech representations more interpretable.

**Pipeline summary**:
1. **Train** a TopK sparse autoencoder on Whisper embeddings
2. **Cache** latent activations for a corpus with phoneme-level alignment
3. **Search** latent space for likely features
4. **Test hypotheses** about which latents correspond to which phonetic units or morphemes
5. **Annotate** latents manually or via GPT-generated labels

---

## Project Structure

```
sparse-autoencoder/
├── SAE_training/
│   ├── train.py            # Main training script
│   ├── model.py            # Autoencoder architecture (PyTorch Lightning)
│   ├── loss.py             # Normalized MSE and L1 loss functions
│   ├── alignment.py        # Forced alignment via Wav2Vec2
│   └── modules/
│       └── utils.py        # Pooling, alignment helpers, visualization
│
├── analyses/
│   ├── build_latent_cache.py       # Extract & cache latent activations (HDF5)
│   ├── build_morpheme_dict.py      # Morphological annotation dictionary
│   ├── latent_precision_recall.py  # Phoneme/morpheme hypothesis testing
│   ├── sample_latents.py           # Sample latents for manual review
│   ├── annotate_latents.py         # Interactive manual annotation tool
│   └── auto-phone-latent-finder.py # Automated phoneme-latent alignment
│
├── manifests/
│   └── sae_analysis_manifest.csv   # Audio corpus metadata
│
└── pyproject.toml
```

---

## Dependencies

**Python**: >=3.9

**Core** (declared in `pyproject.toml`):

| Package | Version | Purpose |
|---|---|---|
| `torch` | >=2.8.0 | Deep learning framework |
| `lightning` | >=2.5.3 | Training orchestration (PyTorch Lightning) |
| `openai-whisper` | >=20250625 | Frozen speech encoder backbone |
| `tensorboard` | >=2.20.0 | Training visualization |
| `rich` | >=14.1.0 | Terminal output formatting |

**Additional** (used across analysis scripts):

| Package | Purpose |
|---|---|
| `numpy`, `pandas` | Data processing |
| `h5py` | HDF5 sparse activation cache |
| `torchaudio` | Audio I/O and resampling |
| `librosa` | Audio loading |
| `transformers` | Wav2Vec2 forced alignment model |
| `nltk` | Text tokenization |
| `spacy` | POS tagging for morpheme analysis |
| `morfessor` | Unsupervised morphological segmentation |
| `textgrid` | Praat TextGrid file parsing |

Install core dependencies:

```bash
pip install -e .
```

Install additional analysis dependencies:

```bash
pip install h5py torchaudio librosa transformers nltk spacy morfessor textgrid
python -m spacy download en_core_web_sm
```

---

## Architecture

### Sparse Autoencoder (`SAE_training/model.py`)

The SAE is implemented as a `LightningModule` with the following structure:

```
Input (512-dim Whisper embedding)
  → Linear encoder  (512 → 16000)
  → latent_bias addition
  → TopK activation  (keeps top-k values, zeros rest)
  → Linear decoder  (16000 → 512)
Output (reconstructed 512-dim embedding)
```

**TopK activation** enforces exactly `k` active latents per sample, guaranteeing sparsity without tuning an L1 penalty coefficient.

**Key hyperparameters**:

| Parameter | Default | Description |
|---|---|---|
| `n_latents` | 16000 | Latent dimension |
| `n_inputs` | 512 | Whisper encoder output dimension |
| `top_k` | 45 | Active latents per sample |
| `l1_weight` | 0 | L1 regularization weight (optional) |
| `pool_size` | 1 | Temporal pooling window (always set to 1 in practice, no frames are averaged) |
| `step_size` | 1 | Pooling stride |
| `learning_rate` | 1e-4 | Adam optimizer LR |
| `tied` | False | Tie encoder/decoder weights |
| `normalize` | False | Apply layer norm before encoding |

### Loss Functions (`SAE_training/loss.py`)

Both losses are normalized per-sample to be scale-invariant:

- **Reconstruction loss**: MSE normalized by input variance
  ```
  ((recon - x)^2).mean(dim=1) / (x^2).mean(dim=1)
  ```
- **Sparsity loss**: L1 norm of latents normalized by input norm
  ```
  latents.abs().sum(dim=1) / x.norm(dim=1)
  ```
- **Total**: `mse_loss + l1_weight * l1_loss`

### Forced Alignment (`SAE_training/alignment.py`)

Maps transcription text to audio frame timestamps using Wav2Vec2 via dynamic programming (CTC trellis backtracking). Supports English, Spanish, and French. Returns phone-level and word-level boundary timestamps with confidence scores.

---

## Usage

### Phase 1: Training

Edit `SAE_training/train.py` to point to your audio manifests (CSV files with a `path` column containing absolute paths to `.wav` files), then run:

```bash
cd SAE_training
python train.py
```

The script iterates over a grid of `top_k` and `latent_dim` values. Checkpoints and TensorBoard logs are saved under:

```
grid_search_new/topk_<k>_latent_<d>_l1_<l>_pool_<p>_base_en/version_N/
```

Monitor training:

```bash
tensorboard --logdir SAE_training/grid_search_new
```

**Training configuration** (inside `train.py`):

```python
top_ks    = [45]      # TopK sparsity values to sweep
latents   = [16000]   # Latent dimensions to sweep
l1        = 0         # L1 weight (0 = TopK only)
pool_size = 1
step_size = 1
backbone  = whisper.load_model("base")   # Frozen Whisper encoder
```

Early stopping uses patience=15 on validation loss, checked every 20% of each epoch.

---

### Phase 2: Build Latent Cache

Extract latent activations for the full corpus and save as a sparse HDF5 file:

```bash
cd analyses
python build_latent_cache.py \
    --sae_checkpoint ../SAE_model/grid_search/.../checkpoints/epoch=9-step=400000.ckpt \
    --manifest ../manifests/sae_analysis_manifest.csv \
    --textgrid_dir ../LJSpeech/textgrids \
    --output latent_cache.h5 \
    --dataset ljspeech \
    --activation binary
```

**Options**:
- `--dataset`: `ljspeech` (TextGrid phone+word alignment) or `full` (word-level forced alignment only)
- `--activation`: `binary` (1 where active) or `raw` (float16 activation values)

**Output HDF5 structure**:

```
/meta/              — n_utterances, n_latents, top_k, dataset, activation_mode
/utterances/utt_N/
    frames          int16[K]    — frame indices where latents fired
    latents         int16[K]    — corresponding latent indices
    values          float16[K]  — (raw mode only) activation values
    n_frames        scalar      — total frames in utterance
    attrs/file_path str         — source audio path
```

Also produces `latent_cache.spans.pkl` — phone/word boundary dicts used for hypothesis testing.

---

### Phase 3: Build Morpheme Dictionary (optional)

Build morphological annotations for testing morpheme hypotheses:

```bash
python build_morpheme_dict.py \
    --spans latent_cache.spans.pkl \
    --output morpheme_dict.pkl
```

Trains a Morfessor model for unsupervised segmentation and uses spaCy for POS tagging. Output maps each word to its POS tag and morpheme segments:

```python
{
    "truly":  {"pos": "ADV",  "segments": ["tru", "ly"]},
    "redo":   {"pos": "VERB", "segments": ["re", "do"]},
}
```

---

### Phase 4: Hypothesis Testing

Test whether specific latents selectively activate for phoneme sequences:

```python
from latent_precision_recall import LatentCache, compute_precision_recall

with LatentCache("latent_cache.h5") as cache:
    # Does latent 42 activate for "L IY" in word-final position?
    result = compute_precision_recall(
        latent_idx=42,
        hypothesis="L IY @ word_final",
        cache=cache
    )
    print(f"Precision: {result['precision']:.3f}")
    print(f"Recall:    {result['recall']:.3f}")
```

**Hypothesis syntax**: `"<PHONE_SEQUENCE> @ <POSITION>"`

| Position flag | Meaning |
|---|---|
| `all_contexts` | Any position |
| `within_word` | Sequence fully inside one word |
| `word_initial` | Sequence starts at a word boundary |
| `word_final` | Sequence ends at a word boundary |
| `word_internal` | Interior of word (not at either boundary) |
| `word_spanning` | Sequence crosses a word boundary |

**Disjunctive hypotheses** (union of multiple patterns):

```python
result = compute_precision_recall(
    latent_idx=42,
    hypothesis=["P @ word_final", "B @ word_final"],
    cache=cache
)
# result["union"] contains combined precision/recall
```

---

### Phase 5: Manual Annotation

Sample latents for manual review:

```bash
python sample_latents.py
# Outputs: latent_labels_sample100.csv
```

Run interactive annotation:

```bash
python annotate_latents.py
```

For each sampled latent, the tool displays:
- GPT-generated label, category, confidence, and explanation
- Top-K sentences where the latent activated (with highlighted activations)
- Prompt: `1` (label correct) or `0` (incorrect)

Progress is saved after each response. Resume any time by re-running. Pass `--reset` to clear all annotations and start over.

---

## Audio Manifest Format

CSV files with the following columns:

| Column | Description |
|---|---|
| `path` | Absolute path to `.wav` file |
| `filename` | Filename only |
| `dataset` | Source dataset (e.g., `ljspeech`) |
| `transcription` | Text content of the utterance |
| `has_profanity` | Boolean filter flag |
| `has_numbers` | Boolean filter flag |

---

## Design Notes

- **Frozen backbone**: Whisper is used only as a feature extractor; its weights are not updated during training.
- **Sparse HDF5 cache**: Latent activations are stored as (frame, latent) index pairs rather than dense matrices, enabling efficient queries over large corpora.
- **Multi-level alignment**: Hypotheses can be tested at the phone, word, or morpheme level, with positional constraints (word-initial, word-final, etc.).
