"""
build_morpheme_dict.py
======================
Build a morphological annotation dictionary from Morfessor (segmentation)
and spaCy (POS tagging), saved as a .pkl file for use with
compute_morpheme_precision_recall() in latent_precision_recall.py.

The output dictionary maps lowercase word forms to their POS tag and
ordered list of morpheme segments:

    {
        "truly":  {"pos": "ADV",  "segments": ["tru", "ly"]},
        "fully":  {"pos": "ADV",  "segments": ["ful", "ly"]},
        "folly":  {"pos": "NOUN", "segments": ["folly"]},
        "redo":   {"pos": "VERB", "segments": ["re", "do"]},
        "return": {"pos": "VERB", "segments": ["return"]},
    }

Morfessor is trained on a large English word list (downloaded automatically)
so that its segmentations generalise beyond your corpus vocabulary.

Morpheme matching uses allomorph sets defined in latent_precision_recall.py
(MORPHEME_ALLOMORPHS), so spelling alternations like "ily", "ably", "ally"
are all treated as instances of "ly".

Usage
-----
    # Build from a spans pickle (recommended — only processes words
    # that appear in your corpus):
    python build_morpheme_dict.py \\
        --spans  latent_cache.spans.pkl \\
        --output morpheme_dict.pkl

    # Build from scratch (all words in the training word list):
    python build_morpheme_dict.py \\
        --output morpheme_dict.pkl

    # Re-use a previously saved Morfessor model (skip retraining):
    python build_morpheme_dict.py \\
        --spans       latent_cache.spans.pkl \\
        --morfessor   morfessor_model.pkl \\
        --output      morpheme_dict.pkl

Flags
-----
    --spans       Path to latent_cache.spans.pkl (optional but recommended)
    --morfessor   Path to a saved Morfessor model .pkl (optional; trains
                  from scratch if not provided and saves to the same dir
                  as --output)
    --output      Output path for the morpheme dictionary (default:
                  morpheme_dict.pkl)
    --spacy-model spaCy model name (default: en_core_web_sm)
    --batch-size  spaCy batch size (default: 512)

Dependencies
------------
    pip install morfessor spacy
    python -m spacy download en_core_web_sm
"""

import argparse
import pickle
import urllib.request
from pathlib import Path

from tqdm import tqdm

WORDLIST_URL   = (
    "https://raw.githubusercontent.com/dwyl/english-words/master/words_alpha.txt"
)
WORDLIST_CACHE = Path("words_alpha.txt")


# ===========================================================================
# CLI
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Build morpheme dict from Morfessor + spaCy."
    )
    p.add_argument(
        "--spans", default=None,
        help=(
            "Path to a latent_cache.spans.pkl file.  If provided, only words "
            "that appear in the corpus are annotated (faster, smaller output).  "
            "If omitted, all words in the Morfessor training vocabulary are used."
        ),
    )
    p.add_argument(
        "--morfessor", default=None,
        dest="morfessor_model",
        help=(
            "Path to a previously saved Morfessor model .pkl.  "
            "If not provided, a new model is trained and saved automatically."
        ),
    )
    p.add_argument(
        "--output", default="morpheme_dict.pkl",
        help="Output path for the morpheme dictionary pickle (default: morpheme_dict.pkl)."
    )
    p.add_argument(
        "--spacy-model", default="en_core_web_sm",
        dest="spacy_model",
        help="spaCy model name (default: en_core_web_sm)."
    )
    p.add_argument(
        "--batch-size", type=int, default=512,
        dest="batch_size",
        help="Batch size for spaCy POS tagging (default: 512)."
    )
    return p.parse_args()


# ===========================================================================
# Word list download
# ===========================================================================

def get_wordlist(dest=WORDLIST_CACHE):
    """
    Download a large English word list for Morfessor training if not cached.
    Returns a list of lowercase word strings.
    """
    dest = Path(dest)
    if not dest.exists():
        print(f"⬇️  Downloading word list → '{dest}' ...")
        urllib.request.urlretrieve(WORDLIST_URL, dest)
        print(f"   Download complete ({dest.stat().st_size / 1024:.0f} KB).")
    else:
        print(f"📖 Using cached word list at '{dest}'.")

    with open(dest) as f:
        words = [line.strip().lower() for line in f if line.strip()]
    print(f"   {len(words):,} words in training vocabulary.")
    return words


# ===========================================================================
# Morfessor model
# ===========================================================================

def train_morfessor(wordlist):
    """
    Train a Morfessor BaselineModel on the given word list.
    Returns the trained model.
    """
    try:
        import morfessor
    except ImportError:
        raise ImportError("morfessor is required.  pip install morfessor")

    print(f"🔧 Training Morfessor on {len(wordlist):,} words ...")
    model = morfessor.BaselineModel()
    model.train_online(
        iter((1, w) for w in tqdm(wordlist, desc="Training", unit="word"))
    )
    print("   Training complete.")
    return model


def load_or_train_morfessor(model_path, wordlist):
    """
    Load a saved Morfessor model if available, otherwise train from scratch
    and save to model_path.
    """
    model_path = Path(model_path)
    if model_path.exists():
        print(f"📦 Loading Morfessor model from '{model_path}' ...")
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        print("   Model loaded.")
        return model

    model = train_morfessor(wordlist)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"💾 Morfessor model saved → '{model_path}'.")
    return model


def segment_words(words, model):
    """
    Segment a collection of words using a trained Morfessor model.
    Returns a dict: { word: [segment, ...] }
    """
    print(f"✂️  Segmenting {len(words):,} words ...")
    segmentations = {}
    for word in tqdm(words, desc="Segmenting", unit="word"):
        try:
            segs = model.viterbi_segment(word)[0]
            segmentations[word] = segs
        except Exception:
            segmentations[word] = [word]   # fall back to whole word
    return segmentations


# ===========================================================================
# Corpus word extraction
# ===========================================================================

def get_corpus_words(spans_path):
    """
    Extract the set of unique lowercase word forms from a spans pickle.
    Strips punctuation to normalise words.
    """
    print(f"📦 Loading spans from '{spans_path}' ...")
    with open(spans_path, "rb") as f:
        spans = pickle.load(f)

    words = set()
    for word_list in spans["word_times_by_utt"].values():
        for word, _, _ in word_list:
            w = word.lower().strip('.,!?;:()\'"[]{}-')
            if w:
                words.add(w)

    print(f"   {len(words):,} unique word forms found in corpus.")
    return words


# ===========================================================================
# spaCy POS tagging
# ===========================================================================

def tag_pos(words, spacy_model, batch_size):
    """
    Run spaCy POS tagging over a collection of word forms.
    Returns a dict: { word: coarse_pos_tag }

    Words are tagged in isolation (single-token documents).  This loses
    sentential context but is fast and reliable for unambiguous words.
    """
    try:
        import spacy
    except ImportError:
        raise ImportError("spaCy is required.  pip install spacy")

    print(f"🏷️  Loading spaCy model '{spacy_model}' ...")
    nlp = spacy.load(spacy_model, disable=["parser", "ner", "lemmatizer"])

    pos_map   = {}
    word_list = list(words)

    for i in tqdm(
        range(0, len(word_list), batch_size),
        desc="🏷️  POS tagging",
        unit="batch",
    ):
        batch = word_list[i : i + batch_size]
        docs  = list(nlp.pipe(batch))
        for word, doc in zip(batch, docs):
            if len(doc) > 0:
                pos_map[word] = doc[0].pos_

    return pos_map


# ===========================================================================
# Main
# ===========================================================================

def main():
    args        = parse_args()
    output_path = Path(args.output)

    # ------------------------------------------------------------------
    # Word list for Morfessor training
    # ------------------------------------------------------------------
    wordlist = get_wordlist()

    # ------------------------------------------------------------------
    # Morfessor model — load or train
    # ------------------------------------------------------------------
    if args.morfessor_model is not None:
        morfessor_path = Path(args.morfessor_model)
    else:
        # Save alongside the output dict by default
        morfessor_path = output_path.with_name(
            output_path.stem + "_morfessor.pkl"
        )

    model = load_or_train_morfessor(morfessor_path, wordlist)

    # ------------------------------------------------------------------
    # Determine target word set
    # ------------------------------------------------------------------
    if args.spans is not None:
        target_words = get_corpus_words(args.spans)
    else:
        target_words = set(wordlist)
        print(
            f"   No --spans provided; annotating full training vocabulary "
            f"({len(target_words):,} words)."
        )

    # ------------------------------------------------------------------
    # Segment target words
    # ------------------------------------------------------------------
    segmentations = segment_words(target_words, model)

    # ------------------------------------------------------------------
    # spaCy POS tagging
    # ------------------------------------------------------------------
    pos_map = tag_pos(target_words, args.spacy_model, args.batch_size)

    # ------------------------------------------------------------------
    # Assemble morpheme dict
    # ------------------------------------------------------------------
    morpheme_dict = {}
    for word in target_words:
        segments = segmentations.get(word, [word])
        pos      = pos_map.get(word, "X")   # "X" = unknown/other in spaCy
        morpheme_dict[word] = {
            "pos":      pos,
            "segments": segments,
        }

    print(f"\n✅ Morpheme dict built: {len(morpheme_dict):,} entries.")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(morpheme_dict, f)
    print(f"💾 Saved → '{output_path}'.")

    # ------------------------------------------------------------------
    # Sanity check
    # ------------------------------------------------------------------
    examples = [
        "truly", "fully", "quickly", "folly", "rally",
        "redo", "return", "kindness", "his", "history",
        "effectually", "accurately", "constantly",
    ]
    found = [w for w in examples if w in morpheme_dict]
    if found:
        print("\n🔍 Sample entries:")
        for w in found:
            e = morpheme_dict[w]
            print(f"   {w:<20} pos={e['pos']:<6} segments={e['segments']}")


if __name__ == "__main__":
    main()