"""
latent_precision_recall.py
==========================
Precision / recall metrics for SAE latent hypotheses.

Requires files produced by build_latent_cache.py:
    latent_cache.h5        — sparse binary activations
    latent_cache.spans.pkl — phone and word span dicts

Quick start
-----------
    from latent_precision_recall import LatentCache, compute_precision_recall

    cache = LatentCache("latent_cache.h5")   # open once, reuse for all queries

    result = compute_precision_recall(
        latent_idx = 42,
        hypothesis = "L IY @ word_final",
        cache      = cache,
    )
    print(result)
    cache.close()

    # or as a context manager:
    with LatentCache("latent_cache.h5") as cache:
        result = compute_precision_recall(42, "L IY @ word_final", cache)

Disjunctive hypotheses
----------------------
Test "P or B", "one or two", etc. using either syntax — they are equivalent:

List syntax (explicit, allows mixed position flags per member):

    result = compute_precision_recall(
        latent_idx = 42,
        hypothesis = ["P @ word_final", "B @ word_final"],
        cache      = cache,
    )

Inline syntax (compact, bracket group can appear anywhere in the sequence):

    result = compute_precision_recall(
        latent_idx = 42,
        hypothesis = "[P|B] @ word_final",     # bracket at start
        cache      = cache,
    )
    result = compute_precision_recall(
        latent_idx = 42,
        hypothesis = "L [IY|EH] @ word_final", # bracket in middle
        cache      = cache,
    )

Both forms return:
    result["individual"]  -> list of per-hypothesis result dicts
    result["union"]       -> combined result (span is positive if ANY hyp matches)

    print_disjunctive_results(result)

You can also call compute_disjunctive_precision_recall() directly with a list.

Hypothesis syntax
-----------------
    "EY1 @ all_contexts"       single phone, any context
    "EY1 @ word_final"         single phone, word-final only
    "L IY @ word_final"        bigram, word-final only
    "L EH1 T @ within_word"    trigram, fully inside one word

Position flags
--------------
    all_contexts   no constraint (matches everywhere)
    within_word    sequence fully inside one word (any edge position)
    word_initial   within one word AND first phone starts at word boundary
    word_final     within one word AND last phone ends at word boundary
    word_internal  within one word, not at either edge
    word_spanning  crosses at least one word boundary
"""

import pickle
from collections import defaultdict

from tqdm import tqdm
import re
from pathlib import Path

import torch

try:
    import h5py
except ImportError:
    h5py = None


# ===========================================================================
# Position flags
# ===========================================================================

POSITION_FLAGS = frozenset({
    "all_contexts",
    "within_word",
    "word_initial",
    "word_final",
    "word_internal",
    "word_spanning",
    "word_exact",
})


# ===========================================================================
# LatentCache — HDF5 reader with PyTorch-based sparse lookup
# ===========================================================================

class LatentCache:
    """
    Read-only wrapper around the sparse HDF5 activation cache produced by
    build_latent_cache.py.

    The file is kept open for the lifetime of the object so repeated
    queries pay no file-open overhead.  Call .close() when done, or use
    the context-manager form.

    Span dicts (phone_spans_by_utt, word_times_by_utt) are loaded
    automatically from the companion .spans.pkl file.

    Parameters
    ----------
    h5_path       : str or Path
    manifest_path : str or Path, optional
        Path to sae_analysis_manifest.csv.  Required for example sentence
        display.  Only the ljspeech rows are used (dataset == 'ljspeech'),
        in the same order they were processed during cache build.
    device  : str  ('cpu' is recommended; lookups are small)
    preload : bool (default True)
        Load all utterance activation arrays into RAM at init time.
        Eliminates all HDF5 I/O during hypothesis testing (~3.5 GB RAM).
        Set to False if memory is tight; lookups will read from disk instead.
    """

    def __init__(self, h5_path, manifest_path=None, device="cpu", preload=True):
        if h5py is None:
            raise ImportError("h5py is required.  pip install h5py")

        self.h5_path = Path(h5_path)
        self.device  = torch.device(device)

        if not self.h5_path.exists():
            raise FileNotFoundError(
                f"Latent cache not found at '{h5_path}'.\n"
                "Run build_latent_cache.py to create it first."
            )

        self._f = h5py.File(self.h5_path, "r")

        meta                  = self._f["meta"]
        self.n_utterances     = int(meta["n_utterances"][()])
        self.n_latents        = int(meta["n_latents"][()])
        self.top_k            = int(meta["top_k"][()])
        self.created          = meta.attrs.get("created", "unknown")
        self.dataset          = meta.attrs.get("dataset", "ljspeech")
        self.activation_mode  = meta.attrs.get("activation_mode", "binary")

        # Load companion span dicts saved by build_latent_cache.py
        spans_path = self.h5_path.with_suffix(".spans.pkl")
        if not spans_path.exists():
            raise FileNotFoundError(
                f"Span dict not found at '{spans_path}'.\n"
                "Re-run build_latent_cache.py to regenerate it."
            )
        with open(spans_path, "rb") as f:
            spans = pickle.load(f)

        self.phone_spans_by_utt = spans["phone_spans_by_utt"]
        self.word_times_by_utt  = spans["word_times_by_utt"]

        # ------------------------------------------------------------------
        # Load manifest for sentence lookup (optional)
        # ------------------------------------------------------------------
        # utt_idx is the positional index into the ljspeech rows of the
        # manifest, so we store transcriptions as a plain list indexed by
        # that same position.
        self.transcriptions = None
        if manifest_path is not None:
            import pandas as pd
            df = pd.read_csv(manifest_path)
            if self.dataset == "ljspeech":
                df = df[df["dataset"] == "ljspeech"].reset_index(drop=True)
            else:
                df = df.reset_index(drop=True)
            self.transcriptions = df["transcription"].tolist()

        # ------------------------------------------------------------------
        # Option 1: preload all utterance arrays into RAM
        # ------------------------------------------------------------------
        self._ram = None
        if preload:
            print(
                f"LatentCache: loading {self.n_utterances} utterances into RAM "
                f"(this may take a moment)..."
            )
            self._ram = {}
            utt_grp = self._f["utterances"]
            for key in tqdm(utt_grp, desc="Preloading cache", unit="utt",
                            total=len(utt_grp)):
                grp     = utt_grp[key]
                utt_idx = int(key.split("_")[1])
                entry   = (
                    torch.from_numpy(grp["frames"][:].astype("int16")),
                    torch.from_numpy(grp["latents"][:].astype("int16")),
                    int(grp["n_frames"][()]),
                )
                if self.activation_mode == "raw" and "values" in grp:
                    entry = entry + (
                        torch.from_numpy(grp["values"][:]),  # float16
                    )
                self._ram[utt_idx] = entry

        print(
            f"LatentCache: {self.n_utterances} utterances, "
            f"{self.n_latents} latents, top_k={self.top_k}  "
            f"[dataset={self.dataset}  activation={self.activation_mode}  "
            f"created {self.created}]"
            + (" [preloaded]" if preload else " [on-disk]")
        )
        if self.dataset == "full":
            print(
                "   ⚠️  Phone-sequence hypotheses not available for this cache "
                "(full dataset uses word-level alignment only)."
            )

    # ------------------------------------------------------------------
    # Core lookup — PyTorch boolean mask on int16 tensors
    # ------------------------------------------------------------------

    def _load_utt(self, utt_idx):
        """
        Return (frames, latents, n_frames, values_or_None) for utt_idx.
        values is a float16 tensor in raw mode, None in binary mode.
        Reads from RAM if preloaded, otherwise from HDF5.
        """
        if self._ram is not None:
            if utt_idx not in self._ram:
                return None, None, 0, None
            entry = self._ram[utt_idx]
            frames, latents, n_frames = entry[0], entry[1], entry[2]
            values = entry[3].to(self.device) if len(entry) == 4 else None
            return frames.to(self.device), latents.to(self.device), n_frames, values

        key = f"utterances/utt_{utt_idx}"
        if key not in self._f:
            return None, None, 0, None
        grp    = self._f[key]
        values = (
            torch.from_numpy(grp["values"][:]).to(self.device)
            if "values" in grp else None
        )
        return (
            torch.from_numpy(grp["frames"][:]).to(self.device),
            torch.from_numpy(grp["latents"][:]).to(self.device),
            int(grp["n_frames"][()]),
            values,
        )

    def latent_active(self, utt_idx, frame_start, frame_end, latent_idx):
        """
        Return True if latent_idx fired in ANY frame of
        [frame_start, frame_end) for utterance utt_idx.
        """
        frames, latents, n_frames, _ = self._load_utt(utt_idx)
        if frames is None:
            return False

        frame_end   = min(frame_end,   n_frames)
        frame_start = min(frame_start, frame_end)
        if frame_start >= frame_end:
            return False

        fs = torch.tensor(frame_start, dtype=torch.int16, device=self.device)
        fe = torch.tensor(frame_end,   dtype=torch.int16, device=self.device)
        li = torch.tensor(latent_idx,  dtype=torch.int16, device=self.device)

        mask = (frames >= fs) & (frames < fe) & (latents == li)
        return bool(mask.any().item())


    def latent_active_batch(self, utt_idx, spans, latent_idx):
        """
        Given a list of (frame_start, frame_end) tuples for a single
        utterance, return a list of bools indicating whether latent_idx
        fired in each span.

        Uses RAM cache when preloaded (option 1), otherwise reads HDF5
        once per utterance (option 4).  Either way: one array load per
        utterance regardless of how many spans it contains.
        """
        frames, latents, n_frames, _ = self._load_utt(utt_idx)
        if frames is None:
            return [False] * len(spans)

        # Pre-filter to only frames where this latent fired
        li            = torch.tensor(latent_idx, dtype=torch.int16, device=self.device)
        active_frames = frames[latents == li]   # (M,) where M <= top_k * n_frames

        results = []
        for frame_start, frame_end in spans:
            fe = min(frame_end, n_frames)
            fs = min(frame_start, fe)
            if fs >= fe or active_frames.numel() == 0:
                results.append(False)
                continue
            fs_t = torch.tensor(fs, dtype=torch.int16, device=self.device)
            fe_t = torch.tensor(fe, dtype=torch.int16, device=self.device)
            results.append(
                bool(((active_frames >= fs_t) & (active_frames < fe_t)).any().item())
            )

        return results

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __repr__(self):
        return (
            f"LatentCache('{self.h5_path.name}', "
            f"{self.n_utterances} utts, {self.n_latents} latents)"
        )


# ===========================================================================
# Hypothesis parsing
# ===========================================================================

def normalize_phone(ph):
    """Strip trailing stress digit: EY1 -> EY."""
    return re.sub(r"\d$", "", ph)


def parse_hypothesis(hypothesis, normalize=False):
    """
    Parse "L IY @ word_final" -> (["L", "IY"], "word_final").
    Raises ValueError for unknown position flags.
    Only accepts a plain (non-disjunctive) string.  For inline disjunction
    or list syntax use parse_hypothesis_or_disjunction().
    """
    if "@" in hypothesis:
        phone_part, pos_part = hypothesis.split("@", 1)
        position = pos_part.strip()
        if position not in POSITION_FLAGS:
            raise ValueError(
                f"Unknown position flag '{position}'. "
                f"Valid: {sorted(POSITION_FLAGS)}"
            )
    else:
        phone_part = hypothesis
        position   = "all_contexts"

    phones = phone_part.strip().split()
    if normalize:
        phones = [normalize_phone(p) for p in phones]
    if not phones:
        raise ValueError("Hypothesis contains no phones.")

    return phones, position


def _is_disjunction_bracket(inner):
    """
    Return True if the contents of a [...] group should be treated as a
    phone-disjunction rather than a regex character class or group modifier.

    A disjunction bracket:
      - contains at least one '|'
      - does NOT contain regex metacharacters: ? : backslash ^ $ . * + ( )
        (these strongly suggest a regex construct like (?:...) or [\\s-])

    This lets regexes like r"(?:foo|bar)" and r"[\\s-]" pass through
    expand_inline_disjunction unchanged.
    """
    REGEX_META = set("?:\\^$.*+()")
    return "|" in inner and not any(c in REGEX_META for c in inner)


def expand_inline_disjunction(hypothesis):
    """
    Expand an inline disjunctive hypothesis string into a list of plain strings.

    Bracket groups may appear ANYWHERE in the phone part (before the @),
    including the middle or end of a sequence, and multiple bracket groups
    in one string are supported (cross-product expansion).

    A bracket group is only treated as a disjunction if its contents look like
    phone alternatives (e.g. "[P|B]", "[L IY|L EH1]") rather than regex
    constructs (e.g. "(?:foo|bar)", "[\\s-]").  Specifically, a group is
    treated as a disjunction only if it contains "|" and no regex metacharacters
    (? : backslash ^ $ . * + ( )).  Everything else passes through unchanged.

    Syntax
    ------
    Each bracket group has the form  [alt1|alt2|...]  where each alternative
    is one or more whitespace-separated phone tokens.  The bracket group is
    treated as a single slot in the sequence.

    The position flag (everything from @ onward) is shared by all expansions.

    Examples
    --------
    "[P|B] @ word_final"            -> ["P @ word_final",     "B @ word_final"]
    "L [IY|EH] @ word_final"        -> ["L IY @ word_final",  "L EH @ word_final"]
    "[L|R] [IY|EH] @ word_final"    -> ["L IY @ word_final",  "L EH @ word_final",
                                         "R IY @ word_final",  "R EH @ word_final"]
    "[L IY|L EH1] @ word_final"     -> ["L IY @ word_final",  "L EH1 @ word_final"]
    "[P|B]"                         -> ["P", "B"]
    "EY1 @ word_final"              -> ["EY1 @ word_final"]   (no-op, no brackets)
    r"(?:foo|bar) @ all_contexts"   -> [r"(?:foo|bar) @ all_contexts"]  (no-op, regex)

    Returns
    -------
    list[str] — length >= 1.  Length == 1 means no disjunction (plain string
    returned unchanged).

    Raises
    ------
    ValueError if a genuine disjunction bracket group is malformed (empty
    alternatives or only one alternative).
    """
    from itertools import product as _product

    hypothesis = hypothesis.strip()

    # Fast path: no brackets at all
    if "[" not in hypothesis:
        return [hypothesis]

    # Split off the position flag so we only tokenise the phone part.
    if "@" in hypothesis:
        phone_part, pos_part = hypothesis.split("@", 1)
        pos_suffix = "@ " + pos_part.strip()
    else:
        phone_part = hypothesis
        pos_suffix = ""

    # Tokenise the phone part into a list of "slots".
    # Each slot is a list of alternatives (len > 1 for disjunction brackets,
    # len == 1 for plain tokens or pass-through regex brackets).
    slots = []
    i = 0
    phone_part = phone_part.strip()
    found_disjunction = False

    while i < len(phone_part):
        if phone_part[i] == "[":
            close = phone_part.find("]", i)
            if close == -1:
                # Unclosed bracket — only an error if it looks like a disjunction
                inner_so_far = phone_part[i + 1:]
                if _is_disjunction_bracket(inner_so_far):
                    raise ValueError(
                        f"Unclosed '[' in inline disjunction: {hypothesis!r}"
                    )
                # Otherwise treat the rest as a plain token
                chunk = phone_part[i:].strip()
                if chunk:
                    slots.append([chunk])
                break

            inner = phone_part[i + 1 : close]

            if _is_disjunction_bracket(inner):
                # Genuine phone disjunction group
                members = [m.strip() for m in inner.split("|")]
                if any(m == "" for m in members):
                    raise ValueError(
                        f"Empty alternative in inline disjunction: {hypothesis!r}"
                    )
                if len(members) < 2:
                    raise ValueError(
                        f"Bracket group must have at least two alternatives "
                        f"separated by '|': {hypothesis!r}"
                    )
                slots.append(members)
                found_disjunction = True
            else:
                # Regex construct — treat the whole [...] as a single opaque token
                slots.append([phone_part[i : close + 1]])

            i = close + 1
        else:
            # Collect a run of non-bracket characters and split into tokens
            j = phone_part.find("[", i)
            chunk = phone_part[i : j if j != -1 else None].strip()
            if chunk:
                for token in chunk.split():
                    slots.append([token])
            i = j if j != -1 else len(phone_part)

    if not slots or not found_disjunction:
        return [hypothesis]

    # Cross-product over all slots
    combos  = list(_product(*slots))
    results = []
    for combo in combos:
        phone_str = " ".join(combo)
        results.append(f"{phone_str} {pos_suffix}".strip() if pos_suffix else phone_str)

    return results if len(results) > 1 else [hypothesis]


def parse_hypothesis_or_disjunction(hypothesis, normalize=False):
    """
    Unified parser that accepts any of the three hypothesis forms:

        str  (plain)        "EY1 @ word_final"
        str  (inline disj.) "[P|B] @ word_final"
        list[str]           ["P @ word_final", "B @ word_final"]

    Returns
    -------
    (is_disjunctive, items)

    where items is always a list[str] of plain hypothesis strings
    (already validated by parse_hypothesis).

        is_disjunctive=False  ->  items has exactly one element
        is_disjunctive=True   ->  items has two or more elements

    Raises ValueError / TypeError for malformed input.
    """
    if isinstance(hypothesis, str):
        items = expand_inline_disjunction(hypothesis)
    elif isinstance(hypothesis, (list, tuple)):
        if len(hypothesis) == 0:
            raise ValueError("hypothesis list must not be empty.")
        items = list(hypothesis)
    else:
        raise TypeError(
            f"hypothesis must be a str or list[str], got {type(hypothesis).__name__!r}"
        )

    # Validate every member via the existing parser (raises on bad flags/phones)
    for item in items:
        parse_hypothesis(item, normalize=normalize)

    is_disjunctive = len(items) > 1
    return is_disjunctive, items

    """
    Parse "L IY @ word_final" -> (["L", "IY"], "word_final").
    Raises ValueError for unknown position flags.
    """
    if "@" in hypothesis:
        phone_part, pos_part = hypothesis.split("@", 1)
        position = pos_part.strip()
        if position not in POSITION_FLAGS:
            raise ValueError(
                f"Unknown position flag '{position}'. "
                f"Valid: {sorted(POSITION_FLAGS)}"
            )
    else:
        phone_part = hypothesis
        position   = "all_contexts"

    phones = phone_part.strip().split()
    if normalize:
        phones = [normalize_phone(p) for p in phones]
    if not phones:
        raise ValueError("Hypothesis contains no phones.")

    return phones, position


# ===========================================================================
# Word-position classifier
# ===========================================================================

def classify_position(time_start, time_end, utt_idx, word_times_by_utt,
                      tol=0.01):
    """
    Classify where a phone-sequence span sits relative to word boundaries.

    Returns one of:
        "word_initial"  within one word, span starts at the word's start
        "word_final"    within one word, span ends at the word's end
        "word_internal" within one word, not at either edge
        "within_word"   spans the whole word (initial AND final)
        "word_spanning" crosses a word boundary, or no word tier available

    tol : alignment jitter tolerance in seconds (default 10 ms).
    """
    words = word_times_by_utt.get(utt_idx, [])
    if not words:
        return "word_spanning"

    overlapping = [
        w for w in words
        if w[1] + tol < time_end and w[2] - tol > time_start
    ]

    if len(overlapping) != 1:
        return "word_spanning"

    w_start, w_end = overlapping[0][1], overlapping[0][2]
    is_initial = time_start <= w_start + tol
    is_final   = time_end   >= w_end   - tol

    if is_initial and is_final:
        return "within_word"
    if is_initial:
        return "word_initial"
    if is_final:
        return "word_final"
    return "word_internal"


def position_matches(classified, required):
    if required == "all_contexts":
        return True
    if required == "word_spanning":
        return classified == "word_spanning"
    if required == "within_word":
        return classified in {
            "word_initial", "word_final", "word_internal", "within_word"
        }
    if required == "word_exact":       
        return classified == "within_word"
    return classified == required


# ===========================================================================
# Span builder
# ===========================================================================

def get_all_phone_spans(phone_spans_by_utt, word_times_by_utt,
                        hypothesis_phones, position, normalize=False):
    """
    Walk every utterance and return a flat list of span dicts.

    Each dict has:
        utt_idx, frame_start, frame_end, time_start, time_end, is_hypothesis

    Rules
    -----
    - Every contiguous occurrence of hypothesis_phones is ONE span covering
      the full sequence frame range.
    - is_hypothesis=True only when the occurrence satisfies the position
      constraint; occurrences that fail are emitted with is_hypothesis=False.
    - Phone positions consumed by a match are NOT re-emitted individually.
    - Every remaining phone becomes its own span with is_hypothesis=False.
    """
    hyp = hypothesis_phones
    k   = len(hyp)
    all_spans = []

    for utt_idx, phone_list in phone_spans_by_utt.items():
        n = len(phone_list)

        match_starts = {}
        for i in range(n - k + 1):
            window = phone_list[i : i + k]
            labels = [
                normalize_phone(p[0]) if normalize else p[0]
                for p in window
            ]
            if labels != hyp:
                continue

            t_start = window[0][3]
            t_end   = window[-1][4]
            pos     = classify_position(
                t_start, t_end, utt_idx, word_times_by_utt
            )
            match_starts[i] = {
                "utt_idx":       utt_idx,
                "frame_start":   window[0][1],
                "frame_end":     window[-1][2],
                "time_start":    t_start,
                "time_end":      t_end,
                "is_hypothesis": position_matches(pos, position),
            }

        consumed = set()
        for start in match_starts:
            for offset in range(k):
                consumed.add(start + offset)

        emitted = set()
        i = 0
        while i < n:
            if i in match_starts and i not in emitted:
                all_spans.append(match_starts[i])
                emitted.add(i)
                i += k
            elif i in consumed:
                i += 1
            else:
                p = phone_list[i]
                all_spans.append({
                    "utt_idx":       utt_idx,
                    "frame_start":   p[1],
                    "frame_end":     p[2],
                    "time_start":    p[3],
                    "time_end":      p[4],
                    "is_hypothesis": False,
                })
                i += 1

    return all_spans


def get_all_word_spans(word_times_by_utt, hypothesis_str, position, regex=False):
    """
    Build spans from word-level alignments (used for --dataset full).

    The hypothesis string is matched against each word's cleaned text.

    Plain matching (regex=False)
    ----------------------------
        word_final     — word ends with hypothesis (case-insensitive)
        word_initial   — word starts with hypothesis (case-insensitive)
        within_word    — word contains hypothesis anywhere
        word_internal  — word contains hypothesis, not at either edge
        word_spanning  — never matches
        all_contexts   — word contains hypothesis anywhere

    Regex matching (regex=True)
    ---------------------------
    The hypothesis string is compiled as a case-insensitive pattern.
    Position flags map to anchored regex searches on the cleaned word:

        all_contexts   — re.search(pattern, word)           match anywhere
        word_initial   — re.match(pattern, word)            anchored at start
        word_final     — re.search(pattern + "$", word)     anchored at end
        within_word    — re.search(pattern, word)           match anywhere
        word_internal  — re.search(pattern, word) AND not at either edge
        word_spanning  — never matches

    Each word becomes ONE span.  The frame range is derived from the
    word's time boundaries using the standard 0.02s-per-frame rate.
    Non-matching words are emitted with is_hypothesis=False.
    """
    all_spans = []

    if regex:
        pat     = re.compile(hypothesis_str, re.IGNORECASE)
        pat_end = re.compile(hypothesis_str + r"$", re.IGNORECASE)

        for utt_idx, word_list in word_times_by_utt.items():
            for word, t_start, t_end in word_list:
                w           = word.strip('.,!?;:()\'"[]{}-')
                frame_start = int(t_start / 0.02)
                frame_end   = int(t_end   / 0.02)

                if position == "word_spanning":
                    is_hyp = False
                elif position == "word_initial":
                    is_hyp = bool(pat.match(w))
                elif position == "word_final":
                    is_hyp = bool(pat_end.search(w))
                elif position == "word_internal":
                    is_hyp = (
                        bool(pat.search(w))
                        and not bool(pat.match(w))
                        and not bool(pat_end.search(w))
                    )
                else:   # all_contexts, within_word
                    is_hyp = bool(pat.search(w))

                all_spans.append({
                    "utt_idx":       utt_idx,
                    "frame_start":   frame_start,
                    "frame_end":     frame_end,
                    "time_start":    t_start,
                    "time_end":      t_end,
                    "is_hypothesis": is_hyp,
                })

    else:
        hyp = hypothesis_str.lower().strip()

        for utt_idx, word_list in word_times_by_utt.items():
            for word, t_start, t_end in word_list:
                w           = word.lower().strip('.,!?;:()\'"[]{}-')
                frame_start = int(t_start / 0.02)
                frame_end   = int(t_end   / 0.02)

                if position == "word_final":
                    is_hyp = w.endswith(hyp)
                elif position == "word_initial":
                    is_hyp = w.startswith(hyp)
                elif position == "word_internal":
                    is_hyp = (hyp in w) and (not w.startswith(hyp)) and (not w.endswith(hyp))
                elif position == "within_word":
                    is_hyp = hyp in w
                elif position == "all_contexts":
                    is_hyp = hyp in w
                else:   # word_spanning
                    is_hyp = False

                all_spans.append({
                    "utt_idx":       utt_idx,
                    "frame_start":   frame_start,
                    "frame_end":     frame_end,
                    "time_start":    t_start,
                    "time_end":      t_end,
                    "is_hypothesis": is_hyp,
                })

    return all_spans

# ===========================================================================
# ANSI colours
# ===========================================================================

_ANSI = {
    "reset":  "\033[0m",
    "bold":   "\033[1m",
    "TP":     "\033[1;32m",   # bold green
    "FP":     "\033[1;31m",   # bold red
    "FN":     "\033[1;33m",   # bold yellow
    "TN":     "\033[1;34m",   # bold blue
}

_CATEGORY_LABEL = {
    "TP": "TP  (hyp ✓, latent ✓)",
    "FP": "FP  (hyp ✗, latent ✓)",
    "FN": "FN  (hyp ✓, latent ✗)",
    "TN": "TN  (hyp ✗, latent ✗)",
}


def _highlight_word(sentence, word, color_code):
    """
    Wrap the first case-insensitive occurrence of `word` in `sentence`
    with ANSI colour codes.  Returns the modified string.
    """
    pattern = re.compile(re.escape(word), re.IGNORECASE)
    return pattern.sub(
        lambda m: f"{color_code}{m.group(0)}{_ANSI['reset']}",
        sentence,
        count=1,
    )


def _find_word_for_span(time_start, time_end, word_times, tol=0.02):
    """
    Return the word label whose time boundaries best overlap the span.
    Falls back to the word with maximum overlap if none fully contains it.
    """
    best_word   = None
    best_overlap = 0.0
    for word, ws, we in word_times:
        overlap = max(0.0, min(time_end, we) - max(time_start, ws))
        if overlap > best_overlap:
            best_overlap = overlap
            best_word    = word
    return best_word


def print_examples(result, cache, n=5):
    """
    Print up to `n` highlighted example sentences for each of the four
    categories (TP, FP, FN, TN).

    Parameters
    ----------
    result : dict   returned by compute_precision_recall(..., return_examples=True)
    cache  : LatentCache  must have been opened with manifest_path set
    n      : int    max examples per category (default 5)
    """
    if cache.transcriptions is None:
        print("⚠️  No transcriptions available. "
              "Open LatentCache with manifest_path= to enable examples.")
        return

    examples = result.get("examples")
    if examples is None:
        print("⚠️  No examples in result. "
              "Call compute_precision_recall with n_examples=N (e.g. n_examples=10).")
        return

    for cat in ("TP", "FP", "FN", "TN"):
        color  = _ANSI[cat]
        label  = _CATEGORY_LABEL[cat]
        spans  = examples[cat][:n]

        header_line = f"{color}{_ANSI['bold']}{label}{_ANSI['reset']}  ({len(examples[cat])} total, showing {len(spans)})"
        print("\n" + header_line)
        print("─" * 60)

        if not spans:
            print("  (none)")
            continue

        for span in spans:
            utt_idx    = span["utt_idx"]
            time_start = span["time_start"]
            time_end   = span["time_end"]

            # Get transcription
            if utt_idx >= len(cache.transcriptions):
                sentence = f"[utt {utt_idx} — transcription not available]"
            else:
                sentence = str(cache.transcriptions[utt_idx])

            # Find the word that best covers the span
            word_times = cache.word_times_by_utt.get(utt_idx, [])
            word = _find_word_for_span(time_start, time_end, word_times)

            if word:
                sentence = _highlight_word(sentence, word, color)

            print(f"  utt {utt_idx:>5}: {sentence}")

    print()


# ===========================================================================
# Core metric
# ===========================================================================

def compute_precision_recall(latent_idx, hypothesis, cache, normalize=False, progress=True, n_examples=0, regex=False):
    """
    Compute precision, recall, and F1 for one latent x one hypothesis.

    The `hypothesis` argument accepts three forms:

        str  (plain)        "EY1 @ word_final"
        str  (inline disj.) "[P|B] @ word_final"
        list[str]           ["P @ word_final", "B @ word_final"]

    For plain strings the return value is a flat result dict (original
    behaviour, unchanged).  For disjunctive inputs (list or inline) the
    return value is a disjunctive result dict with keys "individual" and
    "union" — identical to calling compute_disjunctive_precision_recall()
    directly.

    Parameters
    ----------
    latent_idx : int
    hypothesis : str or list[str]
        See above.
    cache      : LatentCache
        Provides HDF5 activation data AND phone/word span dicts.
    normalize        : bool — strip stress digits before matching
    progress         : bool — show a tqdm progress bar (default True)
    n_examples : int — number of example spans to collect per category
                   (TP, FP, FN, TN) for use with print_examples().
                   Default 0 (no examples collected, keeps result small).
                   Set e.g. n_examples=10 to capture up to 10 per category.

    Returns
    -------
    For a plain hypothesis:
        dict with keys: precision, recall, f1, tp, fp, fn,
                        n_hypothesis_spans, n_active_spans, n_total_spans,
                        hypothesis_phones, position
    For a disjunctive hypothesis:
        dict with keys: "individual" (list[dict]), "union" (dict)
    """
    # --- auto-dispatch for disjunctive inputs ---
    is_disj, items = parse_hypothesis_or_disjunction(hypothesis, normalize=normalize)
    if is_disj:
        return compute_disjunctive_precision_recall(
            latent_idx = latent_idx,
            hypotheses = items,
            cache      = cache,
            normalize  = normalize,
            progress   = progress,
            n_examples = n_examples,
            regex      = regex,
        )

    # --- single hypothesis path (original logic) ---
    hypothesis = items[0]   # guaranteed plain string after parse above
    hyp_phones, position = parse_hypothesis(hypothesis, normalize=normalize)

    if getattr(cache, "dataset", "ljspeech") == "full":
        # Full dataset: no phone tier — match hypothesis string against words
        hyp_str = " ".join(hyp_phones)   # re-join in case multi-token
        spans = get_all_word_spans(
            cache.word_times_by_utt,
            hyp_str,
            position,
            regex=regex,
        )
    else:
        spans = get_all_phone_spans(
            cache.phone_spans_by_utt,
            cache.word_times_by_utt,
            hyp_phones,
            position,
            normalize=normalize,
        )

    # Group spans by utterance so we load each utterance's HDF5 arrays once
    by_utt = defaultdict(list)
    for span in spans:
        by_utt[span["utt_idx"]].append(span)

    tp = fp = fn = 0
    _collect = n_examples > 0
    examples = {"TP": [], "FP": [], "FN": [], "TN": []}
    hyp_str  = " ".join(hyp_phones)
    utt_iter = tqdm(
        by_utt.items(),
        total       = len(by_utt),
        desc        = f"latent {latent_idx} | {hyp_str} @ {position}",
        unit        = "utt",
        disable     = not progress,
    )
    for utt_idx, utt_spans in utt_iter:
        frame_ranges = [(s["frame_start"], s["frame_end"]) for s in utt_spans]
        active_flags = cache.latent_active_batch(utt_idx, frame_ranges, latent_idx)

        for span, active in zip(utt_spans, active_flags):
            is_hyp = span["is_hypothesis"]
            if   is_hyp and     active:
                tp += 1
                if _collect and len(examples["TP"]) < n_examples:
                    examples["TP"].append(span)
            elif is_hyp and not active:
                fn += 1
                if _collect and len(examples["FN"]) < n_examples:
                    examples["FN"].append(span)
            elif not is_hyp and active:
                fp += 1
                if _collect and len(examples["FP"]) < n_examples:
                    examples["FP"].append(span)
            else:
                if _collect and len(examples["TN"]) < n_examples:
                    examples["TN"].append(span)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )

    out = {
        "precision":          round(precision, 4),
        "recall":             round(recall,    4),
        "f1":                 round(f1,        4),
        "tp":                 tp,
        "fp":                 fp,
        "fn":                 fn,
        "n_hypothesis_spans": tp + fn,
        "n_active_spans":     tp + fp,
        "n_total_spans":      len(spans),
        "hypothesis_phones":  hyp_phones,
        "position":           position,
    }
    if _collect:
        out["examples"] = examples
    return out


# ===========================================================================
# Disjunctive hypothesis evaluation  (NEW)
# ===========================================================================

def _build_union_spans(hypotheses, cache, normalize=False, regex=False):
    """
    Build a merged span list for a disjunctive hypothesis.

    Strategy
    --------
    For each hypothesis in the list, generate its span set independently.
    Spans from different hypotheses may cover the same underlying phones
    (e.g. both "P @ word_final" and "B @ word_final" produce spans at every
    phone position, tagging different positions as is_hypothesis=True).

    We merge by (utt_idx, frame_start, frame_end):
    - If ANY individual hypothesis marks a span True, the union span is True.
    - Spans that appear only as background (is_hypothesis=False) in every
      hypothesis are kept once as False.

    This ensures:
    - No double-counting of activations across hypotheses.
    - TN count is sensible (spans that matched no hypothesis at all).

    Returns
    -------
    list of span dicts with is_hypothesis reflecting the union condition.
    """
    is_full = getattr(cache, "dataset", "ljspeech") == "full"

    # Collect per-hypothesis span lists; key each span by its identity tuple.
    # Use an ordered dict so we preserve a stable span ordering.
    merged = {}   # (utt_idx, frame_start, frame_end) -> span dict

    for hypothesis in hypotheses:
        hyp_phones, position = parse_hypothesis(hypothesis, normalize=normalize)

        if is_full:
            hyp_str = " ".join(hyp_phones)
            spans = get_all_word_spans(
                cache.word_times_by_utt, hyp_str, position, regex=regex
            )
        else:
            spans = get_all_phone_spans(
                cache.phone_spans_by_utt,
                cache.word_times_by_utt,
                hyp_phones,
                position,
                normalize=normalize,
            )

        for span in spans:
            key = (span["utt_idx"], span["frame_start"], span["frame_end"])
            if key not in merged:
                # First time we see this span: store a copy.
                merged[key] = dict(span)
            else:
                # Already seen: upgrade to True if this hypothesis says True.
                if span["is_hypothesis"]:
                    merged[key]["is_hypothesis"] = True

    return list(merged.values())


def compute_disjunctive_precision_recall(
    latent_idx,
    hypotheses,
    cache,
    normalize   = False,
    progress    = True,
    n_examples  = 0,
    regex       = False,
):
    """
    Compute precision/recall for a disjunctive (OR) set of hypotheses.

    For each hypothesis in `hypotheses`, an individual result is computed
    (equivalent to calling compute_precision_recall separately).  A union
    result is also computed: a span is positive if it satisfies ANY of the
    individual hypotheses.

    Parameters
    ----------
    latent_idx  : int
    hypotheses  : list[str]
        Each element follows the normal hypothesis syntax, e.g.:
            ["P @ word_final", "B @ word_final"]
            ["one @ all_contexts", "two @ all_contexts"]
    cache       : LatentCache
    normalize   : bool   strip stress digits before matching
    progress    : bool   show tqdm progress bars
    n_examples  : int    examples to collect per category (0 = none)

    Returns
    -------
    dict with keys:
        "individual" : list[dict]   — one result dict per hypothesis,
                                      with "hypothesis" key added
        "union"      : dict         — combined result over the disjunction,
                                      with "hypotheses" key (list) added
    """
    if not hypotheses:
        raise ValueError("hypotheses list must not be empty.")
    # Accept pre-validated list (from compute_precision_recall dispatch) or
    # validate now if called directly.
    for h in hypotheses:
        if not isinstance(h, str):
            raise TypeError(
                f"Each hypothesis must be a str, got {type(h).__name__!r}"
            )

    # ------------------------------------------------------------------
    # 1. Individual results (reuse existing function, suppress progress
    #    bars if the caller asked for silence, otherwise show one per hyp)
    # ------------------------------------------------------------------
    individual_results = []
    for hypothesis in hypotheses:
        result = compute_precision_recall(
            latent_idx = latent_idx,
            hypothesis = hypothesis,
            cache      = cache,
            normalize  = normalize,
            progress   = progress,
            n_examples = n_examples,
            regex      = regex,
        )
        result["hypothesis"] = hypothesis
        individual_results.append(result)

    # ------------------------------------------------------------------
    # 2. Union span set
    # ------------------------------------------------------------------
    union_spans = _build_union_spans(hypotheses, cache, normalize=normalize, regex=regex)

    by_utt = defaultdict(list)
    for span in union_spans:
        by_utt[span["utt_idx"]].append(span)

    hyp_label = " | ".join(hypotheses)
    tp = fp = fn = 0
    _collect  = n_examples > 0
    examples  = {"TP": [], "FP": [], "FN": [], "TN": []}

    utt_iter = tqdm(
        by_utt.items(),
        total   = len(by_utt),
        desc    = f"latent {latent_idx} | union [{hyp_label}]",
        unit    = "utt",
        disable = not progress,
    )
    for utt_idx, utt_spans in utt_iter:
        frame_ranges = [(s["frame_start"], s["frame_end"]) for s in utt_spans]
        active_flags = cache.latent_active_batch(utt_idx, frame_ranges, latent_idx)

        for span, active in zip(utt_spans, active_flags):
            is_hyp = span["is_hypothesis"]
            if   is_hyp and     active:
                tp += 1
                if _collect and len(examples["TP"]) < n_examples:
                    examples["TP"].append(span)
            elif is_hyp and not active:
                fn += 1
                if _collect and len(examples["FN"]) < n_examples:
                    examples["FN"].append(span)
            elif not is_hyp and active:
                fp += 1
                if _collect and len(examples["FP"]) < n_examples:
                    examples["FP"].append(span)
            else:
                if _collect and len(examples["TN"]) < n_examples:
                    examples["TN"].append(span)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )

    union_result = {
        "precision":          round(precision, 4),
        "recall":             round(recall,    4),
        "f1":                 round(f1,        4),
        "tp":                 tp,
        "fp":                 fp,
        "fn":                 fn,
        "n_hypothesis_spans": tp + fn,
        "n_active_spans":     tp + fp,
        "n_total_spans":      len(union_spans),
        "hypotheses":         hypotheses,
    }
    if _collect:
        union_result["examples"] = examples

    return {
        "individual": individual_results,
        "union":      union_result,
    }


# ===========================================================================
# Grid evaluation
# ===========================================================================

def evaluate_latents(latent_indices, hypotheses, cache, normalize=False):
    """
    Evaluate every combination of latent_indices x hypotheses.
    Returns a list of result dicts with 'latent_idx' and 'hypothesis' added.
    """
    results = []
    for latent_idx in latent_indices:
        for hypothesis in hypotheses:
            result = compute_precision_recall(
                latent_idx = latent_idx,
                hypothesis = hypothesis,
                cache      = cache,
                normalize  = normalize,
            )
            result["latent_idx"] = latent_idx
            result["hypothesis"] = hypothesis
            results.append(result)
    return results


# ===========================================================================
# Pretty printers
# ===========================================================================

def print_results(results):
    header = (
        f"{'Latent':>8}  {'Hypothesis':<16}  {'Position':<14}  "
        f"{'P':>6}  {'R':>6}  {'F1':>6}  "
        f"{'TP':>5}  {'FP':>5}  {'FN':>5}  {'N_hyp':>6}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        hyp_str = " ".join(r["hypothesis_phones"])
        print(
            f"{r['latent_idx']:>8}  {hyp_str:<16}  {r['position']:<14}  "
            f"{r['precision']:>6.3f}  {r['recall']:>6.3f}  {r['f1']:>6.3f}  "
            f"{r['tp']:>5}  {r['fp']:>5}  {r['fn']:>5}  "
            f"{r['n_hypothesis_spans']:>6}"
        )


def print_disjunctive_results(disjunctive_result, latent_idx=None):
    """
    Pretty-print the output of compute_disjunctive_precision_recall().

    Parameters
    ----------
    disjunctive_result : dict  returned by compute_disjunctive_precision_recall()
    latent_idx         : int, optional  included in the header if provided
    """
    individual = disjunctive_result["individual"]
    union      = disjunctive_result["union"]

    lat_str = f"latent {latent_idx}" if latent_idx is not None else "latent ?"
    print(f"\n{_ANSI['bold']}Disjunctive results — {lat_str}{_ANSI['reset']}")

    col_w = 26   # width for the hypothesis column
    header = (
        f"  {'Hypothesis':<{col_w}}  {'P':>6}  {'R':>6}  {'F1':>6}  "
        f"{'TP':>5}  {'FP':>5}  {'FN':>5}  {'N_hyp':>6}"
    )
    separator = "  " + "-" * (len(header) - 2)
    print(header)
    print(separator)

    # Individual rows
    for r in individual:
        hyp_label = r.get("hypothesis", " ".join(r["hypothesis_phones"]))
        # Trim to col_w chars so the table stays aligned
        if len(hyp_label) > col_w:
            hyp_label = hyp_label[:col_w - 1] + "…"
        print(
            f"  {hyp_label:<{col_w}}  "
            f"{r['precision']:>6.3f}  {r['recall']:>6.3f}  {r['f1']:>6.3f}  "
            f"{r['tp']:>5}  {r['fp']:>5}  {r['fn']:>5}  "
            f"{r['n_hypothesis_spans']:>6}"
        )

    # Union row (bold, separated)
    print(separator)
    union_label = "UNION (any)"
    print(
        f"  {_ANSI['bold']}{union_label:<{col_w}}{_ANSI['reset']}  "
        f"{union['precision']:>6.3f}  {union['recall']:>6.3f}  {union['f1']:>6.3f}  "
        f"{union['tp']:>5}  {union['fp']:>5}  {union['fn']:>5}  "
        f"{union['n_hypothesis_spans']:>6}"
    )
    print()


def print_metrics(result, individual=True):
    """
    Print a compact precision / recall / F1 summary with no example sentences.

    Accepts the output of either compute_precision_recall() or
    compute_disjunctive_precision_recall().

    Parameters
    ----------
    result     : dict   returned by compute_precision_recall() or
                        compute_disjunctive_precision_recall()
    individual : bool   (default True)
        When the result is disjunctive, also print a row for each individual
        hypothesis before the UNION row.  Set to False to show only the
        combined UNION row.
    """
    def _row(label, r, bold=False):
        pre = _ANSI["bold"] if bold else ""
        rst = _ANSI["reset"] if bold else ""
        print(
            f"  {pre}{label:<28}{rst}  "
            f"P={r['precision']:.3f}  R={r['recall']:.3f}  F1={r['f1']:.3f}  "
            f"(tp={r['tp']} fp={r['fp']} fn={r['fn']})"
        )

    # ── disjunctive result ────────────────────────────────────────────────────
    if "union" in result:
        if individual:
            for r in result["individual"]:
                label = r.get("hypothesis", " ".join(r["hypothesis_phones"]))
                _row(label, r)
            print("  " + "-" * 58)
        union = result["union"]
        _row("UNION (any)", union, bold=True)

    # ── single-hypothesis result ──────────────────────────────────────────────
    else:
        label = " ".join(result["hypothesis_phones"]) + " @ " + result["position"]
        _row(label, result)



# ===========================================================================
# Morpheme hypothesis evaluation
# ===========================================================================

MORPHEME_POSITIONS = frozenset({"prefix", "suffix", "any"})

# Allomorph sets: maps a canonical morpheme name to the set of surface forms
# that Morfessor may produce for it.  When checking whether a segment matches
# a morpheme, any member of the allomorph set counts as a match.
#
# Add new entries here as you test new morphemes.  If a morpheme has no
# known allomorphs, it still needs an entry (a singleton set) so the lookup
# works uniformly.
MORPHEME_ALLOMORPHS = {
    # derivational suffixes
    "ly":   {"ly", "ily", "ably", "ibly", "ally", "ely",
             "atively", "ively", "ously", "arily"},
    "ness": {"ness", "iness"},
    "er":   {"er", "ier"},
    "est":  {"est", "iest"},
    "tion": {"tion", "sion", "ation", "ition"},
    "ment": {"ment"},
    "ful":  {"ful"},
    "less": {"less"},
    "ish":  {"ish"},
    "ize":  {"ize", "ise"},
    "ify":  {"ify", "efy"},
    # derivational prefixes
    "un":   {"un"},
    "re":   {"re"},
    "pre":  {"pre"},
    "mis":  {"mis"},
    "dis":  {"dis"},
    "over": {"over"},
    "under":{"under"},
    # inflectional suffixes — Morfessor often doesn't split these,
    # but include them for completeness
    "ing":  {"ing"},
    "ed":   {"ed", "d"},
    "s":    {"s", "es"},
}


def _morpheme_matches(segments, morpheme, morpheme_position):
    """
    Return True if `morpheme` (or any of its allomorphs) appears in
    `segments` at the required position.

        prefix  — first segment is in the allomorph set
        suffix  — last segment is in the allomorph set
        any     — any segment is in the allomorph set
    """
    if not segments:
        return False
    allomorphs = MORPHEME_ALLOMORPHS.get(morpheme, {morpheme})
    if morpheme_position == "prefix":
        return segments[0] in allomorphs
    if morpheme_position == "suffix":
        return segments[-1] in allomorphs
    # any
    return any(s in allomorphs for s in segments)


def _word_passes_morpheme_filter(word, morpheme_dict, morpheme,
                                  morpheme_position, pos):
    """
    Return True if `word` satisfies the morpheme + POS constraints.

    Returns False (silently) if the word is not in morpheme_dict —
    coverage warnings are handled at build time by build_morpheme_dict.py.
    """
    entry = morpheme_dict.get(word.lower().strip('.,!?;:()\'"[]{}-'))
    if entry is None:
        return False
    if pos is not None and entry["pos"] != pos:
        return False
    return _morpheme_matches(entry["segments"], morpheme, morpheme_position)


def compute_morpheme_precision_recall(
    latent_idx,
    phones,
    position,
    morpheme,
    morpheme_dict,
    cache,
    morpheme_position = "any",
    pos               = None,
    normalize         = False,
    progress          = True,
    n_examples        = 0,
):
    """
    Compute precision / recall / F1 for a phone sequence hypothesis
    filtered by morpheme membership and optionally POS.

    A span is counted as a positive (is_hypothesis=True) only when:
      1. The phone sequence matches at the required word position, AND
      2. The overlapping word is in morpheme_dict, AND
      3. `morpheme` (or one of its allomorphs from MORPHEME_ALLOMORPHS)
         appears at `morpheme_position` in that word's Morfessor segments, AND
      4. (If `pos` is given) the word's spaCy POS tag matches `pos`.

    Spans whose overlapping word is not in morpheme_dict are counted as
    negatives (is_hypothesis=False) and contribute to FP/TN counts if the
    latent fires on them.

    Parameters
    ----------
    latent_idx        : int
    phones            : str   phone sequence, e.g. "L IY"
    position          : str   position flag, e.g. "word_final"
                              (any flag valid for compute_precision_recall)
    morpheme          : str   canonical morpheme name, e.g. "ly", "re", "ness"
                              (allomorphs resolved via MORPHEME_ALLOMORPHS)
    morpheme_dict     : dict  loaded from morpheme_dict.pkl produced by
                              build_morpheme_dict.py
    cache             : LatentCache
    morpheme_position : str   "prefix", "suffix", or "any" (default "any")
    pos               : str or None
                        spaCy coarse POS tag to require, e.g. "ADV", "VERB".
                        None = no POS filter.
    normalize         : bool  strip stress digits before phone matching
    progress          : bool  show tqdm progress bar
    n_examples        : int   examples to collect per category (0 = none)

    Returns
    -------
    dict with keys:
        precision, recall, f1, tp, fp, fn,
        n_hypothesis_spans, n_active_spans, n_total_spans,
        hypothesis_phones, phones, position, morpheme, morpheme_position, pos

    Same format as compute_precision_recall() for drop-in compatibility.

    Example
    -------
        import pickle
        from latent_precision_recall import (
            LatentCache, compute_morpheme_precision_recall, print_examples
        )

        with open("morpheme_dict.pkl", "rb") as f:
            morpheme_dict = pickle.load(f)

        with LatentCache("latent_cache.h5",
                         manifest_path="sae_analysis_manifest.csv") as cache:
            result = compute_morpheme_precision_recall(
                latent_idx        = 42,
                phones            = "L IY",
                position          = "word_final",
                morpheme          = "ly",
                morpheme_position = "suffix",
                pos               = "ADV",
                morpheme_dict     = morpheme_dict,
                cache             = cache,
                n_examples        = 10,
            )
            print_examples(result, cache)
    """
    if morpheme_position not in MORPHEME_POSITIONS:
        raise ValueError(
            f"Unknown morpheme_position '{morpheme_position}'. "
            f"Valid: {sorted(MORPHEME_POSITIONS)}"
        )
    if morpheme not in MORPHEME_ALLOMORPHS:
        print(
            f"⚠️  '{morpheme}' is not in MORPHEME_ALLOMORPHS — matching exact "
            f"string only.  Add an entry to MORPHEME_ALLOMORPHS if it has "
            f"known spelling alternations."
        )

    # Parse the phone sequence + position flag via existing machinery
    hyp_phones, pos_flag = parse_hypothesis(
        f"{phones} @ {position}", normalize=normalize
    )

    # Morpheme analysis requires phone-level alignment (ljspeech cache only)
    if getattr(cache, "dataset", "ljspeech") == "full":
        raise ValueError(
            "compute_morpheme_precision_recall requires a ljspeech cache "
            "(phone-level alignment).  The full-dataset cache provides "
            "word-level alignment only."
        )

    # Get all phone spans, then re-tag is_hypothesis using the morpheme filter.
    # Spans already False (wrong position) stay False.
    # Spans True are re-checked against the morpheme + POS filter.
    spans = get_all_phone_spans(
        cache.phone_spans_by_utt,
        cache.word_times_by_utt,
        hyp_phones,
        pos_flag,
        normalize=normalize,
    )

    for span in spans:
        if not span["is_hypothesis"]:
            continue
        word_times = cache.word_times_by_utt.get(span["utt_idx"], [])
        word       = _find_word_for_span(
            span["time_start"], span["time_end"], word_times
        )
        if word is None or not _word_passes_morpheme_filter(
            word, morpheme_dict, morpheme, morpheme_position, pos
        ):
            span["is_hypothesis"] = False

    # Group by utterance and score
    by_utt = defaultdict(list)
    for span in spans:
        by_utt[span["utt_idx"]].append(span)

    tp = fp = fn = 0
    _collect = n_examples > 0
    examples = {"TP": [], "FP": [], "FN": [], "TN": []}

    desc = (
        f"latent {latent_idx} | {phones} @ {position} "
        f"[{morpheme_position}={morpheme!r}"
        + (f" pos={pos}" if pos else "")
        + "]"
    )
    utt_iter = tqdm(
        by_utt.items(),
        total   = len(by_utt),
        desc    = desc,
        unit    = "utt",
        disable = not progress,
    )
    for utt_idx, utt_spans in utt_iter:
        frame_ranges = [(s["frame_start"], s["frame_end"]) for s in utt_spans]
        active_flags = cache.latent_active_batch(utt_idx, frame_ranges, latent_idx)

        for span, active in zip(utt_spans, active_flags):
            is_hyp = span["is_hypothesis"]
            if is_hyp and active:
                tp += 1
                if _collect and len(examples["TP"]) < n_examples:
                    examples["TP"].append(span)
            elif is_hyp and not active:
                fn += 1
                if _collect and len(examples["FN"]) < n_examples:
                    examples["FN"].append(span)
            elif not is_hyp and active:
                fp += 1
                if _collect and len(examples["FP"]) < n_examples:
                    examples["FP"].append(span)
            else:
                if _collect and len(examples["TN"]) < n_examples:
                    examples["TN"].append(span)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )

    out = {
        "precision":          round(precision, 4),
        "recall":             round(recall,    4),
        "f1":                 round(f1,        4),
        "tp":                 tp,
        "fp":                 fp,
        "fn":                 fn,
        "n_hypothesis_spans": tp + fn,
        "n_active_spans":     tp + fp,
        "n_total_spans":      len(spans),
        "hypothesis_phones":  hyp_phones,   # alias for print_metrics compatibility
        "phones":             hyp_phones,
        "position":           pos_flag,
        "morpheme":           morpheme,
        "morpheme_position":  morpheme_position,
        "pos":                pos,
    }
    if _collect:
        out["examples"] = examples
    return out