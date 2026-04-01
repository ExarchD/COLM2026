""""
Forced Alignment with Whisper
C. Max Bain
"""
# breakpoint()
from dataclasses import dataclass
from typing import Iterable, Union, List
import subprocess
import string

import numpy as np
import pandas as pd
import torch
import torchaudio
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

import nltk
from nltk.tokenize.punkt import PunktSentenceTokenizer, PunktParameters

WAV2VEC_SAMPLE_RATE = 16000

ALIGNMENT_METHOD_NONE = "none"
ALIGNMENT_METHOD_ALGO = "algo"
ALIGNMENT_METHODS = [ALIGNMENT_METHOD_NONE, ALIGNMENT_METHOD_ALGO]

PUNKT_ABBREVIATIONS = ['dr', 'vs', 'mr', 'mrs', 'prof']
def exact_div(x, y):
    assert x % y == 0
    return x // y

DEFAULT_ALIGN_MODELS_TORCH = {
    "en": "WAV2VEC2_ASR_BASE_960H",
    "es": "VOXPOPULI_ASR_BASE_10K_ES",
    "fr": "VOXPOPULI_ASR_BASE_10K_FR",
}
# hard-coded audio hyperparameters
SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_LENGTH = 30
N_SAMPLES = CHUNK_LENGTH * SAMPLE_RATE  # 480000 samples in a 30-second chunk
N_FRAMES = exact_div(N_SAMPLES, HOP_LENGTH)  # 3000 frames in a mel spectrogram input

N_SAMPLES_PER_TOKEN = HOP_LENGTH * 2  # the initial convolutions has stride 2
FRAMES_PER_SECOND = exact_div(SAMPLE_RATE, HOP_LENGTH)  # 10ms per audio frame
TOKENS_PER_SECOND = exact_div(SAMPLE_RATE, N_SAMPLES_PER_TOKEN)  # 20ms per audio token


from typing import TypedDict, Optional, List


class SingleWordSegment(TypedDict):
    """
    A single word of a speech.
    """
    word: str
    start: float
    end: float
    score: float

class SingleCharSegment(TypedDict):
    """
    A single char of a speech.
    """
    char: str
    start: float
    end: float
    score: float


class SingleSegment(TypedDict):
    """
    A single segment (up to multiple sentences) of a speech.
    """

    start: float
    end: float
    text: str


class SingleAlignedSegment(TypedDict):
    """
    A single segment (up to multiple sentences) of a speech with word alignment.
    """

    start: float
    end: float
    text: str
    words: List[SingleWordSegment]
    chars: Optional[List[SingleCharSegment]]


class TranscriptionResult(TypedDict):
    """
    A list of segments and word segments of a speech.
    """
    segments: List[SingleSegment]
    language: str


class AlignedTranscriptionResult(TypedDict):
    """
    A list of segments and word segments of a speech.
    """
    segments: List[SingleAlignedSegment]
    word_segments: List[SingleWordSegment]


def interpolate_nans(x, method='nearest'):
    if x.notnull().sum() > 1:
        return x.interpolate(method=method).ffill().bfill()
    else:
        return x.ffill().bfill()


def load_audio(file: str, sr: int = SAMPLE_RATE):
    """
    Open an audio file and read as mono waveform, resampling as necessary

    Parameters
    ----------
    file: str
        The audio file to open

    sr: int
        The sample rate to resample the audio if necessary

    Returns
    -------
    A NumPy array containing the audio waveform, in float32 dtype.
    """
    try:
        # Launches a subprocess to decode audio while down-mixing and resampling as necessary.
        # Requires the ffmpeg CLI to be installed.
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-threads",
            "0",
            "-i",
            file,
            "-f",
            "s16le",
            "-ac",
            "1",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sr),
            "-",
        ]
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Failed to load audio: {e.stderr.decode()}") from e

    return np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0

def load_align_model(language_code, device, model_name=None, model_dir=None):
    if model_name is None:
        model_name = DEFAULT_ALIGN_MODELS_TORCH[language_code]

    pipeline_type = "torchaudio"
    bundle = torchaudio.pipelines.__dict__[model_name]
    align_model = bundle.get_model(dl_kwargs={"model_dir": model_dir}).to(device)
    labels = bundle.get_labels()
    align_dictionary = {c.lower(): i for i, c in enumerate(labels)}

    align_metadata = {"language": language_code, "dictionary": align_dictionary, "type": pipeline_type}
    return align_model, align_metadata


def align(
    segment: dict,
    model: torch.nn.Module,
    align_model_metadata: dict,
    audio: Union[str, np.ndarray, torch.Tensor],
    interpolate_method: str = "nearest",
    return_char_alignments: bool = False,
    print_progress: bool = False,
    combined_progress: bool = False,
) -> AlignedTranscriptionResult:
    """
    Align phoneme recognition predictions to known transcription.
    """
    device='cpu'
    if next(model.parameters()).is_cuda:
        device = 'cuda'
    if not torch.is_tensor(audio):
        if isinstance(audio, str):
            audio = load_audio(audio)
        audio = torch.from_numpy(audio)
    if len(audio.shape) == 1:
        audio = audio.unsqueeze(0)

    MAX_DURATION = audio.shape[1] / SAMPLE_RATE

    model_dictionary = align_model_metadata["dictionary"]
    model_lang = align_model_metadata["language"]
    model_type = align_model_metadata["type"]

    # 1. Preprocess to keep only characters in dictionary
        # strip spaces at beginning / end, but keep track of the amount.

    num_leading = len(segment["text"]) - len(segment["text"].lstrip())
    num_trailing = len(segment["text"]) - len(segment["text"].rstrip())
    text = segment["text"]

    # split into words
    per_word = text.split(" ")

    clean_char, clean_cdx = [], []
    for cdx, char in enumerate(text):
        char_ = char.lower()
        # wav2vec2 models use "|" character to represent spaces
        char_ = char_.replace(" ", "|")

        # ignore whitespace at beginning and end of transcript
        if cdx < num_leading:
            pass
        elif cdx > len(text) - num_trailing - 1:
            pass
        elif char_ in model_dictionary.keys():
            clean_char.append(char_)
            clean_cdx.append(cdx)

    clean_wdx = []
    for wdx, wrd in enumerate(per_word):
        if any([c in model_dictionary.keys() for c in wrd]):
            clean_wdx.append(wdx)


    punkt_param = PunktParameters()
    punkt_param.abbrev_types = set(PUNKT_ABBREVIATIONS)
    sentence_splitter = PunktSentenceTokenizer(punkt_param)
    sentence_spans = list(sentence_splitter.span_tokenize(text))

    segment["clean_char"] = clean_char
    segment["clean_cdx"] = clean_cdx
    segment["clean_wdx"] = clean_wdx
    segment["sentence_spans"] = sentence_spans

    aligned_segments: List[SingleAlignedSegment] = []

    # 2. Get prediction matrix from alignment model & align
    t1 = segment["start"]
    t2 = segment["end"]
    text = segment["text"]

    aligned_seg: SingleAlignedSegment = {
        "start": t1,
        "end": t2,
        "text": text,
        "words": [],
    }

    if return_char_alignments:
        aligned_seg["chars"] = []

    # check we can align
    if len(segment["clean_char"]) == 0:
        print(f'Failed to align segment ("{segment["text"]}"): no characters in this segment found in model dictionary, resorting to original...')
        aligned_segments.append(aligned_seg)
        return None

    if t1 >= MAX_DURATION:
        print(f'Failed to align segment ("{segment["text"]}"): original start time longer than audio duration, skipping...')
        aligned_segments.append(aligned_seg)
        return None

    text_clean = "".join(segment["clean_char"])
    tokens = [model_dictionary[c] for c in text_clean]

    f1 = int(t1 * SAMPLE_RATE)
    f2 = int(t2 * SAMPLE_RATE)

    # TODO: Probably can get some speedup gain with batched inference here
    waveform_segment = audio[:, f1:f2]
    # Handle the minimum input length for wav2vec2 models
    if waveform_segment.shape[-1] < 400:
        lengths = torch.as_tensor([waveform_segment.shape[-1]]).to(device)
        waveform_segment = torch.nn.functional.pad(
            waveform_segment, (0, 400 - waveform_segment.shape[-1])
        )
    else:
        lengths = None

    with torch.inference_mode():
        if model_type == "torchaudio":
            emissions, _ = model(waveform_segment.to(device), lengths=lengths)
        elif model_type == "huggingface":
            emissions = model(waveform_segment.to(device)).logits
        else:
            raise NotImplementedError(f"Align model of type {model_type} not supported.")
        emissions = torch.log_softmax(emissions, dim=-1)

    emission = emissions[0].cpu().detach()

    blank_id = 0
    for char, code in model_dictionary.items():
        if char == '[pad]' or char == '<pad>':
            blank_id = code

    trellis = get_trellis(emission, tokens, blank_id)
    path = backtrack(trellis, emission, tokens, blank_id)

    if path is None:
        print(f'Failed to align segment ("{segment["text"]}"): backtrack failed, resorting to original...')
        aligned_segments.append(aligned_seg)
        return None

    char_segments = merge_repeats(path, text_clean)

    duration = t2 -t1
    ratio = duration * waveform_segment.size(0) / (trellis.size(0) - 1)

    # assign timestamps to aligned characters
    char_segments_arr = []
    word_idx = 0
    for cdx, char in enumerate(text):
        start, end, score = None, None, None
        if cdx in segment["clean_cdx"]:
            char_seg = char_segments[segment["clean_cdx"].index(cdx)]
            start = round(char_seg.start * ratio + t1, 3)
            end = round(char_seg.end * ratio + t1, 3)
            score = round(char_seg.score, 3)

        char_segments_arr.append(
            {
                "char": char,
                "start": start,
                "end": end,
                "score": score,
                "word-idx": word_idx,
            }
        )

        # increment word_idx, nltk word tokenization would probably be more robust here, but us space for now...
        if cdx == len(text) - 1 or text[cdx+1] == " ":
            word_idx += 1

    char_segments_arr = pd.DataFrame(char_segments_arr)

    aligned_subsegments = []
    # assign sentence_idx to each character index
    char_segments_arr["sentence-idx"] = None
    for sdx, (sstart, send) in enumerate(segment["sentence_spans"]):
        curr_chars = char_segments_arr.loc[(char_segments_arr.index >= sstart) & (char_segments_arr.index <= send)]
        char_segments_arr.loc[(char_segments_arr.index >= sstart) & (char_segments_arr.index <= send), "sentence-idx"] = sdx

        sentence_text = text[sstart:send]
        sentence_start = curr_chars["start"].min()
        end_chars = curr_chars[curr_chars["char"] != ' ']
        sentence_end = end_chars["end"].max()
        sentence_words = []

        for word_idx in curr_chars["word-idx"].unique():
            word_chars = curr_chars.loc[curr_chars["word-idx"] == word_idx]
            word_text = "".join(word_chars["char"].tolist()).strip()
            if len(word_text) == 0:
                continue

            # dont use space character for alignment
            word_chars = word_chars[word_chars["char"] != " "]

            word_start = word_chars["start"].min()
            word_end = word_chars["end"].max()
            word_score = round(word_chars["score"].mean(), 3)

            # -1 indicates unalignable
            word_segment = {"word": word_text}

            if not np.isnan(word_start):
                word_segment["start"] = word_start
            if not np.isnan(word_end):
                word_segment["end"] = word_end
            if not np.isnan(word_score):
                word_segment["score"] = word_score

            sentence_words.append(word_segment)

        aligned_subsegments.append({
            "text": sentence_text,
            "start": sentence_start,
            "end": sentence_end,
            "words": sentence_words,
        })

        if return_char_alignments:
            curr_chars = curr_chars[["char", "start", "end", "score"]]
            curr_chars.fillna(-1, inplace=True)
            curr_chars = curr_chars.to_dict("records")
            curr_chars = [{key: val for key, val in char.items() if val != -1} for char in curr_chars]
            aligned_subsegments[-1]["chars"] = curr_chars

    aligned_subsegments = pd.DataFrame(aligned_subsegments)
    aligned_subsegments["start"] = interpolate_nans(aligned_subsegments["start"], method=interpolate_method)
    aligned_subsegments["end"] = interpolate_nans(aligned_subsegments["end"], method=interpolate_method)
    # concatenate sentences with same timestamps
    agg_dict = {"text": " ".join, "words": "sum"}
    if return_char_alignments:
        agg_dict["chars"] = "sum"
    aligned_subsegments= aligned_subsegments.groupby(["start", "end"], as_index=False).agg(agg_dict)
    aligned_subsegments = aligned_subsegments.to_dict('records')
    aligned_segments += aligned_subsegments

    # create word_segments list
    word_segments: List[SingleWordSegment] = []
    for segment in aligned_segments:
        word_segments += segment["words"]

    return {"segments": aligned_segments, "word_segments": word_segments}

"""
source: https://pytorch.org/tutorials/intermediate/forced_alignment_with_torchaudio_tutorial.html
"""
def get_trellis(emission, tokens, blank_id=0):
    num_frame = emission.size(0)
    num_tokens = len(tokens)

    # Trellis has extra diemsions for both time axis and tokens.
    # The extra dim for tokens represents <SoS> (start-of-sentence)
    # The extra dim for time axis is for simplification of the code.
    trellis = torch.empty((num_frame + 1, num_tokens + 1))
    trellis[0, 0] = 0
    trellis[1:, 0] = torch.cumsum(emission[:, 0], 0)
    trellis[0, -num_tokens:] = -float("inf")
    trellis[-num_tokens:, 0] = float("inf")

    for t in range(num_frame):
        trellis[t + 1, 1:] = torch.maximum(
            # Score for staying at the same token
            trellis[t, 1:] + emission[t, blank_id],
            # Score for changing to the next token
            trellis[t, :-1] + emission[t, tokens],
        )
    return trellis

@dataclass
class Point:
    token_index: int
    time_index: int
    score: float

def backtrack(trellis, emission, tokens, blank_id=0):
    # Note:
    # j and t are indices for trellis, which has extra dimensions
    # for time and tokens at the beginning.
    # When referring to time frame index `T` in trellis,
    # the corresponding index in emission is `T-1`.
    # Similarly, when referring to token index `J` in trellis,
    # the corresponding index in transcript is `J-1`.
    j = trellis.size(1) - 1
    t_start = torch.argmax(trellis[:, j]).item()

    path = []
    for t in range(t_start, 0, -1):
        # 1. Figure out if the current position was stay or change
        # Note (again):
        # `emission[J-1]` is the emission at time frame `J` of trellis dimension.
        # Score for token staying the same from time frame J-1 to T.
        stayed = trellis[t - 1, j] + emission[t - 1, blank_id]
        # Score for token changing from C-1 at T-1 to J at T.
        changed = trellis[t - 1, j - 1] + emission[t - 1, tokens[j - 1]]

        # 2. Store the path with frame-wise probability.
        prob = emission[t - 1, tokens[j - 1] if changed > stayed else 0].exp().item()
        # Return token index and time index in non-trellis coordinate.
        path.append(Point(j - 1, t - 1, prob))

        # 3. Update the token
        if changed > stayed:
            j -= 1
            if j == 0:
                break
    else:
        # failed
        return None
    return path[::-1]

# Merge the labels
@dataclass
class Segment:
    label: str
    start: int
    end: int
    score: float

    def __repr__(self):
        return f"{self.label}\t({self.score:4.2f}): [{self.start:5d}, {self.end:5d})"

    @property
    def length(self):
        return self.end - self.start

def merge_repeats(path, transcript):
    i1, i2 = 0, 0
    segments = []
    while i1 < len(path):
        while i2 < len(path) and path[i1].token_index == path[i2].token_index:
            i2 += 1
        score = sum(path[k].score for k in range(i1, i2)) / (i2 - i1)
        segments.append(
            Segment(
                transcript[path[i1].token_index],
                path[i1].time_index,
                path[i2 - 1].time_index + 1,
                score,
            )
        )
        i1 = i2
    return segments

def merge_words(segments, separator="|"):
    words = []
    i1, i2 = 0, 0
    while i1 < len(segments):
        if i2 >= len(segments) or segments[i2].label == separator:
            if i1 != i2:
                segs = segments[i1:i2]
                word = "".join([seg.label for seg in segs])
                score = sum(seg.score * seg.length for seg in segs) / sum(seg.length for seg in segs)
                words.append(Segment(word, segments[i1].start, segments[i2 - 1].end, score))
            i1 = i2 + 1
            i2 = i1
        else:
            i2 += 1
    return words


## Custom API to wrap above functions

# Obtain (floored) index of audio frame that time segment corresponds to
def format_time_to_slice(segment_time, sample_rate):
    return int(segment_time*sample_rate)

def get_time_slices(alignments_sub, tts_segment, sample_rate):
    source_text = tts_segment['text']
    for punctuation in string.punctuation:
        source_text = source_text.replace(punctuation, '')
    # aligned text will not include spaces at the start/end of
    # the original input text
    source_text = source_text.strip()
    # Assuming words are separated by spaces
    n = len(source_text.split())
    aligned_words = [d['word'] for d in alignments_sub[:n]]
    aligned_text = ' '.join(aligned_words)
    for punctuation in string.punctuation:
        aligned_text = aligned_text.replace(punctuation, '')
    if aligned_text != source_text:
        raise ValueError('Aligned text is different from source text')

    start_sec = alignments_sub[0]['start']
    start_audio_frame = format_time_to_slice(start_sec, sample_rate)
    end_sec = alignments_sub[n-1]['end']
    end_audio_frame = format_time_to_slice(end_sec, sample_rate)
    return start_audio_frame, end_audio_frame, alignments_sub[n:]

def align_audio(audio, sample_rate, text, align_api):
    arr = torchaudio.functional.resample(audio, orig_freq=sample_rate, new_freq=WAV2VEC_SAMPLE_RATE)
    dur = arr.shape[0]/WAV2VEC_SAMPLE_RATE
    align_model, align_metadata = align_api
    segment = {"text": text, 'start': 0, 'end': dur}
    alignment = align(segment, align_model, align_metadata, arr, return_char_alignments=True)
    return alignment

# Some alignments are output for words without start and/or end times.
# Need to combine previous alignment with these "incomplete" alignments.
def clean_alignment(alignment):
    for itr, word in enumerate(alignment):
        if 'start' not in word or 'end' not in word:
            if itr != 0:
                alignment[itr-1]['word'] += ' ' + word['word']
            else:
                alignment[itr+1]['word'] = alignment[itr+1]['word'] + word['word']
            del alignment[itr]
    return alignment
