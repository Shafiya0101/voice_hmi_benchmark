# Voice HMI Benchmark

**Benchmarking open-source ASR for voice-controlled robotic pick-and-place, across accents and noise.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A controlled benchmark that asks a single question:

> For a voice-controlled robotic pick-and-place interface, how do three widely used open-source
> automatic speech recognition (ASR) models compare on **command-recognition accuracy**, **word
> error rate**, and **latency** — across different speaker accents and background-noise levels?

This is **not** a model-training project. No model is trained or fine-tuned. Three models are used
off the shelf and compared under identical, carefully varied conditions. The contribution is the
comparison protocol, the findings, and a working demonstration interface.

---

## Why this exists

A real voice HMI for a robot has to do two things that most ASR benchmarks evaluate separately:

1. **Recover intent, not just words.** Mapping both *"place"* and *"put"* to the same robot action
   should not be penalised, but mistaking *"blue"* for *"green"* is a failure regardless of word
   error rate. We measure **Command Recognition Accuracy (CRA)** — did the parsed
   `(verb, colour, object, target)` tuple exactly match the ground truth — alongside standard WER.
2. **Respond fast.** A control interface that takes several seconds to react is unusable, so
   **per-utterance latency** is treated as a first-class metric, not an afterthought.

It also has to keep doing both under the **accents** and **background noise** of real deployment —
conditions clean read-speech benchmarks rarely cover.

---

## The three models

| Model | What it is | Role in the story |
| --- | --- | --- |
| **Whisper-small** | OpenAI encoder–decoder transformer | Most accurate, slowest |
| **Wav2Vec2-base-960h** | Self-supervised model fine-tuned on LibriSpeech | Fast, low command accuracy |
| **Vosk-small-en-us** | Lightweight Kaldi-based recogniser | Fast, low command accuracy |

## The experimental grid

- **4 accents** — `native_us`, `french`, `indian`, `arabic` (synthetic TTS voices, see *Limitations*)
- **7 acoustic conditions** — `clean`, plus pink and white noise at 0 dB, 5 dB, and 10 dB SNR
- **~30 command utterances per cell**

That is **3 models × 4 accents × 7 conditions = 84 condition cells**.

---

## Headline results

### Overall (averaged over all accents and conditions)

| Model | WER ↓ | CRA-command ↑ | Latency (s) ↓ |
| --- | --- | --- | --- |
| **Whisper-small** | **0.287** | **0.554** | 7.14 |
| Wav2Vec2-base-960h | 0.680 | 0.115 | **0.42** |
| Vosk-small-en-us | 0.637 | 0.099 | 0.93 |

### Command Recognition Accuracy by accent

| Model | US | Indian | French | Arabic |
| --- | --- | --- | --- | --- |
| **Whisper-small** | 0.905 | 0.895 | 0.390 | 0.024 |
| Wav2Vec2-base-960h | 0.281 | 0.176 | 0.005 | 0.000 |
| Vosk-small-en-us | 0.276 | 0.114 | 0.005 | 0.000 |

### What the data shows

- **An accuracy–latency trade-off with no winner.** Whisper is the only model with usable command
  accuracy, but it is ~15× slower than the alternatives. The fast models recover roughly one command
  in ten.
- **Accent effects are non-monotonic.** Whisper is near-perfect on Indian (0.895) and US (0.905)
  speech, intermediate on French (0.390), and effectively non-functional on Arabic (0.024). It is
  *not* a simple "native good, non-native bad" pattern — which makes per-accent evaluation essential
  for inclusive deployment.
- **Noise penalises Whisper twice.** Under noise its command accuracy drops *and* its latency
  inflates — from ~5.9 s on clean speech to as much as 18.8 s in the worst condition cell. The fast
  models stay flat (~0.3–1.2 s) regardless of noise.
- **WER is an incomplete proxy.** Even on clean speech, Whisper's CRA averages 0.683 — a substantial
  fraction of low-WER transcriptions still get at least one command slot wrong.

Statistical tests confirm a significant effect of model on both WER (Friedman χ² = 758.5,
p < 10⁻¹⁶⁴) and CRA (χ² = 678.4, p < 10⁻¹⁴⁷). Pairwise Wilcoxon (Bonferroni-corrected) shows Whisper
differs from both other models with near-total separation; Wav2Vec2 vs. Vosk is **not** significant
(p_bonf = 0.32). For command recognition, the meaningful split is "Whisper vs. the rest."

> **No single open-source model tested is deployable across all conditions.**

---

## The pipeline

The project is a linear pipeline; each stage consumes the previous stage's output.

```
command_corpus.py   ->  data/commands.csv
        |
tts_generator.py    ->  data/audio_clean/<accent>/<command_id>.wav
        |
noise_mixer.py      ->  data/audio_noisy/<accent>/<condition>/<command_id>.wav
        |
transcribe_*.py     ->  data/results/{whisper,wav2vec,vosk}.csv
        |
evaluate.py         ->  data/results/merged.csv, per_cell.csv
        |
analyze.py          ->  data/results/figures/*.png, summary_stats.txt
```

`hmi_demo.py` is a separate branch — it reuses the transcription and parsing logic interactively but
is not part of the batch pipeline.

| Stage | Script | What it does |
| --- | --- | --- |
| 1 | `command_corpus.py` | Generate the controlled command corpus and its ground-truth tuples. |
| 2 | `tts_generator.py` | Synthesise clean speech, one voice per accent (Edge TTS). |
| 3 | `noise_mixer.py` | Mix clean audio with white and pink noise at controlled SNRs. |
| 4 | `transcribe_whisper.py` / `transcribe_wav2vec.py` / `transcribe_vosk.py` | Run each model over the audio tree; record transcription + latency. Resumable. |
| 5 | `parse_command.py` | Map a transcription to a `(verb, colour, object, target)` tuple. |
| 6 | `evaluate.py` | Join transcriptions with ground truth; compute WER + CRA per utterance and per cell. |
| 7 | `analyze.py` | Run Friedman + pairwise Wilcoxon tests; generate all figures. |
| — | `hmi_demo.py` | Interactive Tkinter demo of the full transcribe → parse → act pipeline. |

---

## The metrics

**Word Error Rate (WER).** Standard Levenshtein word-level edit distance between transcription and
reference, normalised by reference length. Lower is better. WER penalises *"put"* → *"place"* exactly
as harshly as *"blue"* → *"green"*, even though only the second changes the robot's action.

**Command Recognition Accuracy (CRA).** The fraction of utterances whose parsed
`(verb, colour, object, target)` tuple matches ground truth in **all four slots**. Per-slot accuracy
(`cra_verb`, `cra_colour`, `cra_object`, `cra_target`) is also recorded. CRA measures *intent
recovery* — what actually matters for an HMI.

The parser (`parse_command.py`) is **rule-based on purpose**: the object of study is the ASR layer, so
a fixed, transparent parser ensures CRA differences are attributable to transcription quality, not to
a trained NLU component. A consequence is that **reported CRA is a conservative lower bound** — a
smarter parser could recover more intent from imperfect transcriptions.

**Latency.** Wall-clock seconds to transcribe one utterance, on CPU. Hardware-dependent; read
comparatively, not as absolutes.

---

## Setup

Requires **Python 3.12**.

```bash
# Clone
git clone https://github.com/<your-username>/voice_hmi_benchmark.git
cd voice_hmi_benchmark

# Virtual environment
python -m venv venv
source venv/bin/activate          # Windows: .\venv\Scripts\Activate
pip install -r requirements.txt
```

### FFmpeg (required — easy to miss)

Whisper does not decode audio itself; it shells out to **FFmpeg**. If FFmpeg is missing or not on
`PATH`, Whisper fails with a misleading `[WinError 2] The system cannot find the file specified`.

One way to install it into the environment:

```bash
pip install ffmpeg-downloader
ffdl install --add-path
```

Then open a **fresh terminal** (PATH changes only apply to new shells) and verify with
`ffmpeg -version`. `hmi_demo.py` also contains a fallback block that adds the ffmpeg-downloader
install directory to the process `PATH` directly, in case the system `PATH` update does not stick.

---

## Reproducing the benchmark

Run the full pipeline from the project root:

```bash
python src/command_corpus.py --out data/commands.csv --n 200
python src/tts_generator.py
python src/noise_mixer.py
python src/transcribe_whisper.py
python src/transcribe_wav2vec.py
python src/transcribe_vosk.py
python src/evaluate.py
python src/analyze.py
```

The transcription stage is by far the slowest (Whisper). **If interrupted, re-run the same command** —
the resume logic detects already-completed rows in the output CSV and skips them.

Outputs land in `data/results/` (CSVs) and `data/results/figures/` (plots + `summary_stats.txt`).

You can sanity-check the parser on its own:

```bash
python src/parse_command.py     # runs built-in self-tests
```

---

## Running the demo

```bash
python src/hmi_demo.py
```

Launch from the project root so the relative paths to `data/audio_noisy/` resolve. Pick an accent,
noise condition, and command clip, then press **RUN COMMAND**. Whisper transcribes the clip, the
parser extracts the command tuple, and a coloured object animates to its target zone on the canvas. A
log panel shows the ground truth, raw transcription, parsed tuple, and a per-slot PASS/FAIL report.

The demo is **file-based, not live-microphone**, by design: replaying dataset clips lets it
demonstrate the noise-robustness finding directly (run the same command clean vs. at 0 dB SNR and
watch it fail), and it can't fail unpredictably during a presentation. The few-second pause on RUN is
Whisper's latency — that *is* one of the findings, not a bug.

---

## Repository structure

```
voice_hmi_benchmark/
├── README.md
├── DOCUMENTATION.md            # Full technical reference
├── requirements.txt
├── LICENSE
├── CITATION.cff
├── src/
│   ├── command_corpus.py       # Stage 1: generate commands
│   ├── tts_generator.py        # Stage 2: synthesise speech
│   ├── noise_mixer.py          # Stage 3: add controlled noise
│   ├── transcribe_whisper.py   # Stage 4a
│   ├── transcribe_wav2vec.py   # Stage 4b
│   ├── transcribe_vosk.py      # Stage 4c
│   ├── parse_command.py        # Stage 5: transcription -> command tuple
│   ├── evaluate.py             # Stage 6: compute WER + CRA
│   ├── analyze.py              # Stage 7: statistics + figures
│   └── hmi_demo.py             # Interactive demonstration GUI
├── data/
│   ├── commands.csv            # Ground-truth command corpus
│   ├── audio_clean/            # Synthesised clean audio (gitignored)
│   ├── audio_noisy/            # After noise mixing (gitignored)
│   └── results/
│       ├── whisper.csv
│       ├── wav2vec.csv
│       ├── vosk.csv
│       ├── merged.csv
│       ├── per_cell.csv
│       └── figures/
└── docs/                       # Paper drafts and notes
```

---

## Limitations

These bound what the project can claim, and are stated plainly because a benchmark is only as
credible as its honesty about its own scope.

1. **Synthetic speech.** Accents are TTS voices, not human speakers. The accent findings are evidence
   about model behaviour on controlled synthetic stimuli; human-speaker validation is required before
   generalising. **This is the most important limitation.**
2. **Rule-based parser.** A learned parser could recover more intent from noisy transcriptions, so the
   reported CRA is a conservative lower bound.
3. **Small model variants only.** Larger variants would shift the accuracy–latency trade-off, though
   not necessarily eliminate it.
4. **Single-run, single-hardware latency.** Absolute latency values are hardware-dependent and should
   be read comparatively.
5. **Constrained command language.** Results may not transfer to open-vocabulary or conversational
   interaction.

---

## Citation

If you use this benchmark, please cite:

```bibtex
@misc{kausar_voice_hmi_benchmark,
  author = {Kausar, Shafiya},
  title  = {Benchmarking Open-Source ASR for Voice-Controlled Pick-and-Place
            Across Accents and Noise},
  year   = {2025},
  school = {aivancity school for technology, Paris},
  note   = {\url{https://github.com/<your-username>/voice_hmi_benchmark}}
}
```

## License

Released under the [MIT License](LICENSE).

## Acknowledgements

Models: [OpenAI Whisper](https://github.com/openai/whisper),
[Wav2Vec2 (facebook/wav2vec2-base-960h)](https://huggingface.co/facebook/wav2vec2-base-960h),
[Vosk](https://alphacephei.com/vosk/). WER computed with [jiwer](https://github.com/jitsi/jiwer).
