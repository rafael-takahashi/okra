# okra

Select Japanese text anywhere on a Wayland screen → it's OCR'd and on
your clipboard ~1 s later. Built for game text: outlines, shadows, textured
dialogue boxes, small UI text, vertical text.

## Install

Needs `grim`, `slurp`, `wl-clipboard`, `libnotify`; optional `zenity` (popup) and
`tesseract-data-jpn` (comparison only). Capture goes through `grim`/`slurp`, so
okra works on wlroots-based compositors (Sway, Hyprland, river, Wayfire, …).

```sh
python -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e .
ln -s "$PWD/.venv/bin/okra" ~/.local/bin/okra
```

The first run downloads the manga-ocr model (~450 MB, to `~/.cache/huggingface`).

### Bind it to a key

okra is just a command — bind `okra` to whatever shortcut you like in your
compositor's config, and `okra snap --popup` to a second one if you want the
editable window. For example:

```sh
# Sway / i3-style config
bindsym $mod+o exec okra
bindsym $mod+Shift+o exec okra snap --popup
```

Running `okra serve` at login is optional; it loads the model ahead of time so
the first lookup doesn't pay the ~7 s startup.

## Usage

| command | |
|---|---|
| `okra` | drag a box → text copied + notification |
| `okra snap --popup` | …plus an editable window; corrections are saved as ground truth |
| `okra snap --geometry '10,20 400x80'` | fixed region, no selection |
| `okra file a.png b.png --tesseract` | OCR files, show every candidate |
| `okra last` | where the last run's debug files are, and its result |
| `okra stop` | stop the background model daemon |

## How it works

Full write-up: [docs/architecture.md](docs/architecture.md).

```
slurp → grim → daemon (model stays loaded, Unix socket)
                 ├─ layout.py  find strokes (morph. gradient + Otsu), drop frames,
                 │             crop tightly, split into lines, then cut wide
                 │             lines into chunks (224x224 input, see docs)
                 ├─ ocr.py     per line × preprocessing variant (gray, contrast)
                 │             + an uncropped fallback, all decoded in one batch
                 └─ pick the candidate with the best mean log-prob
         → wl-copy + notify-send
```

**Confidence**: on textures or empty regions manga-ocr confidently invents
fluent Japanese. okra checks whether the candidates *agree* (real text reads
the same regardless of preprocessing; noise doesn't) plus a log-prob floor.
Low-confidence results are **not** copied — you get a "no confident text"
notification showing the guess. Thresholds: `MIN_AGREEMENT`/`MIN_SCORE` in
`src/okra/ocr.py`; each run's `agreement` and scores are in `result.json`.

**Why manga-ocr**: it is trained on manga (stylized fonts, busy backgrounds,
vertical text) and recognizes a whole crop at once, so there's no fragile
character-segmentation step. Tesseract does fine on clean text but falls apart
on outlined/textured game text.

**Why the cropping matters**: manga-ocr squashes its input to 224×224. A loose
selection around a one-line dialogue box wastes most of that resolution;
cropping + line splitting took the synthetic benchmark from 0.30 to 0.04 CER.

## Debugging bad results

Every capture is saved to `~/.cache/okra/runs/<timestamp>/`:
`capture.png`, each preprocessed crop the model saw (`gray_1.png`,
`contrast_2.png`, `loose_1.png`, …), `result.json` (all candidates, scores,
timings, geometry), and `corrected.txt` if you fixed the text in the popup.

To improve recognition, copy a failing `capture.png` into `samples/real/` with
the correct text in a matching `.txt`, then iterate on `src/okra/layout.py` /
`src/okra/ocr.py` with:

```sh
.venv/bin/python tools/eval.py samples/real samples/synthetic
```

`tools/make_samples.py` regenerates the synthetic game-style set.
Daemon log: `$XDG_RUNTIME_DIR/okra.log`.

## Tests

Unit tests run without the model (the engine is faked), so they are fast:

```sh
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest
```

Test doubles live in `tests/mocks.py`. `tools/eval.py` is the other half of the
safety net: it measures recognition quality against `samples/`, which unit tests
deliberately do not.
