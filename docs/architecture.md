# How okra works

Run `okra` to, drag a box around Japanese text,
and it lands on your clipboard about a second later.

```
your keybind → `okra`
  │
  ├─ slurp ............ you drag a rectangle; it prints "297,702 546x67"
  ├─ grim ............. screenshots exactly that rectangle
  │
  ├─ okra daemon (model already in RAM)
  │    ├─ layout.py ... where are the letters? crop tight, split into
  │    │               lines, split long lines into chunks
  │    ├─ ocr.py ...... clean each piece 2 ways, read them all at once
  │    └─ ocr.py ...... do the readings agree? if not, refuse
  │
  └─ wl-copy .......... text on the clipboard + a notification
```

## The pieces

The package lives under `src/okra/` (the [src layout][src]: `import okra`
resolves to the installed package, never to the source tree sitting next to
the tests). `tests/` and `tools/` sit beside it at the repo root.

[src]: https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/

| file (in `src/okra/`) | job | built on |
|---|---|---|
| `cli.py` | the `okra` command, run folders, what the user sees | argparse |
| `capture.py` | select a region, screenshot it | `slurp`, `grim` |
| `layout.py` | find the text, crop it, cut it into pieces | OpenCV, numpy |
| `ocr.py` | image → Japanese text, plus a confidence judgement | manga-ocr, PyTorch |
| `server.py` | keeps the model loaded between captures | Unix socket |
| `output.py` | clipboard, notification, editable popup | `wl-copy`, `notify-send`, `zenity` |
| `tools/eval.py` (repo root) | measures whether a change helped | — |

**manga-ocr** is the actual recognizer: a neural model trained on manga, which
is why it survives stylized fonts, outlines, drop shadows and vertical text
that ordinary OCR (Tesseract) mangles. It lives in `~/.cache/huggingface`
(~450 MB) and runs on the CPU through PyTorch. It reads a whole crop at once
and returns a string — there is no per-character segmentation step to go wrong.

## The three ideas that carry the quality

Everything else is plumbing. These three are why it works, and each is backed
by a measurement you can reproduce with `tools/eval.py`.

### 1. Crop to the text before reading it

**manga-ocr resizes whatever you give it to 224×224 pixels.** That single fact
drives most of the design. A loose selection around a dialogue box spends most
of those pixels on empty background, and the text comes out garbled.

So `layout.py` finds the strokes (morphological gradient + Otsu threshold),
throws away box frames and speckle, crops tight, and splits stacked lines so
each line is read separately.

> Measured: 0.30 → 0.04 character error rate on the synthetic set.

### 2. Split long lines into chunks

Same fact, second consequence. A 15-character line squeezed into 224 pixels
leaves ~15 pixels per character — enough for common kanji, not enough for rare
ones, which collapse into lookalikes.

A real case, `samples/real/shrine_name.png`: 砥鹿神社 was read as 西鹿神社.
Split the line in two and it reads correctly, with the model's own confidence
going from −0.0054 to −0.0000.

`layout.chunks()` cuts wide lines at inter-character gaps until each piece is
about 4× wider than tall (`TARGET_ASPECT`).

### 3. Cross-check readings instead of trusting one

Pointed at a texture or an empty region, manga-ocr **invents fluent Japanese**.
It is a language model; producing plausible sentences is what it does. Its own
confidence score barely distinguishes that from real text (−0.03..−0.09 on
garbage vs ≥ −0.02 on real text — overlapping ranges).

What does distinguish them: real text reads the same however you clean up the
image; noise reads differently every time. So each piece is prepared two ways
(`gray`, `contrast`) plus an uncropped fallback (`loose`), all decoded in one
batch, and the readings are compared. Disagreement ⇒ nothing is copied, and you
get a "no confident text" notification with the guess.

> Measured: on a wallpaper texture the readings matched 20%; on all real
> samples they match ~100%.

**Its blind spot, honestly:** `gray` and `contrast` usually agree because they
are nearly the same image, so agreement proves the reading is *stable*, not
that it is *correct*. The 砥鹿 case scored agreement 1.0 while being wrong.
This check catches hallucination-from-noise; it does not catch a misread kanji.

## Why there is a daemon

Loading the model takes ~7 seconds; recognizing takes ~0.5. Paying 7 seconds
per lookup would make the tool useless mid-game, so the first `okra` starts a
background process that holds the model in memory and listens on a Unix socket
(`$XDG_RUNTIME_DIR/okra.sock`). Every later capture is a short message to it.

A Unix socket is just a file two programs use as a phone line. The protocol is
one line of JSON each way — see `server.py`.

`okra stop` ends it. The daemon does *not* reload code, so **restart it after
editing `ocr.py` or `layout.py`** or you will be testing the old version.

## Debugging a bad result

Every capture is saved under `~/.cache/okra/runs/<timestamp>/`:

- `capture.png` — exactly what was grabbed off the screen
- `gray_1.png`, `contrast_2.png`, `loose_1.png` … — every piece the model saw,
  after cropping/splitting/cleanup. **Look here first**: if the crop is wrong,
  the problem is `layout.py`, not the model.
- `result.json` — every reading, its score, agreement, timings, geometry
- `corrected.txt` — your fix, if you edited the text in the `--popup` window

`okra last` prints the newest one.

### Turning a failure into a permanent test

```sh
cp ~/.cache/okra/runs/<ts>/capture.png samples/real/thing.png
echo '正しいテキスト' > samples/real/thing.txt
.venv/bin/python tools/eval.py samples/synthetic samples/real
```

`eval.py` prints, per sample, what each variant read and its character error
rate, then the mean. Change something, rerun, see whether the number moved.
It runs the model in-process, so it always uses your edited code.

To prove to yourself that a mechanism matters, switch it off and rerun: set
`TARGET_ASPECT = 1000` (no chunking) or make `segment()` return `None, []`
(no cropping), and watch the error rate climb.

## Knobs

| constant | file | does what |
|---|---|---|
| `TARGET_ASPECT` | `layout.py` | how aggressively long lines are chunked |
| `MIN_AGREEMENT` | `ocr.py` | how much the readings must match to be copied |
| `MIN_SCORE` | `ocr.py` | log-prob floor (secondary guard) |
| `VARIANTS` | `ocr.py` | the image cleanups; `v_inverted` is defined but unused |
| `KEEP_RUNS` | `cli.py` | how many debug runs to keep (200) |

## Known limits

- **Thresholds are tuned on very little data** — 8 synthetic images, one real
  capture, one wallpaper. Expect to retune as `samples/real/` grows.
- **Rare proper nouns are the weak spot** (place and character names), exactly
  where a learner most needs help and least able to check.
- **Vertical text works only as a single column**; multi-column vertical
  dialogue is not split.
- **CPU only.** ~0.5–1.5 s per capture. The RX 6600 could run it via the ROCm
  build of PyTorch if that ever feels slow.
- **No dictionary lookup yet.** A JMdict check could rerank readings — 砥鹿神社
  is a real name, 西鹿神社 is not, which is a signal the model doesn't use.

## Glossary

- **Wayland** — the display system. Programs cannot freely screenshot each
  other, so capture goes through `grim`/`slurp`, which ask the compositor.
  X11-era tools (`scrot`, `import`) simply do not work here. Those two talk
  the wlroots screencopy protocol, which is why okra targets wlroots-based
  compositors (Sway, Hyprland, river, …) rather than GNOME or KDE.
- **Otsu threshold** — automatically picks the brightness cutoff separating
  "ink" from "background" instead of hardcoding one.
- **Morphological gradient** — local brightness change; high at character
  edges, which is how strokes are found without knowing text colour.
- **Beam search / log-prob** — the model explores several possible sentences
  and scores each; the score is an average per-character confidence, always
  negative, closer to 0 = more certain.
- **CER (character error rate)** — fraction of characters wrong. 0.04 = 4%.
