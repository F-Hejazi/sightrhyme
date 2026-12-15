# SightRhyme: Attribute-Specific Visual Similarity from Frozen Vision Encoders

People are good at noticing when unrelated things look alike: a spiral staircase and a seashell,
a sunset and the glaze on a bowl. Designers, photographers and film editors use that all the time:
they borrow a palette from a street scene, or cut between two shots because the framing matches.
Image search mostly can't do it. Ask for something like a staircase and it returns more
staircases, because standard image embeddings rank pictures by their subject.

SightRhyme is a first step toward search by resemblance. It learns to compare images with respect
to one chosen visual property (camera distance, lighting warmth, lighting direction or color
saturation) from human judgments, using a small model that trains in minutes.

## Overview

**Question.** [TPIPS](https://huggingface.co/datasets/sywang/tpips-odd-one-out) collected human
odd-one-out votes per property ("which of these three images differs in lighting warmth?") and
fine-tuned an 8B-parameter model on them. How much of that judgment can a small, frozen vision
encoder capture?

**Approach.** Each image goes once through a frozen DINOv2 ViT-S/14 (22M parameters), and we cache
features from four depths (blocks 3, 6, 9 and 12). On top, one small head per property
(0.1 to 1.2M parameters) is trained so that the two images people grouped end up close. All heads
train in about 3.4 minutes on one T4 GPU.

**What we found** (TPIPS test split, evaluated once at the end):

- The property heads reach 84 to 94% of the human reference, and on camera distance, warmth and
  direction they beat both untrained features and a head trained on the same votes without being
  told the property. Saturation is the exception.
- DINOv2's final embedding is nearly blind to color; color information sits in early blocks.
- Asking about a different property changes the answer: where people judge distance and warmth
  differently, the two heads are jointly right on 32% of triplets, against 0% for any model that
  ignores the property and 11% for random guessing.
- Limits: the heads separate framing from light and color, but not light from color, and pooled
  shape judgments give no gain over untrained features.
- On 3,000 real photographs from Open Images, the heads retrieve images of other subjects that
  share the chosen property. A demo app lets you try this with your own photo.

| Property | Property head | Same votes, no property | Best untrained | Human reference |
|---|---|---|---|---|
| Camera distance | **0.528** | 0.470 | 0.502 | 0.628 |
| Lighting warmth | **0.564** | 0.536 | 0.515 | 0.600 |
| Lighting direction | **0.541** | 0.516 | 0.484 | 0.605 |
| Color saturation | **0.531** | 0.517 | 0.519 | 0.588 |

Agreement is the share of human votes for the image the model picks as odd one out (the TPIPS
metric), averaged over 3 seeds. The report has confidence intervals, the layer analysis, the
specificity tests, the shape experiment and the real-photo results.

## How it works

```
image ─► resize to 224 px (full frame) ─► frozen DINOv2 ViT-S/14
      ─► CLS token, patch mean and patch std at blocks 3/6/9/12   (cached once)
      ─► standardize ─► head for property a: MLP 4608→256→128, unit length
triplet of images ─► 3 cosine similarities ─► softmax over "which is odd" ─► cross-entropy with the human vote shares
```

## Running the project

### Quick check (any machine, no data needed, about 20 seconds)

```bash
git clone https://github.com/F-Hejazi/sightrhyme.git
cd sightrhyme
pip install -r requirements.txt        # Python 3.10 or newer
python -m pytest -q                    # 33 tests; they use a tiny stand-in for DINOv2
```

### Full pipeline in Google Colab

The project was built and run on Colab's free tier. A GPU runtime (T4) is needed for step 3; every
other step also runs on a CPU runtime. Results are saved to Google Drive, so they survive a
disconnect. The raw TPIPS download (about 26.5 GB) goes on Colab's local disk.

Run each block in a notebook cell.

**Setup**

```python
from google.colab import drive
drive.mount("/content/drive")
```

```python
!git clone -q https://github.com/F-Hejazi/sightrhyme.git /content/sightrhyme
%cd /content/sightrhyme
!pip install -q -r requirements.txt
%env SIGHTRHYME_DATA=/content/tpips
%env SIGHTRHYME_DRIVE=/content/drive/MyDrive/sightrhyme
```

**0. Download TPIPS** (labels and 13 image shards; Adobe Research License)

```python
from huggingface_hub import snapshot_download
snapshot_download("sywang/tpips-odd-one-out", repo_type="dataset", local_dir="/content/tpips")
```

**1–3. Check the labels, index the images, extract features** (step 3 needs the GPU, about 22 minutes)

```python
!python scripts/prepare_labels.py --data-dir $SIGHTRHYME_DATA --out-dir $SIGHTRHYME_DRIVE/results
!python scripts/index_images.py --data-dir $SIGHTRHYME_DATA --index $SIGHTRHYME_DRIVE/image_index.json --report-dir $SIGHTRHYME_DRIVE/results
!python scripts/extract_features.py --data-dir $SIGHTRHYME_DATA
```

**4–6. Baselines, heads and analyses on the validation split** (training takes about 3.4 minutes on a T4, longer on a CPU)

```python
!python scripts/run_baselines.py --label-dir $SIGHTRHYME_DATA --split val
!python scripts/train_heads.py --label-dir $SIGHTRHYME_DATA
!python scripts/analyze_specificity.py --label-dir $SIGHTRHYME_DATA --split val
!python scripts/shape_gate.py --label-dir $SIGHTRHYME_DATA
```

**7. Final evaluation on the test split** (no training or model selection happens here)

```python
!python scripts/run_baselines.py --label-dir $SIGHTRHYME_DATA --split test
!python scripts/score_heads.py --label-dir $SIGHTRHYME_DATA --split test
!python scripts/analyze_specificity.py --label-dir $SIGHTRHYME_DATA --split test
!python scripts/shape_gate.py --label-dir $SIGHTRHYME_DATA --evaluate-only --split test
```

**8. Real-photo gallery and retrieval metrics** (downloads 3,000 Open Images photos)

```python
!python scripts/build_gallery.py --n 3000
!python scripts/gallery_retrieval.py
```

Every script prints its results and writes JSON or CSV files under
`/content/drive/MyDrive/sightrhyme/results/`, with a `meta.json` recording the model revision,
code commit and library versions. Steps 4 to 7 use only the cached features and the labels, not
the images, so after a disconnect you can rerun the setup cell and continue from where you stopped. The label steps
read the TPIPS `.jsonl` files from `$SIGHTRHYME_DATA`; if the local disk was reset, download them
again or point `--label-dir` at a copy on Drive.

### Demo

The demo needs the trained heads (step 5) and the gallery (step 8). It runs on a CPU runtime.

```python
!python demo/app.py --share
```

Open the `https://….gradio.live` link it prints. Upload a photo or pick a gallery example, choose
a property and press Search. *Favor different subjects* pushes results away from your photo's
subject. The first upload takes longer because it loads DINOv2.

### Running outside Colab

Set the two folders before running anything; the commands above stay the same without the `!`
and `%` prefixes:

```bash
export SIGHTRHYME_DATA=/path/to/tpips             # TPIPS download
export SIGHTRHYME_DRIVE=/path/to/sightrhyme_out    # features, results, gallery
```

`build_gallery.py` caches the Open Images metadata in `/content/openimages_meta` by default; pass
`--meta-dir` to put it elsewhere. Run `demo/app.py` without `--share` to open it on localhost.

## Repository layout

```
src/sightrhyme/   library: labels, image index, features, data, heads, evaluation, retrieval
scripts/          one script per pipeline step, in the order above
configs/          attributes.json (property names), splits.json (frozen train/val/test triplet ids)
demo/app.py       Gradio retrieval demo
tests/            unit and end-to-end tests
docs/             credits for the photos shown in the report
```

## Data and licenses

- Code: MIT (see `LICENSE`).
- TPIPS: Adobe Research License (noncommercial research and teaching). Its images are not
  included in this repository.
- Gallery photos: Open Images V7 validation set, credited to their authors under their stated
  licenses (mostly CC BY 2.0). They are downloaded by `build_gallery.py`, not included here.
  Credits for the photos shown in the report are in `docs/gallery_examples_credits.txt`.
