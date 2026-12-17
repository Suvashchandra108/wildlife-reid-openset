# wildlife-reid-openset

**Which individual animal is this, and have we ever seen it before?**
Open-set re-identification of lynx, fire salamanders and sea turtles with frozen
foundation-model features, a light ArcFace head, and label-free tests of whether
the model looks at the animal or at the background.

Everything runs on a 4-core laptop CPU. New to the topic? Start with the
**[beginner's guide](docs/GUIDE.md)**, which explains every idea used here.

![What a match relies on](figures/occlusion_matches.png)

## The question

Camera traps and field photos let ecologists follow *individual* animals by their
natural markings. A deployed system faces two problems that benchmarks often hide:

1. **New individuals keep appearing.** The system must say "this is a new animal",
   not force the nearest known name (*open-set* re-ID).
2. **Shortcuts.** A model can match two photos because the rock, the hand or
   the water looks the same, not because the animal is the same. This is the
   re-ID version of the background effect studied for chimpanzee behaviour
   recognition in PanAf-FGBG (Brookes et al., CVPR 2025).

## Data and protocol

Public [AnimalCLEF 2026](https://huggingface.co/datasets/BVRA/animal-clef-2026)
training data (labelled part only):

| species | photos | individuals | setting |
|---|---:|---:|---|
| Eurasian lynx | 2,957 | 77 | camera traps, animal already cut out on black |
| fire salamander | 1,388 | 587 | hand-held field photos, 2017–2024 |
| loggerhead sea turtle | 8,729 | 438 | underwater head photos, 2010–2022 |

* Individuals are split into **known** (50%, in the gallery), **unknown-validation**
  (15%) and **unknown-test** (35%). Singletons are only ever unknown.
* Photos of known animals are split into gallery and queries either **at random**
  or **by time** (earliest photos form the gallery, later encounters are queries).
* The "new individual" threshold is tuned on validation animals only, then applied to
  different test animals.
* Metrics: top-1/top-5 on known queries; **BAKS** / **BAUS** (balanced accuracy on
  known / unknown samples, the AnimalCLEF metrics) and their geometric mean;
  AUROC for known vs new from the top-1 similarity.
* 3 seeds per setting; tables show means (std in `results/summary.csv`).

Backbones (frozen, 224×224): **DINOv2** ViT-S/14 and ViT-B/14 (self-supervised,
generic images) and **MegaDescriptor-T** (Swin-T supervised on animal re-ID
datasets). On top, a one-layer **ArcFace** projection is trained on gallery photos
only.

## Results

### 1. Random splits flatter the model

![split gap](figures/split_gap.png)

Moving from a random to a time-aware split roughly **halves top-1 accuracy on
salamanders** (DINOv2-S 0.22 → 0.11) and cuts it by **40% on sea turtles**
(0.39 → 0.24). Random splits put photos from the same encounter on both sides.
All numbers below use the time-aware split (lynx has no dates, so random).

### 2. Closed-set and open-set accuracy

| species | backbone | top-1 frozen | top-1 ArcFace | BAKS | BAUS | open-set score | AUROC new |
|---|---|---:|---:|---:|---:|---:|---:|
| lynx | DINOv2-S | 0.557 | **0.647** | 0.282 | 0.719 | 0.450 | 0.681 |
| lynx | DINOv2-B | 0.559 | **0.647** | 0.320 | 0.685 | **0.468** | 0.679 |
| lynx | MegaDescriptor-T | 0.530 | 0.565 | 0.270 | 0.654 | 0.416 | 0.645 |
| salamander | DINOv2-S | 0.110 | 0.134 | 0.083 | 0.863 | 0.266 | 0.485 |
| salamander | DINOv2-B | 0.119 | **0.141** | 0.101 | 0.900 | **0.300** | 0.503 |
| salamander | MegaDescriptor-T | 0.098 | 0.097 | 0.061 | 0.878 | 0.231 | 0.485 |
| sea turtle | DINOv2-S | 0.241 | 0.421 | 0.294 | 0.749 | 0.469 | 0.614 |
| sea turtle | DINOv2-B | 0.253 | 0.444 | 0.300 | 0.759 | 0.477 | 0.614 |
| sea turtle | MegaDescriptor-T* | 0.591 | **0.636** | 0.411 | 0.870 | **0.598** | 0.750 |

BAKS, BAUS, open-set score and AUROC are for the ArcFace head.
\*MegaDescriptor was trained on SeaTurtleID2022, so its turtle numbers are not an unseen-data test.

![open set](figures/open_set.png)

* **A one-layer ArcFace head helps everywhere**: +9 points top-1 on lynx and
  +18 points on turtles for DINOv2, trained in seconds on a CPU.
* **Self-supervised generic features beat the animal-specific model on
  species it was not tuned for**: DINOv2 is ahead of MegaDescriptor-T on lynx and
  salamanders.
* **Open-set is the hard part.** Telling a known animal from a new one by
  similarity alone is close to chance on salamanders (AUROC ≈ 0.5) and modest
  elsewhere (0.61–0.75), so BAKS stays well below closed-set top-1.

### 3. Animal or background?

Label-free foreground masks come from the first PCA component of DINOv2 patch
tokens (no boxes or masks needed):

![masks](figures/fg_masks.png)

We then compare descriptors from the whole image (`cls`), from animal tokens
(`fg_mean`) or background tokens (`bg_mean`), and from images whose background
(`pixels_fg_only`) or animal (`pixels_bg_only`) pixels are greyed out
(DINOv2-S, frozen, time split; lynx random):

![foreground](figures/foreground.png)

| top-1 | cls | animal pixels only | background pixels only | background tokens | chance |
|---|---:|---:|---:|---:|---:|
| lynx | 0.557 | 0.530 | 0.151 | 0.472 | 0.028 |
| salamander | 0.110 | 0.110 | **0.090** | 0.100 | 0.007 |
| sea turtle | 0.241 | 0.226 | **0.121** | 0.130 | 0.005 |
| sea turtle (random split) | 0.393 | 0.350 | **0.220** | 0.259 | 0.005 |

* **Background alone re-identifies animals far above chance.** With the turtle
  hidden, the surrounding water and seagrass still find the right turtle 12–22%
  of the time (chance 0.5%); for salamanders the background is almost as
  informative as the animal. The effect is larger under the random split, where
  the same dive or the same rock appears in gallery and query.
* **Token pooling is not a valid background test for ViTs.** Lynx images have
  a pure black background, yet averaging the "background" tokens still gives 47%
  top-1. Attention mixes animal information into every token. Only masking pixels
  removes it (15%, mostly the silhouette).
* Occlusion maps (top figure) show the same thing for single matches: one turtle
  match appears to depend on seagrass at the image edge, and the salamander matches are
  near-duplicate photos on the same rock.

## Limitations

* 224×224 squashed images lose fine detail; tiling or higher resolution would help salamanders and turtles.
* Only a linear head is trained; partial fine-tuning of the backbone needs a GPU.
* PCA masks are coarse (14-pixel patches) and the greyed pixels are themselves a distribution shift.
* MegaDescriptor has seen SeaTurtleID2022 during training.

## Next steps

* Calibrated open-set decisions (per-species thresholds, score normalisation, or a
  "new individual" classifier on similarity statistics).
* Background-invariant training: mask or swap backgrounds during ArcFace training
  and measure the time-split gain.
* Video: pool features over a camera-trap clip rather than single frames.

## Reproduce

```bash
pip install -r requirements.txt
# AnimalCLEF 2026 training data (1.3 GB)
curl -L -o train.zip https://huggingface.co/datasets/BVRA/animal-clef-2026/resolve/main/data/train.zip
curl -L -o metadata.csv https://huggingface.co/datasets/BVRA/animal-clef-2026/resolve/main/metadata.csv

python scripts/prepare.py --zip train.zip --meta metadata.csv      # 224px cache + splits (~3 min)
for b in dinov2_s dinov2_b megadesc_t; do python scripts/extract.py --backbone $b; done
python scripts/evaluate.py --backbones dinov2_s dinov2_b megadesc_t
python scripts/extract_tokens.py --backbone dinov2_s               # patch tokens for masks
python scripts/masked_extract.py --backbone dinov2_s               # greyed-pixel features
python scripts/foreground_eval.py --backbone dinov2_s
python scripts/explain_matches.py && python scripts/make_figures.py
pytest -q
```

Feature extraction takes 7–25 minutes per backbone on a 4-core CPU and resumes if interrupted.

```
src/reid/     splits.py  metrics.py  features.py  arcface.py  foreground.py  explain.py
scripts/      prepare, extract, evaluate, foreground and explanation pipelines, figures
results/      runs.csv (every run), summary.csv (mean/std), foreground_dinov2_s.csv
docs/GUIDE.md beginner's guide to every concept used here
```

## Data and credits

Images: AnimalCLEF 2026 (LynxID2025, SalamanderID2025, SeaTurtleID2022), used for
non-commercial research under the competition and dataset terms; the few
photos shown in the figures are reproduced for illustration with citation.
SeaTurtleID2022 © Kostas Papafitsoros.

* Adam, Čermák, Papafitsoros, Picek. *SeaTurtleID2022: A long-span dataset for reliable sea turtle re-identification.* WACV 2024.
* Čermák, Picek, Adam, Papafitsoros. *WildlifeDatasets: An open-source toolkit for animal re-identification.* WACV 2024.
* Oquab et al. *DINOv2: Learning robust visual features without supervision.* TMLR 2024.
* Deng et al. *ArcFace: Additive angular margin loss for deep face recognition.* CVPR 2019.
* Brookes et al. *The PanAf-FGBG dataset: Understanding the impact of backgrounds in wildlife behaviour recognition.* CVPR 2025.

Code: MIT licence.
