# A beginner's guide to this project

This guide explains every idea used in the repository in plain language, in the
order you would explain it to someone in an interview. Each section ends with a
short "say it in one sentence" line you can reuse.

---

## 1. What is animal re-identification?

**Species recognition** answers "what animal is this?" (a lynx).
**Re-identification (re-ID)** answers "*which* lynx is this?" (Lynx #37, the one
we photographed last spring).

Ecologists need re-ID to count populations, follow individuals over years and
study behaviour, without catching or tagging the animals. Many species carry a
natural "barcode": coat spots on lynx and tigers, yellow patterns on fire
salamanders, the scales on a sea turtle's face, the black-and-white patches on
Holstein cows. Computer vision can read these barcodes from camera-trap or
hand-held photos.

> **One sentence:** re-ID recognises individual animals from their natural markings,
> so researchers can monitor populations without tagging them.

## 2. Why it is a *retrieval* problem, not a classification problem

A normal classifier has a fixed list of classes. In re-ID the list of
individuals keeps growing: new animals are born, migrate in, or simply have not
been photographed yet. So instead of a classifier we use **retrieval**:

1. Turn every photo into a vector of numbers, an **embedding** (here 384 or 768 numbers).
2. Keep a **gallery**: embeddings of photos whose identity we know.
3. For a new **query** photo, find the gallery photo whose embedding is most
   similar, and predict that individual.

Similarity is **cosine similarity**: the cosine of the angle between two
vectors. 1 means same direction (very similar), 0 means unrelated.

> **One sentence:** we embed photos and match a query to its nearest gallery photo,
> because the set of individuals is open-ended.

## 3. Open-set: "have we ever seen this animal before?"

In the real world some queries are animals that are **not in the gallery at all**.
A closed-set system would still return its nearest neighbour, wrongly giving the
new animal an old name. An **open-set** system must also say "new individual".

We do this with a **threshold**: if the best similarity is below it, answer
"new". Choosing the threshold is a trade-off:

* high threshold → many known animals are wrongly called "new",
* low threshold → many new animals are wrongly given an old name.

We measure both sides, following the AnimalCLEF competition run by the
WildlifeDatasets team:

* **BAKS** (balanced accuracy on known samples): of queries showing animals that
  *are* in the gallery, how many get the correct name *and* pass the threshold?
* **BAUS** (balanced accuracy on unknown samples): of queries showing *new*
  animals, how many are correctly flagged as new?
* **Geometric mean** √(BAKS × BAUS): one number that is only high when both are high.

"Balanced" means we average per individual, so an animal with 200 photos does
not count 200 times more than an animal with 2 photos.

We also report **AUROC** for "known vs new": the probability that a random
known query has a higher best-match similarity than a random new query. 0.5 is
a coin flip, 1.0 is perfect separation. It does not depend on the threshold.

**Important:** the threshold is chosen on a *validation* set of animals and then
applied, unchanged, to *different* test animals. Tuning it on the test set
would be cheating.

> **One sentence:** open-set re-ID must both name known animals and recognise
> new ones, so we report both sides (BAKS and BAUS) at a threshold tuned on
> separate validation animals.

## 4. How the data is split (and why it matters so much)

We use the public AnimalCLEF 2026 training data for three species:

| species | photos | individuals | notes |
|---|---|---|---|
| Eurasian lynx | 2,957 | 77 | camera traps, background already removed |
| Fire salamander | 1,388 | 587 | hand-held photos, many animals seen only once |
| Loggerhead sea turtle | 8,729 | 438 | underwater photos of the head, 2010–2022 |

For each species we split **individuals** into three groups: *known* (in the
gallery), *unknown-validation* (only used to tune the threshold) and
*unknown-test* (only used for final numbers). Photos of known animals are split
into gallery and queries in two ways:

* **Random split:** photos are shuffled. Two near-identical frames from the
  same dive or the same day can end up on both sides, which makes matching easy.
* **Time-aware split:** the earliest photos of each animal form the gallery and
  later photos are queries. This mimics real use: you built your database last
  year and want to recognise animals this year.

We repeat everything with 3 random seeds and report mean ± standard deviation.

> **One sentence:** random splits leak near-duplicate photos across gallery and
> query, so we also use a time-aware split that mimics real deployment.

## 5. Feature extractors (backbones)

We do not train big networks (no GPU). We use **frozen** pretrained models and
compare them:

* **DINOv2** (Meta, 2023): a Vision Transformer trained with **self-supervised
  learning** on 142 million generic images, no labels at all. It learns by making
  two different crops of the same image produce similar outputs (student–teacher
  distillation). Its features are known to transfer well to fine-grained tasks.
* **MegaDescriptor** (WildlifeDatasets, 2024): a Swin Transformer trained *with*
  identity labels on dozens of animal re-ID datasets. Caveat: those datasets
  include SeaTurtleID2022, so its sea turtle numbers are not a fair "unseen
  species" test.

A **Vision Transformer (ViT)** cuts the image into 14×14-pixel patches (a 16×16
grid for a 224×224 image), turns each patch into a token, and lets all tokens
exchange information through **self-attention**. A special **CLS token** summarises
the whole image; we use it as the embedding.

> **One sentence:** we compare a self-supervised generic model (DINOv2) with a
> supervised animal-specific one (MegaDescriptor), both frozen.

## 6. ArcFace: a light-weight learned projection

On top of frozen features we train a tiny head: one linear layer that maps the
feature to a 256-number embedding, trained with **ArcFace loss** on gallery
photos of known animals only.

ArcFace keeps one "centre" vector per individual on the unit sphere and asks
each photo to be closer to its own centre *by an extra angular margin* (0.3
radians) than to any other centre. This squeezes photos of the same animal
together and pushes different animals apart, which is exactly what nearest-
neighbour matching needs. It is the same loss used in human face recognition.

Because only one layer is trained, it runs in seconds on a laptop CPU.

> **One sentence:** ArcFace adds an angular margin between individuals, making
> embeddings of the same animal tighter and different animals further apart.

## 7. Is the model looking at the animal or the background?

A model can "cheat" by recognising the place (the same rock, the same camera)
instead of the animal. The Bristol lab studies exactly this for chimpanzee
behaviour (PanAf-FGBG, CVPR 2025), where backgrounds hurt generalisation to new
camera locations.

We test it **without any labels or boxes**:

1. **Foreground masks for free.** The first principal component (PCA) of
   DINOv2's patch tokens separates the main object from the background. We
   orient it so that border patches count as background.
2. **Token pooling.** We average the tokens of foreground patches only
   (`fg_mean`) or background patches only (`bg_mean`).
3. **Pixel masking.** We grey out the background pixels (`pixels_fg_only`) or the
   animal pixels (`pixels_bg_only`) and run the model again.

Step 3 is needed because of a subtle point: in a Vision Transformer every token
attends to every other token, so a "background" token can still contain
information about the animal. Our lynx images already have a black background,
and yet the background *tokens* still identify the lynx 47% of the time; that
is information leaking through attention, not real background. When we grey out
the lynx pixels instead, accuracy falls to 15% (mostly from the silhouette).

What we found with the pixel test:

* **Sea turtles:** with the turtle hidden, the water and seagrass alone still pick
  the right turtle 12% of the time (time split) and 22% (random split), against a
  chance level of 0.5%.
* **Salamanders:** the background (rock, moss, the photographer's hand) is almost as
  informative as the animal itself (9% vs 11%).
* The effect is stronger with random splits, because the same dive or the same rock
  appears in both gallery and query.

> **One sentence:** with label-free DINOv2 masks we showed that backgrounds alone
> re-identify turtles and salamanders far above chance, and that shortcut tests in
> ViTs must mask pixels, because background tokens leak animal information.

## 8. Explaining a single match: occlusion maps

To see *where* the model looks for one match, we slide a grey square over the
query photo and measure how much the similarity to the matched gallery photo
drops. Big drop = important region. Good matches should light up on the
markings (spots, scales), not on hands, water or rocks.

> **One sentence:** occlusion maps show which parts of the photo a match depends on,
> by hiding patches and watching the similarity fall.

## 9. Honest limitations

* Images are squashed to 224×224, which loses fine detail (hurts salamanders and turtles).
* Only a linear head is trained; full fine-tuning would do better but needs a GPU.
* MegaDescriptor has seen SeaTurtleID2022 during its training.
* The PCA foreground masks are rough (patch-level, 14-pixel blocks).
* Three seeds give a rough idea of variance, not tight confidence intervals.

## 10. Glossary

| term | meaning |
|---|---|
| embedding | a vector of numbers that represents an image |
| gallery / query | photos with known identity / photos we want to identify |
| cosine similarity | similarity of two vectors by the angle between them |
| top-1 / top-5 | correct individual is the first / among the first five matches |
| open-set | some queries are individuals never seen before |
| self-supervised | trained without human labels |
| frozen backbone | a pretrained network whose weights we do not change |
| ArcFace | a loss that adds an angular margin between classes |
| AUROC | threshold-free score for separating two groups (0.5 = chance) |
| data leakage | test data that is too similar to training data, inflating scores |

## 11. The project in 60 seconds (practise saying this out loud)

> "I built an open-set re-identification benchmark on three species from the public
> AnimalCLEF data: lynx, fire salamanders and sea turtles. I compared frozen DINOv2
> and MegaDescriptor features, with and without a small ArcFace head, and evaluated
> both naming known animals and flagging new ones, with the threshold tuned on
> separate animals. Three things stood out. First, random splits overstate accuracy:
> a time-aware split halves salamander accuracy. Second, a one-layer ArcFace head on
> self-supervised DINOv2 features gives large gains on a CPU, and DINOv2 beats the
> animal-specific MegaDescriptor on species it was not tuned for. Third, using
> label-free masks from DINOv2, I showed that backgrounds alone re-identify turtles
> and salamanders far above chance, which links to the lab's PanAf-FGBG work, and
> that in transformers you have to mask pixels, not tokens, to test this."

## 12. Questions you may be asked, with short answers

**Why not just train a classifier over all individuals?**
Because new individuals keep appearing. A classifier has a fixed set of classes;
retrieval with a gallery can add a new animal by adding its photo.

**Why is open-set accuracy so much lower than top-1?**
Because one similarity threshold must serve all animals. Some known animals look
different between encounters (light, angle, growth), so their best match falls
below the threshold and they are wrongly called "new".

**Why did ArcFace help so much on turtles but little on salamanders?**
Turtles have many photos per individual in the gallery (about 10), so the head
learns a good metric. Most salamanders have one or two photos, which gives ArcFace
very little to learn from.

**Why do you trust the time split more?**
It matches deployment: you build the gallery from past surveys and identify
animals in new ones. Random splits put near-duplicate frames of one encounter on
both sides.

**How would you remove the background shortcut?**
Mask or replace backgrounds during training (for example paste the animal onto
backgrounds from other sites), add a penalty when the background-only embedding
can predict identity, or normalise features per camera site, similar to the
latent-space normalisation in PanAf-FGBG.

**What would you do with a GPU and more time?**
Fine-tune the backbone with ArcFace at higher resolution, test on video by pooling
over frames, and try vision-language descriptions of markings (as in the lab's
tiger "dermatoglyphic" text work) for more explainable matches.

**What are the weaknesses of your study?**
Low resolution, only a linear head, coarse masks, three seeds, and MegaDescriptor
has already seen the sea turtle data.
