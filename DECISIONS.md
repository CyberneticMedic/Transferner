# Decision log
Newest at the bottom. Format: ID · date · decision · why.

- **D-001 · 2026-11-05 · Research focus:** the most efficient way to run BioCLIP 2.5 Huge on a phone, plus a live scanner. The forager-safety framing is application context only.
- **D-002 · 2026-11-05 · Two stages:** live MNv4 detector (genus/family) → user captures a still → BioCLIP species ID. All inference on-device.
- **D-003 · 2026-11-05 · Target hardware:** Pixel 9 Pro (Tensor G4). Fallbacks are Pixel 8/7 and generic arm64 through the GPU/CPU delegates. Training on the RX 7900 XTX with ROCm.
- **D-004 · 2026-11-05 · Labels:** the class is the species. Edible/utility/toxic/conditional is a multi-label lookup per (species, part), not predicted. Contact and ingestion toxicity are separate flags.
- **D-005 · 2026-11-05 · Trait sources:** USDA PLANTS, FDA PLANTOX, NC State Plant Toolbox, Clemson HGIC, other state extensions. Every row is cited. On conflicts, the more toxic label wins.
- **D-006 · 2026-11-05 · Species universe:** every forage-relevant regional species, including trees, vines, roots, sedges, mosses and liverworts. Regional GBIF count ≥ 20, plus a must-include list and look-alike groups.
- **D-007 · 2026-11-05 · Training images** can come from anywhere if labeled. The test set is regional, leakage-free, and has a date cutoff.
- **D-008 · 2026-11-05 · OOD:** plants not in the label set are ignored. No open-set rejection.
- **D-009 · 2026-11-05 · Caps:** 500 per species, 2× for toxic or look-alike species.
- **D-010 · 2026-11-05 · BioCLIP adaptation:** zero-shot baseline → text-initialised linear probe (main). LoRA is optional and experimental.
- **D-011 · 2026-11-05 · Quantization:** detector gets full INT8, with PTQ and QAT both reported. BioCLIP gets weight-only INT8/INT4 with FP16 activations by default, and partial W8A8 is tried for the NPU. Budget ≤ 10 s.
- **D-012 · 2026-11-05 · Detector:** SSDLite on MNv4-Conv-Medium (pure conv, NPU-friendly, Apache-licensed). YOLO is a comparison only (AGPL). Boxes are pseudo-labeled with OWLv2. 10–30 inferences/s over full-fps passthrough.
- **D-013 · 2026-11-05 · Output UX:** Pl@ntNet-style top-5 relative percentages with reference thumbnails, a caution sign plus info tabs, and no safe/unsafe verdict (liability). Temperature calibration is kept so the percentages mean something.
- **D-014 · 2026-11-05 · Later features designed in now:** GPS/season priors (state×month counts recorded during the data pull) and observation logging.
- **D-015 · 2026-11-05 · Organ/part:** the organ tag is stored in the manifest now. Part-aware BioCLIP (prompts or a small organ head) can be added later. The detector stays part-agnostic.
- **D-016 · 2026-11-05 · App:** native Kotlin, Android only, models downloaded on first launch. Logs are CSV.
- **D-017 · 2026-11-05 · No fungi or lichens, ever.** Mushroom mistakes kill, plant-contact mistakes mostly cause rashes. BioCLIP 2.5 is also weak on fungi (33.5% zero-shot).
- **D-018 · 2026-11-05 · Field test set:** Pixel video walks in the region with about 200+ hand-labelled frames (boxes + genus). This is the real test for the live detector, since close-up observation photos don't represent walking use.
- **D-019 · 2026-11-05 · Will ship as a real app:** thumbnails bundled in the app are CC0/CC-BY/public domain only, with attribution. Training images may use any license that allows ML training, and each image's license is recorded in images.parquet so the training set can be re-filtered later.
- **D-020 · 2026-11-05 · Museum/herbarium specimens:** kept for BioCLIP linear-probe training (helps generalization), excluded from detector training.
- **D-021 · 2026-11-16 · Image curation:** training images must come from a curated or verified source, and every image carries a `curation_tier`. Allowed: `institutional_specimen` (herbaria, botanic gardens, museums), `eol_curated` (Encyclopedia of Life partners) and `community_verified` (iNaturalist research grade, which needs ≥ 2/3 community agreement and is the only iNat grade GBIF publishes; Pl@ntNet; observation.org). Dropped: other GBIF observations whose validation varies by publisher, machine IDs, fossils, and licenses that don't permit ML training (all-rights-reserved, "other", unknown). A strict institutional-only subset is one filter away (`configs/data.yaml: curation.allowed_tiers`) and can be reported as an ablation. Refines D-007.
- **D-022 · 2026-11-16 · Leakage-free test pool:** BioCLIP 2.5's ToL-200M images come from the GBIF snapshot of 2024-05-01 (doi:10.15468/dl.bfv433), so `test_min_event_date = 2024-06-01`. Only ~2.4K regional Pl@ntNet records are that recent, against ~670K iNaturalist research-grade ones, so the test pool is regional Pl@ntNet **and** iNaturalist, up to 50 observations per species, and phash-distinct from every ToL image of the species. Recent regional observations beyond the test quota go to train/val. Refines D-007 and the DATA.md note that Pl@ntNet is the main test source.
- **D-023 · 2026-11-17 · Download wide, select later:** keep the full D-006 label set (4,411 regional species: 3,890 vascular, 346 mosses, 175 liverworts) and download images for all of it. Disk is not the constraint, so narrowing the trained species set is a later selection step over manifests, not a reason to skip downloads. Trait data (USDA PLANTS etc.) and the GBIF download DOI are deferred.
- **D-024 · 2026-11-18 · Model selection on regional val:** probe checkpoints, hyperparameters and the calibration temperature are chosen on the regional slice of val (recent iNaturalist/Pl@ntNet photos that overflowed the test quota, ~20K images), never on test. 93% of val is TreeOfLife, which BioCLIP 2.5 was pretrained on: selecting on whole val picked an epoch-0 checkpoint while train loss kept falling, and a temperature fitted there under-corrects deployment-distribution confidence. Whole-val numbers are still reported for reference.
- **D-025 · 2026-11-18 · Probe recipe:** 10 epochs, AdamW lr 1e-3 with one-cycle, anchor 1.0 to the text init, logit adjustment τ = 0.5 (train on logits + τ·log train prior, predict without), all rows trainable, no label smoothing. Selected on regional val from a 17-run sweep (`results/tables/bioclip_probe.csv`). τ = 0.5 over τ = 0 trades 0.26 pt regional val for +5.2 pt on rare-species val; the two finalists were then both run on test (84.9% vs 84.8% top-1), so test saw two candidates, not one. Test (176,590 recent regional photos, 3,728 species): zero-shot 82.1% → probe 84.9% top-1 (95% CI 84.7–85.1, observation bootstrap), top-5 95.7% → 96.4%, ECE 0.085 → 0.005 after temperature 1.39. Open issue: species with < 20 training images (54 in test) fall from 26.9% zero-shot to 13.5%, and val cannot see it because their val images are ToL images; fixing it needs a regional validation slice for rare species.
- **D-026 · 2026-11-19 · Rare species: out-of-region validation and training photos.** The D-025 probe fell below zero-shot on species with < 20 training images (13.5% vs 26.9% test top-1), and val could not see it because those species have no regional val photos. Added `gbif_external`: iNaturalist research-grade and Pl@ntNet photos dated ≥ 2024-06-01 from **outside** SC/NC/GA/TN for the 681 species with < 100 train images. This yielded 9,046 images for 405 species, split by observation into val_ext (≤ 20 observations per species, 6,735 images) and train_ext (2,257). These photos are deduplicated against and after all other rows and never reach test, and the existing train/val/test assignment was verified unchanged row for row. val_ext reproduces the regression (zero-shot 22.9% vs probe 10.9% on < 20-image species). The probe now trains on train_ext (`train_ext: true`). Test: 85.0% top-1, 96.5% top-5, 78.1% per-species recall, < 20-image species 20.0% (from 13.5%; zero-shot 26.9%). Per-species shrinkage of rare rows toward the text embedding (`shrink_k: 30`) lifts < 20-image species to 40.7% but costs ≥ 0.34 pt regional-val top-1 at every threshold tried (test: −0.6 pt top-1, mosses 68.5% → 63.2%). Under the rule fixed in advance (≤ 0.1 pt regional cost), it is off. It remains a product choice to revisit once location/season priors (D-014) exist, since priors naturally down-weight rare species.
- **D-027 · 2026-11-19 · Trait table, first source: NC State Extension Gardener Plant Toolbox.**
  - **Sources:** FDA PLANTOX is gone (404), and USDA PLANTS returned 504 all night, so the first source is the NC State toolbox. It has no robots.txt and no terms restricting automated access. Pages are fetched at 1 request/s and cached under `$TRANSFERNER_DATA/raw/ncsu/`.
  - **Matching:** label-set species are matched to sitemap pages by accepted name or GBIF synonym (1,646 species). Species without their own page fall back to their genus page (705 more species, 160 genera).
  - **Rules** (`data/traits_build.py`; nothing is inferred beyond what the page states):
    - **Toxic:** a "Poisonous to Humans" section gives one `toxic` row per listed poison part, with `ingestion_toxic = 1` and severity Low/Medium/High → low/moderate/high. "Causes Contact Dermatitis: Yes" sets `contact_toxic`.
    - **Edible:** plant type "Edible" or `#edible <part>` tags give `edible` rows. If no part is named, the part is `unspecified` and the page's edibility text goes in `conditions`.
    - **Conditional:** an edible claim on a page that also has a poison section becomes `conditional`, and so does every edible claim from a genus page. Genus-page toxic rows apply to the congeners as stated.
    - **Missing data:** the absence of a toxic row never means "safe".
  - **Result:** 2,714 rows over 872 species (584 toxic, 190 contact-toxic, 226 edible, 176 conditional). Source pages cover 68% of test images, 89% of the top-500 regional species and 40/43 look-alike species. They cover only 2 of the 521 bryophytes.
  - **DMR baseline** (test, no abstention): zero-shot 6.44% contact / 4.63% ingestion → probe 5.45% / 4.38% (9,078 / 31,187 toxic-species images). With the calibrated probe abstaining below 0.8 confidence, it falls to 1.16% / 0.77% at 83% / 78% coverage.
  - **Open:**
    - USDA PLANTS (retry) and Clemson HGIC as second sources, with the more-toxic-wins merge.
    - Thirteen look-alike *Rubus* species rely on the genus page.
    - The pet-toxicity tags are not used.
- **D-028 · 2026-11-19 · NPU quantization (A2): full static W8A8 with SmoothQuant α = 0.5 passes, and no layer needs to stay FP16.**
  - **Recipe:** all 128 block linears (qkv, out, fc1, fc2) are quantized. Weights are INT8, symmetric per output channel. Activations are INT8, asymmetric per tensor, with static ranges at the 0.01/99.99 percentiles over 1,024 train images. SmoothQuant α = 0.5 is folded into the LayerNorms and V rows. Patch embedding, LayerNorms, attention matmuls, softmax, GELU and the final projection stay FP16 in the simulation (`models/efficient.py`).
  - **Selection (val):** `quant.partial_search` tries k = 0, 4, 8 … FP16 layers and stops at the first k whose regional val reaches 98% of FP16 (88.23%). k = 0 reached it: 88.90% in the search run and 88.75% in the test run, against FP16's 90.03%. The two runs differ because calibration subsampled activations without a seed, so the noise is about ±0.15 pt; the sampler is seeded from now on. val_ext is 49.8–50.0% (FP16: 48.9%).
  - **Test (reported, acceptance):** 83.52% top-1 against FP16's 84.95%. That is −1.43 pt, or 98.32% of FP16, against a threshold of 83.25%. Top-5 is 96.12% (FP16: 96.45%). Species with < 100 train images reach 58.1% (FP16: 58.0%), and ECE is 0.0054. Predictions agree with FP16 on 90.3% of photos, and McNemar p ≈ 3e-123, so the loss is real but inside the budget. Weights are 606 MB.
  - **Safety cost is larger than the top-1 cost:** the dangerous-miss rate (D-027 trait table, test, no abstention) rises from 5.46% to 6.20% for contact and from 4.41% to 4.68% for ingestion. That is +14% and +6% relative, against a −1.7% relative top-1 loss. `w8a8dyn` (5.41% / 4.36%) and `w8a16` (5.44% / 4.36%) leave DMR unchanged. If the NPU path ships, DMR should be checked again on the device build, and it is one more reason to prefer the k = 1 fallback if that recovers most of the loss on val.
  - **Comparison:** the same INT8 with per-token *dynamic* activations (`w8a8dyn`, XNNPACK-style) costs nothing: 84.96% on test, p = 0.69. W8A16 doesn't either: 84.94%, p = 0.74. The static loss therefore comes from per-tensor activation ranges, not from INT8 weights.
  - **Sensitivity (`results/tables/quant_sensitivity.csv`):** quantizing one layer at a time on 1,024 regional val photos, `b1.fc1` dominates. Its cosine distance is 0.0179, which is 3.3× the next layer (`b30.qkv`, 0.0055), and on its own it drops top-1 from 90.4% to 89.2%, about as much as quantizing the whole model does on full val.
  - **Margin caveat:** the test margin is only 0.27 pt. The simulation quantizes linear inputs only; a real NPU compiler may also quantize attention matmuls, softmax or LayerNorm, and its calibration differs. The NPU number therefore has to be measured on the phone. Tonight's fallback check is val-only runs with `b1.fc1` (k = 1) and the top four layers (k = 4) kept in FP16 (`w8a8p_s0.5_k1/k4`; on the device that would be FP16 or 16-bit activations for those layers), which tells the app how much margin one fallback layer buys. **Result for k = 1** (same round): regional val 88.79%, no better than k = 0, so one fallback layer buys nothing. The damage is spread across the network, and the ranking from one-layer-at-a-time sensitivity doesn't add up. k = 4 was dropped. Calibration looks like the better lever: the PT2E histogram-observer export (D-029) reaches cosine 0.974 against FP32, where the simulation's 99.99-percentile ranges reach 0.944. Tighter clipping is catastrophic: the 99.9th percentile gives 59.9% regional val (cosine 0.585), because ViT-H's outlier activation channels carry information and must stay inside the range. The 99.5 run was dropped, and plain min/max ranges (`w8a8_s0.5_p100`, val-only) are queued instead. The histogram observer's error-minimizing ranges sit between the two, and an MSE range search in `fq_act_static` calibration is the next candidate if p100 doesn't help.
  - **Status:** quantization is done per the OVERNIGHT.md gate. Work moves on to structure (A3), combinations (A4) and the per-runtime report (A5).
  - **Superseded in part by D-031:** min/max activation ranges replace the 99.99th percentile, giving test 84.82% (−0.12 pt) and DMR 5.56% / 4.42%.
- **D-029 · 2026-11-19 · Export (A6, x86 feasibility): the image tower converts to LiteRT, and the NPU graph must quantize only the block linears.**
  - **Toolchain:** litert-torch 0.10.0, torch 2.14.1+cpu and ai-edge-litert 2.3.0 in `.venv-export` (`configs/export-constraints.txt`). jax must stay below 0.12.1: jax 0.12.1 (2026-11-18) lowers GELU's erf with `vhlo.fma`, which the converter's StableHLO 1.19 serializer rejects. ExecuTorch 1.6 pins torch 2.15 and would need its own venv; it wasn't tried.
  - **Check** (`export/litert.py`, `results/tables/export_check.csv`): image tower → normalized embedding, compared with PyTorch FP32 on 64 regional val photos (cosine; top-1 under the production head). Latency is single-image x86 XNNPACK with 8 threads.

    | Recipe | Size (MB) | Cosine vs FP32 | Top-1 agreement | x86 latency |
    |---|---|---|---|---|
    | FP16 | 1,208 | 1.0000 | 64/64 | 322 ms |
    | W8 weight-only | 610 | 0.9997 | 64/64 | 325 ms |
    | W8 + dynamic INT8 activations | 610 | 0.998 | 63/64 | 110 ms |
    | Static INT8, linears only, SmoothQuant 0.5 (D-028 scope), 32 calibration images | 620 | 0.975 | 64/64 | 126 ms |

    The PT2E graph of the static INT8 recipe scores 0.974 before conversion, so the converter is faithful.
  - **Do not use the default full-INT8 recipe:** the stock PT2E static recipe also quantizes the residual `add`, `mul` and `cat`, and it destroys the embedding: cosine 0.25 with 0/64 agreement, and 0.245 with SmoothQuant. Per-tensor INT8 cannot hold ViT-H's residual stream.
  - **Decided:** the NPU graph quantizes the 128 block linears (weights per channel, activations static per tensor), and residual adds, LayerNorm, softmax, GELU and attention stay float. This is exactly the D-028 simulation, so D-028's accuracy numbers apply to this graph.
  - **Conversion needs memory:** it peaks at 14–17 GB RSS, because the FP32 module (> 2 GB) is serialized once before quantization. FP32 itself isn't a shipping format; FP16 at 1.2 GB fits in one flatbuffer.
  - **Proxy only; these need the phone:**
    - Tensor G4 latency on the GPU delegate and the NPU.
    - Peak memory.
    - Whether the NPU compiler accepts INT8 linears mixed with float residual ops, or splits the graph into many partitions or CPU fallbacks.
    - On-device accuracy.
  - **On x86 XNNPACK,** weight-only W8 runs at FP16 speed (it saves memory only), and dynamic INT8 is 3× faster.
- **D-030 · 2026-11-19 · Probe recipe: field photos weighted 8× in the loss (Phase B).**
  - **Why:** the round-1 moss diagnosis found that training is 99% ToL. Field photos (regional train rows and train_ext) are 0.9–1.3% of bryophyte training and 7.6% of vascular training, but they're what the phone sees.
  - **Runs** (`results/tables/bioclip_probe.csv`, tags `phaseB_*`, seed 0):
    - Bryophyte weights 2 and 4 lowered `val_ext_bryo`, and the 14.6K unused ToL moss images added +0.26 pt (within noise), so both fail the Phase B rule.
    - A field weight w passes at every value tried. From w = 1 to 32, regional val climbs steadily: 90.03 → 90.62 (2) → 90.93 (3) → 91.27 (5) → 91.50 (8) → 91.68 (12) → 91.77 (16) → 91.91 (24) → 92.00 (32). val_ext rises from 48.83 to 53.2 and `val_ext_bryo` from 30.94 to 33.9.
  - **Selection rule (val only):** regional val and val_ext share observers, places and time with the training rows being upweighted, so they keep rewarding a larger w and can't locate the optimum. The slice that doesn't share them is ToL val of rare species (`val_rare`). It gains slightly at first and then falls: 70.39 → 70.56 (5) → 70.38 (8) → 70.06 (12) → 69.15 (24). The rule is the D-026 guard applied to that slice: take the largest regional val for which `val_rare` loses ≤ 0.1 pt. That gives **w = 8**.
  - **Disclosure:** `linear_probe` always prints test, so test saw all nine candidates, and this guard was written with those numbers on screen. Test peaks at the same w: 84.96 → 85.15 (2), 85.21 (3), 85.28 (5), **85.32 (8)**, 85.29 (12), 85.24 (16), 85.00 (24), 85.20 (32).
  - **Test at w = 8 (reported):** +0.36 pt top-1 overall. Mosses go from 68.47% to 69.27%, liverworts from 67.84% to 69.41%, vascular plants from 85.42% to 85.76%, and species with < 100 train images from 58.09% to 59.58%. Field weighting helps mosses less than it helps everything else; moss domain shift is still the open problem. The next lever is recent field photos for all bryophytes (OVERNIGHT.md Phase B).
  - **Adopted:** `configs/bioclip.yaml: heads.linear_probe.w_field: 8`. Production is retrained, recalibrated and evaluated through the queue (`--tag d030_w_field8`, then `train.calibrate` and `eval.evaluate`). The D-026 head is kept as `artifacts/probe_d026.pt` and `temperature_d026.txt`. **Production result** (`eval.csv`, 05:27): test top-1 85.32% (D-026: 84.95%) and ECE 0.0053 at T = 1.424. DMR without abstention is 5.40% contact and 4.12% ingestion (D-026: 5.45% and 4.37%).
  - **Efficiency sweep:** it still scores every production-head variant with the frozen D-026 head in `artifacts/efficiency/_head/`, so its rows stay comparable. Its retrained-head variants (`base_subset`, `drop2`, `drop4`) now train with w = 8 and stay comparable with one another.
- **D-031 · 2026-11-19 · NPU calibration: per-tensor min/max activation ranges replace D-028's 0.01/99.99 percentiles.**
  - **Why:** D-028's recipe passed the gate by only 0.27 pt and raised contact DMR from 5.46% to 6.20%. Keeping `b1.fc1` in FP16 bought nothing (k = 1). Tighter clipping at the 99.9th percentile collapsed regional val to 59.9%, which pointed at clipping, not rounding, as the source of the loss. ViT-H has a few outlier activation channels. They make up more than 0.01% of the elements and carry information, so any percentile range clips them.
  - **Change:** `--a-pct 100` (`efficient.py`: the range is the exact min/max over the 1,024 calibration images). Everything else is as in D-028: all 128 block linears, per-channel INT8 weights, per-tensor asymmetric INT8 activations, SmoothQuant α = 0.5, k = 0.
  - **Val (selection), `w8a8_s0.5_p100`:** regional val 90.10% (FP16 90.03%; D-028 88.75–88.90%). val_ext 48.86% (FP16 48.89%). Agreement with FP16 is 97.8% and cosine 0.9955 (D-028: 93.0%, 0.944).
  - **Test (reported):** 84.82% top-1, against FP16's 84.95% and D-028's 83.52%. That is −0.12 pt and 99.85% of FP16, which clears the 83.25% threshold by 1.57 pt (D-028: 0.27 pt). Top-5 is 96.41% (FP16 96.45%), species with < 100 train images reach 57.54% (57.98%), and ECE is 0.0045. Predictions agree with FP16 on 97.0% of photos (D-028: 90.3%) at cosine 0.995. McNemar p = 1.6e-4: with n = 176,590 a small loss is still detectable, but it is a twelfth of D-028's. **DMR is 5.56% contact and 4.42% ingestion** (FP16 5.46% / 4.41%; D-028 6.20% / 4.68%), so most of D-028's safety cost is gone.
  - **Deployable graph (x86, `export/litert.py --pt2e-only`, `export_check.csv`):** this is the PT2E linear-only graph that D-029 converts faithfully, run with 128 calibration and 128 check images. With `MinMaxObserver` on activations: cosine 0.9951 (min 0.984), 127/128 agreement, and the same top-1 as FP32 on those images. With the default `HistogramObserver`: 0.9746 (min 0.931) and 125/128. The histogram observer minimizes the L2 error of the whole distribution, so it clips the outlier channels as well.
  - **Decided:** the NPU graph uses min/max activation observers (`static_quantizer(..., "minmax")` in `export/litert.py`). If an NPU toolchain recalibrates on its own, it must be told to use min/max ranges, not percentile or entropy ranges.
  - **Caveat:** min/max ranges are set by the most extreme calibration image, so a different calibration set can only widen them. Keep the calibration set as hash-ordered train images (1,024 in the sweep, 128 in the export check; both work). The on-device NPU check from D-028/D-029 still stands.
- **D-032 · 2026-11-19 · BioCLIP deployment variant per runtime (A5).**
  - **Frame:** BioCLIP runs once per captured still, with a ≤ 10 s budget (D-002, D-011). It doesn't run per frame, so FLOPs matter only if the phone misses the budget. Accuracy, safety (DMR) and memory or download size come first.
  - **LiteRT GPU delegate (first choice, `export.yaml: delegate_order`): W8A16,** INT8 weights per channel with FP16 activations. 606 MB; test 84.94% (Δ −0.01 pt, McNemar p 0.74); DMR 5.44% / 4.36% (FP16 5.46% / 4.41%). The memory-saving fallback is **W4A16 g32**: 343 MB, 84.52% (−0.43 pt). g128 is 315 MB at 84.37% (−0.58 pt), so g32 buys 0.15 pt for 28 MB.
  - **NPU: static W8A8 per D-031** (128 block linears, everything else float, min/max ranges, SmoothQuant 0.5). Test 84.82% (−0.12 pt), DMR 5.56% / 4.42%, 606 MB. No layer needs to stay FP16, so D-011's "partial" W8A8 is full W8A8 over the linears.
  - **XNNPACK CPU (generic arm64 fallback, D-003): W8A8 dynamic (8da8w).** 606 MB; test 84.96% (+0.01 pt); DMR unchanged; on x86 it runs 3× faster than FP16 or W8 weight-only (110 vs 322 ms, D-029). **8da4w** (`w4a8dyn_g32`, 343 MB) is the CPU choice when 606 MB is too much. Val-only (round 4): regional val 89.66% against `w4a16_g32`'s 89.63%, val_ext 48.05% (48.34%). Dynamic INT8 activations add nothing on top of W4, so its test top-1 is taken as `w4a16_g32`'s 84.52% (not run).
  - **Structure: none by default.** Every structural variant measured costs at least 0.8 pt of test top-1 (`res210`), and DMR rises faster still (`res196`: −1.81 pt, contact DMR 5.46% → 6.40%). If the phone misses the 10 s budget, the fallback order is lowering the input resolution (`res210`, then `res196`: −24% GFLOPs, +31% GPU throughput, a plain static shape) before token merging. ToMe's `tome_r2` costs less (−0.94 pt at −13%), but its gather/scatter, masked attention and data-dependent token selection are the hardest ops for a GPU or NPU delegate, and on ROCm `tome_r2` ran no faster than FP16 while `tome_r4` gained only 15% for 26% fewer FLOPs. **Round 4 update:**
    - **`res210` is the first fallback.** It costs 0.80 pt of test (84.15%) for −12% GFLOPs (293 vs 335) and +7% GPU img/s, with DMR 5.68% / 4.67%. At `tome_r2`'s FLOPs it scores 0.14 pt more (paired McNemar p = 0.019) and keeps a plain static graph. The order is `res210`, then `res196`, and ToMe only if a delegate turns out to handle it.
    - **Block dropping is off the list.** Against `base_subset`, the same 40-per-species retrained head on intact features (test 83.22%):
      - `drop2` loses 2.92 pt (80.30%) for −6% GFLOPs.
      - `drop4` loses 5.84 pt (77.39%) for −12.5% GFLOPs, which is `res210`'s saving at seven times the loss.
      - Contact DMR rises from 6.16% to 8.63% (`drop2`) and 10.40% (`drop4`).
  - **Static W8A8 on top of a structural cut (an NPU fallback) costs out-of-region photos extra.** The A4 screens are additive on regional val (`res196` 88.25 → 88.25%, `tome_r2` 89.23 → 89.23%), but not on val_ext:
    - `res196`: −0.76 pt (paired McNemar p = 0.004).
    - `tome_r2`: −0.97 pt (p = 0.001).
    - Static W8A8 alone costs val_ext nothing (−0.03 pt, p = 0.95).
    - Calibration already runs through the structural model at its own resolution, and min/max ranges don't depend on the sampling seed, so this is an interaction, not calibration noise. Test is regional and can't see it.
    - Before an NPU build ships with a structural cut, screen that exact combination on val_ext, and try calibrating on a pool that includes out-of-region field photos (`train_ext`).
  - **Needs the phone:**
    - Latency per delegate (GPU, NPU, CPU) on Tensor G4, against the 10 s budget.
    - Peak memory, including whether the GPU delegate keeps INT8 weights or expands them to FP16 at load (606 MB vs 1.2 GB resident).
    - Whether the NPU compiler accepts INT8 linears mixed with float residual and LayerNorm ops without splitting the graph into many partitions.
    - On-device top-1 and DMR for each shipped variant.
    - Energy per identification.
    None of these can be measured on this machine; x86 timings are proxies only.
- **D-033 · 2026-11-20 · Live detector: pseudo-box training data and recipe (Phase D).**
  - **Labels:** OWLv2 (`google/owlv2-base-patch16-ensemble`, Apache-2.0) over at most 100 non-specimen photos per genus (D-020), taken from BioCLIP's train/val/test. Each photo keeps its observation-grouped split.
    - That gives 132,302 photos, 1,359 genera with train boxes (309 families) and 199,073 raw boxes.
    - The planned 20 per genus would have left about 14 training photos per class.
    - 31.6% of photos get no box and carry one full-frame box instead: mosses 57%, liverworts 64%, vascular plants 27%. These are mostly frame-filling subjects.
    - `drop_nested()` removes part boxes inside a whole-plant box at load, taking boxes per photo from 1.75 to 1.35.
    - Box AP on val/test measures agreement with OWLv2 plus the genus label, not field accuracy. The real test is still the field video set (D-018).
  - **Head: one shared genus classifier** (`model.head: shared`) instead of torchvision's SSDLite head, which has a separate classifier per (level, anchor shape): 36 weight vectors per genus, each fed a sliver of about 70 photos.
    - Background is still scored per anchor; genus is scored per location from a 256-d embedding through one 1×1 classifier. Output layout and loss are unchanged.
    - Size: 9.1M parameters against 23.7M, and a much cheaper head at 1,359 classes.
    - Evidence, all at backbone lr 2e-3 (before the fix below): the stock head stalled at 0.6% val genus top-1 after 4 epochs. At epoch 1 the shared head reached top-1 0.35% and top-5 1.6%, against the stock head's 0.20% and 0.85%.
    - The two heads were not re-compared at the final learning rate.
  - **Image-level auxiliary loss** (`aux_image: 1.0`): globally pooled stride-32 features go through the same genus classifier, trained on the photo's genus. Every photo supervises the classifier every step. It also gives a cheap whole-frame genus readout (pool + 1×1).
  - **Backbone learning rate is the decisive setting** (`backbone_lr_mult: 0.03`, so 6e-5 for the pretrained MNv4 layers and 2e-3 for new layers).
    - At 2e-3 everywhere, image-level genus top-1 was 0.95% after 2 epochs.
    - A linear probe on *frozen* ImageNet MNv4 features through the same data path reaches 20.4% on clean training views and 14.7% on augmented ones. So the labels are right, and the field augmentation costs about a quarter of the accuracy but is not the problem.
    - Screens on the first 2 of 60 epochs, epoch-1 val, selected on genus AP50:
      - ×0.1: AP50 0.040, image genus top-1 13.3%, box genus top-1 3.8%.
      - **×0.03: AP50 0.051, 17.0%, 2.8%.**
    - Short screens favour lower rates, which is noted but not corrected for.
  - **Training:** 60 epochs, batch 64, AdamW, weight decay 0.05, 1,000-step warmup then cosine. The sampler weights each photo by (train photos of its genus)^-0.5. Field augmentation: SSD photometric distortion, zoom-out up to 3×, IoU crop, flip, then downscale-upscale, motion blur and JPEG at 320 px. The epoch is selected on val genus AP50 and test is run once.
  - **Engineering:** on this ROCm stack, MIOpen runs depthwise convs through per-group Winograd or naive kernels.
    - Depthwise convs are shift-and-add under `torch.compile`. The state_dict is unchanged and outputs and gradients match to 1e-13. Training goes from 239 to 393 img/s at batch 64 on an otherwise idle GPU, about 456 img/s in the real run.
    - The SSD loss is vectorized over the batch (identical to torchvision's, 87 → 30 ms).
    - Postprocessing is our own top-k plus NMS, because torchvision loops over every class. Objectness is 1 − P(background); the best single genus probability as the score gave class-agnostic AP50 0.045 instead of 0.408.
    - `coco_map` matches pycocotools to 1e-6 (`tests/test_coco_map.py`).
    - Triton needs Python.h, which comes from a uv-managed CPython 3.12. No sudo, nothing system-wide.
  - **Export** (`export/detector_litert.py`, CPU venv): backbone and head go to LiteRT; softmax, decoding and NMS stay app-side. FP32 is exact. Full INT8 PT2E (per-channel weights, per-tensor activations, BatchNorm folded) converts, and its input and outputs are INT8. On the smoke checkpoint it is 24.9 MB and 4.1 ms on 4 x86 threads.
  - **Result (2026-11-20, `mnv4_shared`, 4.3 h):** best val genus AP50 at epoch 57 of 60; val had flattened from about epoch 50 (0.365 → 0.371). Test, run once (12,358 photos): genus mAP 0.282, AP50 0.353; class-agnostic AP50 0.685; best-box genus top-1 49.1% (top-5 69.8%); family top-1 60.2%; whole-photo genus top-1 56.2% (top-5 76.6%), family 66.3%.
    - **Val is not test-like.** Detector train/val are 93.5% ToL photos, test is 100% recent regional field photos. Genus accuracy holds (val 49.5% → test 49.1%), localisation drops (class-agnostic AP50 0.744 → 0.685). Epoch selection used all of val, unlike D-024's regional-val rule; with a monotone curve it made no difference here, but future detector selection should report the regional slice.
    - **The whole-photo readout beats the best box** for genus (56.2% vs 49.1% top-1), so the live label should come from it (app prototype, 2026-11-23).
  - **PTQ (2026-11-23, 512 val photos, 256 calibration photos, x86 LiteRT):** full INT8 is 9.9 MB (FP32 34 MB). Histogram observer: AP50 0.557 → 0.541 (−1.6 pt), class-agnostic AP50 −0.7 pt, genus top-1 46.1% → 43.2% (−2.9 pt), family −2.7 pt, logit cosine 0.994. Min/max ranges are worse (genus −3.9 pt), the opposite of BioCLIP's D-031. FP32 LiteRT is exact. The genus loss justifies QAT (D-011); the export does not yet include the whole-photo genus output.
- **D-034 · 2026-11-23 · Android prototype 0.1: first app build, and the app's detector graph.**
  - **Design first:** the user reviewed a clickable screen mock (claude.ai artifact, built from a real test photo, the trained models' outputs on it and NC State trait text, quoted as written). The flow is setup → live scanner → capture or gallery → top 5 → species page, plus a log and settings.
  - **Live label = whole-frame genus** (D-033: 56.2% vs 49.1% test top-1). The detector export for the app (`export/detector_app.py`) emits whole-frame genus logits, per-anchor objectness and boxes instead of SSD's 3,234 × 1,360 class logits. Objectness is `sigmoid(logsumexp(g) − bg)`, which equals 1 − P(background) to 1e-6. INT8 PTQ on 512 val photos: whole-frame genus top-1 49.4% → 50.0%, family 61.3% → 61.1%, class-agnostic AP50 −0.7 pt. The live label loses nothing under PTQ, unlike the box genus (−2.9 pt, D-033), so QAT is not needed for the prototype. 11.9 MB.
  - **Caution (D-013):**
    - A banner appears when any of the top 5 has a cited toxic or conditional row. It names the species and what its source says.
    - Species without rows show "No trait data" (D-027).
    - Toxicity comes from `species_traits.csv` only, never from `species.parquet`'s `is_toxic`, which disagrees with it (e.g. *Delphinium tricorne*: flag False, cited rows poisonous if eaten, high severity).
    - No live caution yet; that is an open question for the user.
  - **Stack:** Kotlin, Compose, CameraX 1.7, LiteRT 2.4 `CompiledModel` (GPU → CPU fallback; NPU after the phone tests), minSdk 29, arm64 only, AGP 9.5 / Gradle 9.9 / compileSdk 37.2.
    - The toolchain is in user space under `/models/ml/android`, with no sudo. Accepting Google's SDK licence was approved by the user.
    - The APK is debug-signed for sideloading.
  - **Bundle (`export/bundle.py`, 708 MB):**
    - detector app graph + sidecar
    - BioCLIP W8A16 (D-032 GPU variant, 610 MB)
    - production probe as float16 + T
    - `catalog.json`: 4,411 species; cited trait rows for 872; 4,075 CC0 / CC BY thumbnails with credits
    - SHA-256 manifest

    It is served over plain HTTP on the home network by `scripts/serve_bundle.sh` (port 8765, this account), as the user chose. The app verifies every file's hash before use.
  - **Verification without a phone:**
    - JVM unit tests show the Kotlin preprocessing reproduces the Python inputs exactly: detector int8 input and BioCLIP float input, zero difference on the golden photo.
    - Post-processing (softmax, anchor decode, NMS) and the species head match Python to < 1e-4 and 2e-3.
    - The bundle download passes end to end against the server.
  - **Not verified (needs the Pixel):** LiteRT on device (GPU compile of the ViT-H graph, latency, memory), CameraX, and the UI on a real screen.
- **D-035 · 2026-11-23 · App 0.2: device plans and a fallback chain down to budget phones (Moto G Power 2025).**
  - **Target added by the user:** Moto G Power 2025: MediaTek Dimensity 6300 (2× Cortex-A76 2.4 GHz + 6× A55 2.0 GHz), Mali-G57 MC2, 8 GB, Android 15, no NPU confirmed by a primary source.
    - The 0.1 build would have tried the W8A16 ViT-H on that GPU (an out-of-memory risk), then fallen back to it on the CPU, where its INT8 weights are expanded to float.
  - **Three species-model variants in one bundle** (`export/bundle.py VARIANTS`). Manifest groups mean a phone downloads 99 MB of shared files plus one variant: 708 or 443 MB in total.
    - `gpu`: W8A16 (D-032).
    - `cpu`: dynamic INT8 (8da8w, D-032's XNNPACK choice). Logit cosine 0.9992 vs W8A16, same top 5 on the golden photo, 3.3× faster on x86 CPU.
    - `cpu-small`: new export `--recipe w4dyn`, INT4 weights in blocks of 32 + dynamic INT8 (8da4w, 345 MB). On 128 regional val photos: embedding cosine 0.985 (min 0.954) to FP32, top-1 agreement 97.7%, and top-1 accuracy equal to FP32 (96.1%).
  - **Plan from the device profile** (`core/DevicePlan.kt`, unit-tested on Pixel 9 Pro, Moto G Power 2025 and a 4 GB Moto G 2025):
    - The GPU variant only on SoCs whose GPUs are known to hold ViT-H (Google Tensor, Snapdragon 8 / SM8xxx, Dimensity 9xxx) with ≥ 10 GB.
    - Otherwise the `cpu` variant at ≥ 6 GB.
    - Otherwise `cpu-small`.
    - The live detector's runtime is measured on the phone (6 synthetic frames per runtime) rather than assumed.
  - **Fallback chain:** `gpu` → `cpu` → `cpu-small` → 2 threads, on a load or run exception, or on restart after a native crash. A crash flag is committed synchronously before every native load and run.
  - **Budget-phone behaviour:**
    - XNNPACK weight cache file: packs once, then file-backed loads.
    - The live detector pauses during identification and is capped at 8 fps (6 fps below 6 GB).
    - Captures are about 3 MP.
    - Camera binding drops the live analysis if the camera can't run three use cases together.
    - Storage and memory are checked before download and load.
  - **Not verified:** all of this behaviour on the Moto itself. The identification time on 2 A76 cores against the 10 s budget is the open number; Settings shows it and lets the user compare 2 and 4 threads.
- **D-036 · 2026-11-23 · Phone feedback on 0.2: live label retrain, source-faithful caution wording, field-log upload.**
  - **User report (first phone run):**
    - Fast, and BioCLIP ID is "mostly fine and well within the time budget".
    - The live label needs to be more accurate.
    - Fig and white mulberry were labelled poisonous.
    - BioCLIP failed on yellowing elderberry leaves in low light.
  - **Caution wording was not faithful to the source (fixed in app 0.3):**
    - NC State lists *Ficus carica* (sap: phytophotodermatitis, low) and *Morus alba* (unripe fruit, leaf, sap: low) as poisonous, and lists their fruit as edible. 0.2 collapsed that into "Poisonous if eaten".
    - The summary is now per part and per severity. 86 species are edible with low-toxicity parts and read "Fruit edible as described · some parts mildly toxic", with the banner naming the parts and severity.
    - Moderate or high (or unstated) severity stays "Poisonous if eaten · <severity>", or "Toxic to touch and eat · <severity>" when contact is listed (poison ivy).
    - The banner headline separates poisonous candidates from mildly toxic parts. The Poison Control button stays for moderate and high only.
    - Rows are unchanged; only the summary wording changed.
  - **Post-hoc live fixes, measured on cached whole-frame logits** (`eval/detector_prior.py`; regional val 1,304 photos, test 12,358):
    - **Regional genus prior** (`logits + τ·log p`, from 2.27M regional observations): annual prior +0.9 pt on val, −0.5 pt on test at τ 0.25. A month prior at τ 0.5 gives +1.8 pt on val but −0.4 pt on test.
    - Test is capped per species, so it can't show the real encounter skew. The evidence is too weak to ship a prior.
    - **Family fallback (shipped in 0.3):** showing the family when the top genus is under 0.5 makes the shown label right 62.3% of the time on val (61.9% on test), against 57.1% (56.2%) for always showing the genus. The genus is shown on 69% of frames.
  - **Live label retrain (`train/train_live_head.py`, run `mnv4_live`):**
    - The whole-frame head saw only the 100K boxed photos. It now trains on all 1.37M non-specimen training photos, with no boxes needed.
    - Each step mixes 32 boxed photos (SSD losses + image CE, to keep detection) with 96 unboxed photos.
    - The unboxed image loss is 0.5·CE(label) + 0.5·CE(BioCLIP genus distribution), the teacher being the production probe on the cached embeddings, calibrated, summed to the 1,359 genera, top 10 kept.
    - The head becomes MobileNetV4's own ImageNet classifier head (960 → 1280 → genera), warm-started from timm.
    - Low-light frames are added to the augmentation (`train_detector.low_light`: 15–60% of the light, sensor noise, gain back up).
    - Fine-tuned from `mnv4_shared`: lr 1e-3 for the new head, 3e-4 for the old heads, 1e-4 for the backbone, 3 passes (42.8K steps).
    - Selection is on val whole-frame genus top-1, with the regional slice reported. Result: below when it lands.
  - **Field logs:**
    - App 0.3 sends saved captures (photos + CSV with an optional note of what the plant really is) to `scripts/bundle_server.py`, which writes them under `$TRANSFERNER_DATA/field_logs/<device>/`. Names are restricted, files are capped at 25 MB, nothing is overwritten.
    - These are the beginning of the D-018 field set.
    - Result screens under 0.5 top-1 now show a low-confidence hint (light, framing, organs).
- **D-037 · 2026-11-23 · One live model plus a user-chosen focus, not a rotation of specialist live models; capture-side look-alike specialists deferred.**
  - **The question (user):** a small rotation of live models specialised by growth form (bushes, trees, vines) or edible part (berries, nuts, tubers), instead of one lightweight generalist.
  - **Measured on the live model's cached whole-frame logits** (`mnv4_shared`, regional test, 12,358 photos):
    - Genus top-1 is 56.2%. Only 21% of its genus errors stay inside the right family and 30% inside the right order, so the errors are coarse, not fine distinctions within a group.
    - Told the true group, the same model reaches 79.5% (family) or 72.8% (order).
    - Routed by its own group guess, it gets 56.2%, no gain: the router is the hard part (family 66%, order 70%).
    - Rotating k models costs k× compute or a 1/k update rate.
    - Specialists confidently mislabel out-of-category plants, and there is no open-set rejection (D-008).
    - Growth forms are fuzzy for key species: USDA lists poison ivy as herb, shrub, subshrub and vine.
    - Edible-part categories are unsafe: tubers are underground, and a "berries" set must still hold every toxic berry.
  - **Decision:**
    - **One live model, improved:** D-036's distillation retrain, then a higher input resolution (`--size 384`), then crop-and-classify once boxes localise.
    - **An optional focus chip:** tree, shrub, vine, herb, grass-like, fern, moss.
      - It adds a soft log-prior over genera; it never masks. A genus is in a category if any of its species can take the form; genera without habit data are never down-weighted.
      - Categories come from USDA PLANTS growth habits (`data/growth_habit.py` → `data/traits/growth_habit.csv`, cited per species) plus taxonomy for ferns and mosses.
      - The prior strength is chosen on regional val by `eval/focus_prior.py` (right-focus gain vs wrong-focus harm), shipped as `focus.json`. Result: below when it lands.
  - **Capture-side look-alike specialists: not now.** On the species model (production probe, regional photos):
    - The app's caution (any toxic or conditional candidate in the top 5) already fires for all but 0.44% (val) / 0.70% (test) of toxic-species photos. Serious-severity misses: 0.67% / 0.71%.
    - The remaining misses are scattered (at most 5 photos per toxic → non-toxic pair on val). Many are a toxic species confused with a congener that has no trait rows: *Solanum carolinense* → *S. dimidiatum*, *Asarum naniflorum* → *Hexastylis contracta*, *Caulophyllum*, *Trillium*, *Allium*. There is no cluster for a specialist to target.
    - Revisit with field logs.
  - **Open for the user: a congener caution.** Flagging candidates with no trait rows whose genus has a cited toxic member (230 species) cuts caution misses by a quarter (val 0.44% → 0.33%, test 0.70% → 0.53%). The cost: the banner then shows on 34% / 31% of non-toxic photos instead of 27% / 23%.
- **D-038 · 2026-11-24 · Warning flags, false positives over false negatives (user); live budget 200 ms on the Moto.**
  - **User:** "add warning flags. FP over FN". This settles D-037's open congener question in favour of more warnings. Rules measured on regional photos (`eval/warning_flags.py` → `results/tables/warning_flags.csv`). A miss is a toxic-species photo with no flag; a false alarm is a flag on a non-toxic photo.
  - **Capture (species model):**
    - The banner now fires on any cited toxic species, or any "relative", with probability ≥ 0.5% anywhere among the 4,411, not only in the top 5. A relative is a species with no trait rows of its own whose genus has a cited toxic species (230 species).
    - Misses fall from 0.44% to 0.17% on val and from 0.70% to 0.18% on test (serious only: 0.56% → 0.22%, 0.73% → 0.16%). False alarms rise from 27% to 36% and from 23% to 33%.
    - Flagged species outside the top 5 are listed as "also possible".
    - Relatives read "Relative of a poisonous / mildly toxic species", naming the cited congeners. They are never called toxic themselves.
  - **Live:**
    - A warning row appears when any whole-frame guess with probability ≥ 2% is a genus holding a cited toxic species. It reads "Possibly poisonous" if any such species is moderate/high or contact-toxic, else "Possibly mildly toxic", followed by "capture to check".
    - On `mnv4_shared`, regional val: misses 5.5%, false alarms 37% (test 5.6%, 35%). 206 of the detector's 1,359 genera hold a cited toxic species (140 serious).
    - Re-measure on the retrained live model.
  - **Latency:** the user allows up to 200 ms per live frame on the Moto G Power 2025 for a better accuracy trade-off. Next live model: `mnv4_live` fine-tuned at 448 px (`train_live_head --size 448`, about 2× the 320 px compute). The training photos are stored at about 480 px, so 448 is the useful ceiling. Measured Moto timings come from the app's device report (0.4+).
- **D-039 · 2026-11-24 · Adjustable plant-score sensitivity (user request).**
  - The live detector now returns its top 3 boxes after NMS unfiltered. The screen draws those scoring at least the user's threshold: 0.05 to 0.9, default 0.25, stored in prefs.
  - Controls:
    - A slider on the live sheet, shown with the prototype controls (timings on). Right means more sensitive.
    - The same slider in Settings, with a reset to 0.25.
    - The status pill counts the boxes actually drawn and keeps showing the frame's best score, so the threshold can be set against what the Moto actually scores.
  - **D-037 result (2026-11-24):**
    - USDA PLANTS growth habits were found for 4,198 of 4,411 species: 4,052 by exact name, 167 via a GBIF synonym, 192 unmatched. They are in `data/traits/growth_habit.csv`, with one profile URL per row.
    - The focus prior was tuned on `mnv4_shared`'s regional photos with the rule fixed in `eval/focus_prior.py`, which chose eps 0.01.
      - **Right chip:** genus top-1 +4.4 pt on val, +3.9 pt on test, compared at eps 1.
      - **Wrong chip:** −8.2 pt.
    - Per form on test (right chip): vine 52.6% → 66.0%, fern 60.7% → 69.5%, shrub 53.4% → 59.8%, tree 47.6% → 52.6%, grass-like 41.5% → 44.9%, moss 44.4% → 46.4%, herb 60.5% → 62.0% (herb covers 726 genera, too broad to help).
    - **Safety:** live warnings are computed from the unfocused distribution (app 0.4.3), so a wrong chip never silences a toxic genus.
    - **Shipped** in bundle 0.3 (`focus.json`, 9.9 KB). Bundle updates move unchanged files from the installed version (tested 0.2 → 0.3: only the manifest, `species.json` and `focus.json` were fetched).
- **D-041 · 2026-11-24 · Live retrain `mnv4_live` result (D-036/D-040 recipe); INT8 loses 3.7 pt; staged as bundle 0.4.**
  - **Run:** 3 passes over 1.37M unboxed photos plus the boxed stream with 50% mosaics, from `mnv4_shared`; 3.3 h. Val whole-frame genus top-1 was still rising slowly at the last step (72.6 → 72.7% over the final 2,849 steps), and the last step was selected. Test, run once on 12,358 regional photos, against `mnv4_shared`:

    | Metric | `mnv4_shared` | `mnv4_live` |
    |---|---|---|
    | Whole-frame genus top-1 | 56.2% | 72.8% |
    | Genus top-5 | 76.6% | 87.9% |
    | Family top-1 | 66.3% | 80.0% |
    | Mosaic class-agnostic AP50 | 0.31 | 0.64 |
    | Class-agnostic AP50 | 0.685 | 0.692 |
    | Box genus AP50 | 0.353 | 0.419 |
    | Best-box genus top-1 | 49.1% | 56.2% |

  - **Live warnings** (toxic genus ≥ 2%, regional): misses 3.0% / 1.1% (val / test) instead of 5.5% / 5.6%; false alarms 30% / 29% instead of 37% / 35% (`results/tables/warning_flags_mnv4_live.csv`).
  - **Focus chip** (eps 0.01, same rule): right chip +2.7 / +2.8 pt, wrong chip −7.7 / −7.5 pt.
  - **INT8 PTQ** (512 val photos): whole-frame genus top-1 72.1% → 68.4% (−3.7 pt), family −1.8 pt, class-agnostic AP50 −0.5 pt. `mnv4_shared` lost nothing.
    - **Not the cause:** the output rounding (simulated INT8 logits: 72.7% → 72.7%), the histogram observer (min/max: 68.9%), or the new head (the head rewritten as float `mean` + `matmul`, which the quantizer does not annotate: 68.75%, via `export/detector_app.py --float-image-head`).
    - **The cause:** the retrained backbone's INT8 features.
    - **Fixes:** QAT (D-011), or run the float graph on the Moto's CPU through XNNPACK in FP16. Its latency is not measured: an estimated 1.5–2.5× the INT8 model, inside the user's 200 ms budget.
  - **Staged, not published:** bundle 0.4 = `mnv4_live` INT8 (`detector_app_int8`, 14.0 MB) plus the same `focus.json`; a phone on 0.3 would fetch about 15 MB. `latest.json` stays at 0.3 until the user asks (they said the model can be updated later). `export/bundle.py --no-publish` builds without publishing.
  - **Published 2026-11-24 at the user's request:** `latest.json` → bundle 0.4 (`mnv4_live` INT8). The 0.3 pointer is kept in the session scratchpad; reverting means writing `{"version": "0.3", "manifest": "0.3/manifest.json"}` back to `$TRANSFERNER_DATA/bundle/latest.json`.
- **D-042 · 2026-11-24 · In-app updates for the sideloaded app (user request).**
  - The bundle server also publishes `app.json` (versionCode, versionName, APK file, size, SHA-256, notes), written by `scripts/publish_apk.py`. The script reads the version with aapt2, refuses an APK not signed with the sideload key or without a higher versionCode, writes `app.json` only after the APK is in place, and removes older APKs.
  - **The app (0.5+)** checks `app.json` and `latest.json` at launch and from Settings → Updates:
    - It downloads a newer APK into its cache, verifies the SHA-256, and opens the system installer. The first time, Android asks to allow installs from Transferner.
    - The update replaces the app in place: same package, same key, data kept (settings, model bundle, log).
    - A newer model bundle is offered the same way and fetches only changed files (D-041).
    - A banner on the live screen links to Settings when anything is new.
  - **Signing:** every APK is signed with one key, a copy of the debug keystore kept at `/models/ml/android/signing/transferner-sideload.keystore` (SHA-256 35a2f1fd…380e), set explicitly in `app/app/build.gradle.kts`. If that key were lost, updates would require an uninstall, which deletes the app's data.
  - 0.5 itself must be installed once by hand from the web page; later versions update in-app.
- **D-043 · 2026-11-24 · Live input 448 px (`mnv4_live448`), staged as bundle 0.5; selection fix; D-041's INT8 loss corrected.**
  - **Resolution.** The `mnv4_live` weights read larger frames with no retraining. Test (12,358 regional photos), whole-frame genus top-1 and mosaic box AP50:

    | Model | Input | Genus top-1 | Mosaic AP50 |
    |---|---|---|---|
    | `mnv4_live` | 320 | 72.8% | 0.643 |
    | `mnv4_live` | 384 | 75.7% | 0.634 |
    | `mnv4_live` | 448 | 76.9% | 0.535 |
    | `mnv4_live448`, 1 pass at 448 (step 12,000) | 448 | 77.0% | 0.643 |

    The pass at 448 (`--size 448 --epochs 1`, from `mnv4_live`) repaired the boxes (test class-agnostic AP50 0.391 → 0.692) but did not raise the label (val 76.5% → 76.4%).
  - **Selection bug.** `train_live_head.py` selected on the label alone, so step 0 (the 320 weights at 448, broken boxes) won by 0.05 pt and the final step was never saved. Now: the selection key adds `--box-weight` (0.25) × val mosaic AP50, the last step is always saved as `final.pt`, and `--eval-only CKPT --size N` scores a checkpoint without training. `mnv4_live448/step12000.pt` is `last.pt` with the full args. The mosaic metric is mostly seam detection (audit below), so this guards against broken boxes but does not rank good ones.
  - **INT8 at 448** (`detector_app_int8`, 14.0 MB, full regional test, not the 512-photo check): 77.0% float → 75.7% INT8 (−1.3 pt); class-agnostic AP50 0.692 → 0.682. Keeping the whole-frame head in float (`_fh`) gives 75.8% for 22.5 MB, so not worth it. Against the shipped 320 INT8 (71.8% on the same photos) that is about +4 pt on the phone. Moto latency not measured: about 2× the 320 graph's compute, an estimated 100–120 ms per frame against the 200 ms budget.
  - **D-041 correction.** The −3.7 pt INT8 loss for `mnv4_live` came from the 512-photo check set. Paired on the full regional test it is −1.08 ± 0.38 pt (72.84% → 71.77%; 361 photos right only in float, 228 only in INT8), found by the read-only audit (`$TRANSFERNER_DATA/ops/audit-20261124.json`, finding `live_int8_precision-loss-overstated`). D-041's observer and float-head diagnoses were read from the same 512 photos. Export checks now use `--split test --images 20000`.
  - **INT8 logit ties.** The INT8 `image_logits` scale (0.27) makes some genera tie exactly; the 0.5 golden photo has Polemonium and Mertensia both at 0.0949. `GoldenTest` now accepts a different order only for exact ties. The audit's fix (shift and clamp the logits before the int8 output) is for the next export.
  - **Live warnings at 448** (toxic genus ≥ 2%, float logits, regional; `results/tables/warning_flags_mnv4_live448.csv`): misses 1.7% / 1.2% (val / test) against 3.0% / 1.1% for `mnv4_live`; false alarms 25.6% / 25.7% against 30.1% / 29.3%. Same threshold kept. `eval/detector_prior.py --ckpt` and `eval/warning_flags.py --logits` score a checkpoint other than `best.pt`.
  - **Bundle 0.5 staged, not published:** `mnv4_live448` INT8 plus the same `focus.json` (model-independent: same genera). The app reads the input size from the sidecar, so no app change is needed; all unit tests pass against the 0.5 and 0.4 goldens. `latest.json` stays at 0.4 until the user asks.
- **D-040 · 2026-11-24 (recorded late, after its result) · Encounter-weighted sampling for the live retrain, and an encounter-weighted metric.**
  - **Why:** the 50 genera met most often in the field (34% of 2.27M regional GBIF observations) got 3.8% of the first live model's training and 8.1% of `mnv4_live`'s (the sampler balances genera at power 0.5). Their live recall was 41% against 57% overall.
  - **What:** `train_live_head.py --encounter-mix M --encounter-power P` mixes the balanced per-genus share with the genus' share of regional observations (`priors_state_month`). Every eval also reports `encounter_top1` (per-genus recall on BioCLIP's ~20K regional val photos, weighted by how often each genus is met), `pool_top1` and `top50_recall`; `--select encounter` selects on it.
  - **Result (`mnv4_live_enc`: from `mnv4_live`, 1 pass at 320, mix 0.5, power 1, lr 5e-4).** Test, regional; the trait columns are genus-balanced recall on all non-specimen val photos of the 339 genera with cited trait rows, 40 per genus (`eval/trait_recall.py`):

    | Model | Genus top-1 | Encounter-weighted | Top-50 genera | Pool (176K) | Edible genera | Toxic genera |
    |---|---|---|---|---|---|---|
    | `mnv4_live` @ 320 | 72.8% | 72.4% | 70.5% | 72.4% | 74.0% | 79.1% |
    | `mnv4_live_enc` @ 320 | 71.9% | 76.1% | 77.5% | 73.3% | 74.3% | 78.7% |
    | `mnv4_live448` @ 448 | 77.0% | 77.0% | 75.4% | 77.1% | 78.7% | 82.8% |

    - Encounter weighting buys +3.7 pt on what a walker meets and +7 pt on the commonest genera, for −0.9 pt per photo, and leaves the trait genera flat on average.
    - **Cost on the genera it down-samples** (the read-only audit's warning; 40 photos each, so ±7 pt per genus): fig 70 → 60%, pomegranate 82.5 → 77.5%, feijoa 67.5 → 65%, Cicuta 67.5 → 65%, Conium 70 → 65%. The regional pool cannot see this (0–1 photos of the cultivated genera).
    - 448 px alone beats it on every column except the top-50 genera.
  - **Next:** if encounter weighting is kept, exempt the 339 trait genera (target = max(mixed, balanced), renormalised, as the audit proposes) and combine it with 448 px in the next live retrain; select on encounter or pool top-1 guarded by the trait-genus recall. Not shipped.
- **D-044 · 2026-11-24 · App 0.6 + bundle 0.6: the read-only audit's app fixes, walk mode, background imagery; the D-044 live recipe.**
  - **User answers (2026-11-24):** night flashlight use is not typical; fields and woods are; add some cultivated perennials (not annual crops); passive walk mode is fine; downloads approved, including "a good chunk of background / true-negative imagery". Bundle 0.5 (448 px, D-043) published at the user's request.
  - **Live screen:** the 3:4 analysed frame is shown whole between the top bar and the sheet (0.5 hid about two thirds of it). Boxes after the first need max(slider + 0.15, 0.4); a box at least 80% inside a kept box is dropped unless that box fills the frame; an IoU tracker (2 hits to show, 2 misses to drop, EMA 0.5) steadies them. The label uses a time-based EMA (tau 0.56 s). Warnings keep their own faster EMA (tau 0.245 s, 0.5's alpha 0.4 at 8 fps) and are held 4 frames. Tap to focus; torch button; stills at MAXIMIZE_QUALITY.
  - **Plant-presence gate** (`eval/presence_gate.py`, scored with the shipped INT8 graph on held-out frames): top-5 whole-frame mass of the current frame. AUROC plant vs plant-free 0.97 (objectness: ~0.45).
    - Boxes need 0.464: kept on 97% of degraded plant photos; plant-free frames with a box 98% → 28%.
    - The toxic row needs 0.197: the highest threshold that keeps 99.5% of plant frames and adds at most 0.1 pt of toxic-warning misses (2.35% → 2.45% on 4,000 toxic-genus photos); it is suppressed on 26% of plant-free frames.
  - **Walk mode:** screen on and dimmed, 4 fps, a forage score S = Σ p_g · e_g over alert-tier genera (e_g = share of the genus' regional sightings that are cited edible species), alert when the 1 s EMA of S stays ≥ 0.5 for 0.75 s (clears < 0.35). BioCLIP then checks the frame; a confirmed genus (≥ 25% genus probability, or BioCLIP's top species in that genus) buzzes twice and is quiet for 10 min, a rejected one for 30 s, an unchecked one is released. The window of the new `region_logits` output (9 overlapping windows, `detector_app.py --regions`, +1.4% compute, 14.7 MB) where the genus scores highest is drawn. A serious-toxic genus mass ≥ 0.3 held 1 s gives a long buzz. Walks are recorded (JSON line per frame, a JPEG per second, 1.5 GB cap) with a "missed plant" marker, and uploaded with the log.
  - **Forage list** (`data/forage/default_tiers.csv` → `forage.json`): 47 alert genera (fruit, nuts, tubers, shoots, high-value greens, and perennial yard and orchard plants such as fig, pomegranate, feijoa, citrus, jujube, kiwi), 57 show (low-value or preparation-dependent: dandelion, plantain, clover, acorns, mayapple...), 23 annual crops and the 65 unlisted edible genera off (several are mostly toxic: Hydrangea, Trillium, Lathyrus). Editable in Settings → Walk mode. A genus is never called edible; each carries its cited caution note.
  - **Capture:** name twins summed (28 names); levels: species when p1 ≥ 0.8, "<Genus> sp." when the genus sum ≥ 0.8, else no confident match; one level lower when the text score (max cosine to the species-name embeddings, `text_emb.bin`, 9 MB) is below 0.561, and then "maybe not a plant I know, toxicity unknown". Caution banner when cited-toxic species and relatives together reach 0.2% (stronger at 2%) or a conditional species in the top 5 reaches 2% (audit: regional test misses 57 → 43, false alarms 32.9% → 23.7%). A second photo of another part is asked on edible/toxic conflicts (p1 < 0.9) and offered when p1 < 0.8; the two are fused by mean log-probability and the banner is the union of the fused and both single-photo banners.
  - **Logging:** a JSON sidecar per capture (levels, text score, banner sum, the live model's last 16 frames); new CSV columns id_ms, text_score, level, photos; uploads send the CSV first (the 0.5 upload at 02:07 left five photos without rows) and skip files the server refuses. The device report has per-stage times, fps, thermal state, battery drain, GPU errors and walk alert counts; the detector benchmark also picks 2 or 4 CPU threads and reruns after a bundle change.
  - **Review:** three independent reviewers (safety, Android runtime, spec/Python) found 18 defects before release, all fixed: among them the warning EMA (a brief toxic pass no longer reached 2%), the two-photo banner (now a union), capture rules waiting on the detector, a shared crash flag overwritten across threads, an empty walk file blocking every later upload, alert lockouts without a BioCLIP check, sports fields counted as plant-free, missing Places category names, and unlisted forage genera showing as edible chips.
  - **Background imagery** (`scripts/fetch_negatives.sh`, `data/negatives.py`, `manifests/negatives.parquet`): 101,600 frames, split 80/10/10 by id hash. Plant-free: 55,524 COCO 2017 photos with no plant, turf or slope pixels (stuff labels) and no plants or plant food (things), and 30,000 Open Images photos with "Plant" verified absent. Vegetation scenes for composites: 9,146 COCO, 3,830 Open Images, 3,100 Places365.
  - **D-044 live recipe** (`train_live_head.py --preset d044`): seam-free composites (1-3 OWLv2-boxed plants, 15-50% of the frame, feathered, on real vegetation; 40% of boxed samples) with area-weighted whole-frame targets; plant-free frames (15%) with a uniform whole-frame target; SSD loss with a 32-anchor negative floor and no negatives ≥ 50% inside a GT box (`train_detector.ssd_loss_batched`); vascular full-frame fallback boxes out of the box loss (18,964 of 100,018 photos); ColorJitter without channel permutation plus white balance; encounter weighting with the 339 trait genera exempt; selection on pool top-1 + 0.25 × composite AP50 − 0.25 × plant-free box rate. Baseline (`mnv4_live448`): composite AP50 0.29, plant-free frames with a box 98.9%, trait-genus recall 80.4%. Run `mnv4_live_d044` started 12:27 (1 pass at 448, lr 5e-4).
  - **Season coverage:** `data/gbif_months.py` counts each species' regional sightings with images per month (yaupon: every month, 194 in November; the photos cover only January-February), for a month-stratified re-pull.
- **D-045 · 2026-11-24 · Round 2 of the read-only audit (`$TRANSFERNER_DATA/ops/audit-20261124.json`): label-set repairs, 120 cultivated perennials, month-balanced photos, trait guard, app-exact yardsticks, the D-044 live model shipped; app 0.7 and one bundle for every app.**
  - **Bundle incident (0.6 → 0.6.1).** Bundle 0.6's detector had a fourth output (`region_logits`); apps 0.4.3-0.6 allocate buffers only for the outputs they know, and LiteRT refused to run ("missing some output TensorBuffers"). The phone was on 0.4.3 (it had never installed 0.5 or 0.6). Bundle 0.6.1 shipped the 3-output graph with `min_app` 0. App 0.7 gives every output in the sidecar a buffer (`DetectorMeta.outputMap`) and refuses bundles whose `min_app` is above its versionCode. Because 0.4-0.6 ignore `min_app`, newer graphs now ship *beside* the compatible one: `bundle.py --detector-regions` adds `detector_rg.tflite/.json` in manifest group `app:11`; older apps skip unknown groups, app 0.7 fetches and prefers them, and an app updated after its bundle was downloaded is offered the same version again for the extras (`BundleRepository.missingExtras`). `min_app` defaults to 0.
  - **Homonyms** (`data/homonyms.py`; audit data_domain-02): ToL rows are matched on bare names, so a synonym that is another taxon's accepted name pulled that plant's photos into the class (thimbleberry under *Rubus cuneifolius*, sloe under *Prunus americana*). GBIF strict match on all 538 synonym names: 521 (class, synonym) pairs name another taxon (accepted with a different key, a synonym of one, or a higher-rank match outside the label genus); 56,956 candidate rows in 441 classes, 108 classes at least half contaminated. `tol_select.py` drops them and ranks accepted names before synonyms; `manifests/exclude_uuids.parquet` keeps the list for the boxes. Exclusion is by (uuid, class): 720 of those photos show the accepted name of a new perennial and stay with it.
  - **Flags** (`data/species_flags.py`): `is_toxic`/`has_traits` from the cited trait rows, `is_lookalike` also from the 113 most-confused val pairs (130 species, `data/traits/lookalike_empirical.csv`); 711 species get the 2× train cap.
  - **Cultivated perennials** (user, 2026-11-24): 120 species appended as classes 4411-4530 (`data/extend_species.py`; existing indices unchanged), toxic ones first (yew, sago palm, autumn crocus, monkshood, angel's trumpet, azaleas, golden chain tree), then olive, pothos, quince, rhubarb, artichoke, lavender, thyme, hostas...; 40 new genera; 63,657 train and 12,720 val photos. 4,531 species, 2,636,122 photos (4,509 species with photos).
  - **Month-balanced photos** (`data/gbif_season.py`; audit capture_model-3): the first 120 observations per species sat in 2-3 months (yaupon only January-February; 1,335 December observations against 35,379 for April). Training rows (`gbif_season`, train/val only, never test) fill each month toward a quota ∝ √(that month's sightings) for the 878 species with more than 120 sightings; `test_season` is an October-February slice for the trait species, 4 observations per month. 4,797 + 1,315 month requests; paging capped at 3 × 300 results (deep pages cost ~6 s each for a handful of photos).
  - **Trait guard** (`data/synonym_guard.py`): NC State pages are accepted only when the page's own name matches the species or one of its strict synonyms (44 bad page matches rejected; *Trautvetteria* no longer carries goldenseal's rows); parts are read from the text (elderberry's "cooked berries" → fruit); 24 hand-curated warning rows; 3,125 rows (305 for 89 of the new species).
  - **Warnings in the app (0.7).** Carrot family: an Apiaceae species without rows is a relative of the family's cited toxic species (poison and water hemlock), live and capture (*Ptilimnium* lost its borrowed *Ammi* rows to the homonym repair). Genus union: a species with rows whose cited congeners list toxic parts it does not counts in the banner sum (regional test: serious misses 0.11% → 0.09% of photos, encounter-weighted 0.14% → 0.09%; false alarms 26.4% → 26.8%; `results/tables/warning_flags_app07.csv`). The evaluation worker's proposal to call every contact irritant serious is not taken: D-036's rule stands (a low-severity irritant such as fig or mulberry sap is mild, user feedback 2026-11-23).
  - **Walk alerts.** Nine alert genera (chestnut, prickly pear, hawthorn, pear...) could never reach the alert threshold because their edible share e_g was low; e_g is floored at 0.8 for alert-tier genera (`tuning.json` `alert_weight_floor`), and BioCLIP must then confirm an edible species of the genus, so a Bradford pear does not buzz as "pear".
  - **Yardsticks** (`eval/warning_flags.py`, `eval/edible_alert.py`, `eval/encounter.py`): warning metrics apply the app's exact rules (merged name twins, banner sum, presence gate); every rule is also reported encounter-weighted. At 448: capture banner (0.6) misses 0.13% of toxic photos with 25% false alarms; the live row misses 1.2% with 25%. Walk alerts: 77% of alert-genus photos at ≤ 2% false alerts per photo; at the app's S ≥ 0.5 with the BioCLIP check, 59% recall and 0.05% false alerts.
  - **Decode skew** (audit capture_lookalike_resolution-6): the cached embeddings used PIL's reduced-scale JPEG decode; the app decodes in full. On 4,000 regional test photos the production probe scores 84.90% (reduced) vs 85.22% (full): the cache understates the phone slightly. Kept for consistency (new photos are embedded the same way); a full re-embed would gain ~0.3 pt.
  - **Live model `mnv4_live_d044` (D-044 recipe, from `mnv4_live448` step 12,000, 1 pass at 448)**, test, float:

    | | `mnv4_live448` (bundle 0.5-0.6.1) | `mnv4_live_d044` |
    |---|---|---|
    | Genus top-1, per photo | 77.0% | 76.8% |
    | Encounter-weighted top-1 | 77.0% | 80.3% |
    | Top-50 genera recall | 75.4% | 81.7% |
    | Trait-genus recall | 80.1% | 81.0% |
    | Composite AP50 (plants in real scenes) | 0.29 | 0.86 |
    | Plant-free frames with a box | 99.3% | 4.7% |
    | Box AP50, photos with OWLv2 boxes, app box rules | 0.58 | 0.52 |

    - INT8 (`detector_app_int8`, 14.0 MB): 75.4% per photo (−1.45 ± 0.40 pt paired; 448 INT8 was 75.7%). The regions graph (`_rg`) has the same whole-frame accuracy.
    - Presence gate on its INT8 graph: AUROC 0.998 (0.97 before); boxes need top-5 mass 0.453, the toxic row 0.172; plant-free frames passing the box gate 1.7% (28% before), the warning gate 5.3%; toxic-warning misses without the gate 1.5% (2.35% before), +0.1 pt from the gate.
    - **Regression kept:** box AP on single-plant photos drops 6 pt with the app's box rules (10.5 pt raw: no negatives inside GT boxes lets it fire on parts, which the containment rule mostly removes). Next live retrain: restore part of the box loss on real photos.
  - **Species model `probe_d045a`** (interim: homonym repair + perennials + backfill, before the month-balanced photos; `artifacts/img_emb_v2a`, 344,495 new embeddings, `--merge-twins`), same frozen test set (176,590 regional photos, identical uuids), name twins merged:

    | | `probe.pt` (d030) | `probe_d045a` |
    |---|---|---|
    | Top-1 | 85.46% | 85.57% (only d030 right 1,443 photos, only d045a 1,647) |
    | 441 homonym-repaired classes (18,445 photos) | 85.7% | 87.1% |
    | Look-alike species | 84.5% | 85.1% |
    | Toxic species | 88.55% | 88.59% |
    | Encounter-weighted top-1 | 89.99% | 90.04% |
    | ECE (calibrated) | 0.006 | 0.006 (T = 1.40) |
    | New perennials (val, 12,720 photos) | — | 92.0% |

    - **Val is not comparable across the two:** the re-run splits moved 25% of regional val photos (82% in the repaired classes) out of what was d030's training set, so d030 scores 98.6% there on photos it trained on. Train and val are disjoint within each split set; quote test.
    - `calibrate.py` folds name-twin labels onto their first index when the probe pins the twin's bias (the first fit gave T = 5.1 and ECE 0.77); `evaluate.py --merge-twins` fixed (numpy predictions).
    - Warnings with `probe_d045a` and `mnv4_live_d044` (regional test, `results/tables/warning_flags_d045a.csv`): capture banner (0.7 rules) misses 0.10% of toxic photos (serious 0.10%), false alarms 27.6%; live toxic row misses 0.55% (`mnv4_live448`: 1.2%), false alarms 27.4%.
  - **Published 2026-11-24: bundle 0.7** (`mnv4_live_d044` INT8 + `_rg` in group `app:11`, `probe_d045a`, 4,531 species, presence gate 0.453 / 0.172, `min_app` 0) **and app 0.7** (versionCode 11). Checked before publishing against a private staging server: app 0.7 downloads it and runs the regions graph; the 0.4.3 and 0.6 sources (git worktrees at e5c36b7, 22405a0) download it, load the 3-output detector and match the Python goldens (differences only where the trait wording changed or the 0.4.3 test reads the published bundle instead of the goldens' pin).
  - **Next:** the month-balanced pull (running), then the final species model with `test_season`; the next live retrain with the clean teacher, the new genera and the box-loss regression above.

## D-046 More real distant and cluttered plants for the live detector (2026-11-24, results 2026-11-25)
- **Request:** "See if you can find additional data that has distant plants or plants that are in a cluttered scene to increase precision and generalization."
- **Why:** mining our own boxes showed `mnv4_live_d044` scores 0.86 box AP50 on composites but 0.19 on photos whose largest plant fills under 10% of the frame and 0.27 on scene photos (0.72 on single large plants). 95% of photos were never boxed. 5,177 train trunk boxes sat on herbs or grasses. 12.2% of real boxes have no anchor at IoU 0.5 (the smallest anchor is 90 px at 448). A 3-agent survey and adversarial check of 15 sources kept one source of real distant plant boxes, plus one audit source.
- **Data:**
  - **Open Images V7 plant boxes** (`data/openimages_plants.py`; CC BY 4.0 annotations, CC BY 2.0 photos, license and author kept per photo): 100,000 train and 3,736 validation photos. In 64% of them the largest plant box is under 10% of the frame. Whole Tree / Plant / Palm / Houseplant / Maple / Willow boxes are class-agnostic targets. Group boxes and per-flower classes are ignore regions. Depictions are dropped. Hard negatives are mined only where Tree and Plant were both human-verified (60%), since OI boxes are exhaustive only for verified classes. The validation photos split by hash into val and test halves.
  - **Visual Genome audit of the plant-free frames** (`negatives.py --vg`): 1,883 of 55,524 COCO plant_free frames (3.4%) carry a VG tree, bush, flower, grass or leaf object. They become kind `plant_vg`, which no consumer reads.
  - **Habit prompts** (`pseudo_boxes.py --habit-prompts`): OWLv2 prompts are limited to the genus' USDA growth habits (no trunk on forbs; grass, fern and moss prompts). Coverage:
    - 318K new photos: the 40 unboxed perennial genera, the never-boxed regional photos, and BioCLIP-scene-ranked ToL photos.
    - 23,034 old photos re-boxed, because they had a box their habit rules out.
  - **BioCLIP box check** (`data/box_check.py`): every OWLv2 box crop is scored with the teacher probe. A box is dropped when the photo's genus ranks below 10 on the crop while BioCLIP does name it on the whole photo. The result is `manifests/boxes_v3.parquet`.
- **Trainer** (`train_live_head.py --preset d046`):
  - Boxed-stream mix: composites 0.40 → 0.25, plus Open Images 0.15 and real scenes 0.15. Real scenes are our photos with the largest box under 10%, boxes covering under 25%, or 3+ boxes.
  - SSD loss: class-agnostic positives (`-log(1 - P(background))`), ignore regions, and per-image no-negatives (`train_detector.ssd_loss_batched`).
  - Anchors start at 0.1 instead of 0.2, settled by a 3,000-step A/B.
  - New genera start from their family's mean row.
  - New yardsticks: `scene_ap50` (the mining's fixed real-scene slice) and `oi_ap50` / `oi_app_ap50` (detections on ignore regions removed). Checkpoints are selected on pool top-1 + 0.25 × the mean of composite, scene and OI AP50.
- **Species model with the month-balanced photos** (`probe_v2`, 37,198 new embeddings), test 176,590 / test_season 5,012:

  | | d030 | `probe_d045a` (shipped) | `probe_v2` |
  |---|---|---|---|
  | Test top-1 | 85.46% | 85.57% | 85.33% |
  | test_season top-1 | 85.63% | 85.77% | 86.03% |
  | Test ECE | 0.006 | 0.006 | 0.005 |

  `probe_v2` is not better: −0.24 pt on the large test and +0.26 pt on the small season set, which is inside its ±1.2 pt interval. Bundle 0.7 keeps `probe_d045a`, which is also the live retrain's teacher.
- **Box check result:** 77.4% of 709,015 real boxes kept. By box area: ≥ 50% of the frame 99.9%, 10–50% 91.8%, 2–10% 67.3%, < 2% 42.2%. By prompt, leaf 57%, fruit 43% and trunk 64% boxes are dropped most. 20,951 photos lost every box and moved to the unboxed stream. `boxes_v3`: 647,737 boxes on 429,260 photos, 1,398 genera with train boxes.
- **Anchor A/B** (3,000 steps from `mnv4_live_d044`, val): min_ratio 0.1 vs 0.2 gives scene AP50 0.520 vs 0.501, OI 0.244 vs 0.232, composites 0.938 vs 0.880, plant-free raw box rate 10.1% vs 14.9%, selection metric 0.935 vs 0.917. 0.1 kept.
- **Full run** `mnv4_live_d046` (50,451 steps, best at 44,000). Test split, both models scored on `boxes_v3` and on d044's genera (`--eval-genera`):

  | | `mnv4_live_d044` (shipped) | `mnv4_live_d046` |
  |---|---|---|
  | Real-scene box AP50, app rules | 0.439 | 0.542 |
  | Open Images box AP50, app rules | 0.136 | 0.299 |
  | Real-photo box AP50, class-agnostic, app rules | 0.614 | 0.668 |
  | Composite box AP50 | 0.879 | 0.954 |
  | Mosaic box AP50 | 0.587 | 0.551 |
  | Whole-frame genus top-1 | 77.39% | 80.46% |
  | Pool top-1 | 78.39% | 82.10% |
  | Encounter top-1 | 80.32% | 83.82% |
  | Trait-genus recall | 81.02% | 85.27% |
  | Plant-free frames with any raw box ≥ 0.25 | 5.2% | 8.4% |

  - **Plant-free frames, with the app's gate** (`presence_gate`, float checkpoints, val, 6,000 plant-free frames and 6,000 degraded regional plant frames): a box is shown on 0.93% of plant-free frames vs 1.28%, and on 96.1% of degraded plant frames vs 94.4%. The rise in raw boxes is gated away because the whole-frame mass on plant-free frames halved (median 0.0098 → 0.0045). The live-warning gate passes 2.6% of plant-free frames vs 5.2%, and the toxic warning misses 0.8% of toxic-genus frames vs 1.5% before gating. Thresholds: boxes 0.451 → 0.495, warn 0.169 → 0.246 (to be re-picked on the INT8 graph).
  - **Mosaic AP50 regression** (−3.6 pt) is the only one. Not investigated. Mosaics tile four test photos with their full-frame fallback boxes, which the trainer no longer learns.
  - **Known gap:** a box the check drops just disappears, so on the 73,843 photos that keep other boxes, 124,274 rejected boxes (median 1.9% of the frame; 64% leaves, 14% wildflowers, 6% trees) are background to the SSD loss. Passing them as ignore regions is the follow-up.

## D-047 The app reaches the bundle server over the tailnet (2026-11-24)
- **Request:** "Can you make the app open over the tailnet."
- **Server:** no change was needed. `bundle_server.py` binds 0.0.0.0:8765, and Tailscale's netfilter mode (on) accepts `tailscale0` ahead of ufw. The page uses relative links, so it opens at the machine's MagicDNS name. Plain HTTP inside the tailnet travels over WireGuard.
- **App 0.7.1** (versionCode 12), `data/Servers.kt`:
  - Candidates, in order: the address saved in Setup, the home-network default, then the tailnet addresses from `app/local.properties` (`transferner.tailnet`, gitignored, because the repo is public).
  - All candidates are probed (`latest.json`, 4 s) at once, and the first in that order that answers serves the update check, the bundle download, the app update and the log upload. At home it stays on the LAN.
  - Settings names the server in use.
  - Checks: `ServersTest`, plus the end-to-end `DownloadTest` against the MagicDNS name.
- **Rollout:** published on the bundle server. App 0.7 knows only the LAN address, so it needs one update: in-app at home, or from the page over the tailnet.

## D-048 Bundle 0.8: the D-046 live model, with the INT8 logit shift (2026-11-25)
- **Request:** "Send it" (the user, after the D-046 results).
- **INT8 logit shift** (`export/detector_app.py --logit-shift auto`, the default for INT8; audit `live_int8_precision`). The INT8 `image_logits` output spanned the whole logit range, so near-equal genera tied and the app kept the alphabetically first. The whole-frame head's last conv (and the window copy's) now gets +c in its bias with a fused ReLU. The app only reads these outputs through softmax (live label, focus prior, warnings, presence, walk windows), which ignores the shift, and old apps ignore the sidecar's new `logit_shift` key.
  - c = 16 − the 0.5% quantile of the per-frame top logit on the 256 calibration photos = 38.1 for `mnv4_live_d046` (top logits run −24 to −5). Every genus within 16 of a frame's top stays exact. A clamped genus keeps at most e^−16 of the top's probability.
  - Output scale: image_logits 0.366 → 0.116, region_logits 0.638 → 0.111 (d044 → d046 sidecars).
  - `tests/test_detector_live.py`: the softmax and the other outputs are unchanged and the trained model is not modified.
  - **Measured against no shift** (same model, `--logit-shift 0`, scratch export; regional test 11,812): ties at top-1 3.71% → 1.96% of frames, top-1 79.18% → 79.22%, top-5 91.80% → 91.83%, KL to float 0.0541 → 0.0558. The ties halve, but top-1 does not measurably change (4 photos). The audit's +0.13–0.17 pt estimate does not reproduce on this model. It is kept because it costs nothing and halves the alphabetical tie-breaks.
- **Export** (`mnv4_live_d046`, regional test 11,812 photos): float 80.51% → INT8 79.22% whole-frame genus top-1 (−1.30 ± 0.38 pt paired; d044 lost 1.45 pt on its own test), box AP50 0.637 → 0.633, top-1 ties 1.96% of frames. Window labels agree with float on 86.3% of 64 frames (d044: 86.1%).
- **Presence gate on the INT8 graph:** boxes 0.5233, warnings 0.1982 (0.7: 0.4533 / 0.172). Plant-free val frames passing the box gate 1.18% (0.7: 1.73%), the warning gate 2.75% (5.33%); toxic warnings missed before gating 0.77% (1.52%), and the gate adds 0.1 pt.
- **Live warnings** (float logits, regional test, `results/tables/warning_flags_d046.csv`, 0.8 thresholds): toxic photos missed 0.63% (0.7: 0.67%), serious 0.50% (0.67%), false alarms 25.0% (27.3%). Capture is unchanged (same probe).
- **Focus chip** rebuilt for the 1,398 genera (`eval/focus_prior.py --name mnv4_live_d046`, eps 0.01): right focus 80.4% → 82.9% test top-1.
- **Bundle 0.8:** `mnv4_live_d046` INT8 (3 outputs) plus `_rg` in group `app:11`, `probe_d045a`, 4,531 species, 211 forage genera, `min_app` 0. 4,201 files, 1,691 MB; a phone on 0.7 fetches only the changed files. Goldens rewritten (0.7's are in the scratchpad). The golden photo's detector top 5 has no tie now (0.5: Polemonium and Mertensia both 0.0949).
- **Checks before publishing,** against a private staging server on 127.0.0.1:
  - App 0.7.1: all 50 unit tests pass. It downloads 0.8 and picks the regions detector.
  - Apps 0.4.3 and 0.6 (worktrees at e5c36b7, 22405a0): both download 0.8, and the detector golden test passes. The 0.4.3 test reads detector.json from the *published* bundle, so it was run with a data folder where bundle and goldens are both 0.8. The only failure is the known trait wording ("Edible as described" against "Fruit edible as described"), as for 0.7.
- **Published 2026-11-25.** `latest.json` → 0.8, checked over the LAN and the tailnet.

## D-049 D-046b: the box check's rejects as ignore regions (2026-11-25, results 2026-11-26: not shipped)
- **Why:** D-046 dropped rejected boxes without replacing them, so on 73,843 photos that keep other boxes, 124,274 rejected boxes counted as background. Most are leaves, but 14% are wildflowers and 6% trees, often a neighbouring plant of another genus, which is exactly the distant plant the user asked for.
- **Change:**
  - `box_check.py` writes them to `manifests/boxes_v3_ignore.parquet` (boxes_v3 is byte-identical).
  - `train_live_head.py --ignore-boxes` passes them as ignore regions on the real-photo and scene streams: 101,742 boxes on 60,382 train photos. The SSD loss already blocks negatives at IoU ≥ 0.4 or IoA ≥ 0.5 with an ignore region.
  - `BoxSet(ignore=...)` carries them through the same crop as the targets (label 0 marks them; `tests/test_detector_live.py`).
- **Run:** `mnv4_live_d046b`, the D-046 recipe from `mnv4_live_d044` with only `--ignore-boxes` added, so it compares directly with `mnv4_live_d046`. The first launch died of HIP OOM because a GPU eval was started beside it, and it was restarted alone. That restart was killed at step 16,200 of 50,451 when the Claude Code session that launched it exited. Up to that point its val numbers matched D-046 at the same steps within noise (step 16,000: genus top-1 0.744 vs 0.742, scene AP50 0.537 vs 0.540, OI AP50 0.270 vs 0.259, plant-free box rate 11.3% vs 11.9%). The trainer saves no optimiser state, so it was rerun from the start on 2026-11-26 under `setsid nohup`, which detaches it from the session.
- **Test fix first:** the real-photo box test scores against boxes_v3, which lacks the rejects. A model no longer taught to call them background would be charged a false alarm for each one it finds.
  - `--boxes-only --ignore-boxes` now also scores real photos and real scenes with the test split's rejects as ignore regions (2,610 boxes on 8,241 photos; 1,362 in scenes). It uses `oi_eval`'s rule: a detection at least half inside a reject that matches no target is dropped.
  - Without ignores, that path reproduces the old numbers exactly.
- **Paired check:** `--dump-dets` saves the detections, and `eval/box_bootstrap.py` runs a paired photo bootstrap of AP50 (2,000 resamples, the same photo weights for both models). Matching is done once per photo and checked against `coco_map`, with a test in `tests/test_detector_live.py`. The interval covers this test set, not run-to-run training noise. No second seed was run.
- **Results** (test split, d044 genera; A = `mnv4_live_d046` as in bundle 0.8, B = `mnv4_live_d046b`, best step 50,451):

  | | A | B | B − A, 95% interval |
  |---|---|---|---|
  | Real-photo boxes AP50, rejects ignored | 0.658 | 0.649 | −0.009 [−0.014, −0.004] |
  | Same, app's box rules | 0.672 | 0.661 | −0.010 [−0.015, −0.003] |
  | Same, rejects not ignored | 0.655 | 0.644 | −0.011 [−0.015, −0.005] |
  | Real scenes AP50, rejects ignored | 0.563 | 0.566 | +0.003 [−0.003, +0.010] |
  | Real scenes AP50, app rules | 0.547 | 0.547 | −0.000 [−0.009, +0.010] |
  | Open Images AP50 (1,830 photos) | 0.293 | 0.291 | −0.002 [−0.007, +0.004] |
  | Genus top-1 / pool / encounter | 80.46 / 82.10 / 83.82% | 80.33 / 82.38 / 84.12% | |
  | Trait recall / composites / mosaic | 85.27% / 0.954 / 0.551 | 84.91% / 0.955 / 0.517 | |
  | INT8 genus top-1 (ties) | 79.22% (1.96%) | 79.04% (1.85%) | |
  | Plant-free frames: raw box / box shown after the float gate | 8.5% / 0.93% | 10.0% / 0.92% | |
  | INT8 gate (boxes / warning): plant-free frames passing | 1.18% / 2.75% | 1.15% / 2.57% | |

  - The test fix changed little: B trails by the same 0.01 with or without the rejects ignored.
  - Mosaic AP swings ±0.03 between evals of one run, and its targets also lack the rejects.
- **Why it lost** (real photos, app's box rules, objectness ≥ 0.5):
  - B finds more plants: 7,145 → 7,243 hits of 9,608 targets (+1.4%).
  - It also draws more false boxes: 3,586 → 3,986 (+11%). 2,421 → 2,702 of those lie at least half inside a target box.
  - The train rejects it stopped calling background are 64% leaves, 7% fruit and 6% tree trunks, all parts of a plant. Only 23% are whole plants: wildflowers, trees, shrubs, vines, grass, ferns, moss.
  - So it learned to box plant parts, and the extra part boxes cost more precision than the extra plants gained.
- **Decision:** not shipped. Bundle 0.8 keeps `mnv4_live_d046`. `--ignore-boxes` stays as an opt-in.
- **If revisited (not run):** ignore only the whole-plant rejects (wildflower, tree, plant, shrub, vine, grass, fern, moss) and keep the part rejects (leaf, fruit, flower, trunk) as background.

## D-050 App 0.7.2: Save to log works during model downloads, Send no longer crashes (2026-11-26)
- **Report:** "The logging photo function is broken". Asked what happens: "I hit save to log and nothing happens."
- **Evidence:** the server's last log upload was on 2026-11-24 02:08, from app 0.4.1; nothing has been posted since. Tonight (21:02-21:18) a phone on the tailnet downloaded the whole 0.8 bundle in four runs: the first two stopped at 21:05 and 21:13, the third finished at 21:16, and a fourth started at 21:18.
- **Causes** (found by a code sweep with independent verification; the second is confirmed in the 0.7.1 APK's bytecode):
  - **Save to log:** `saveResult` returned with no message whenever the bundle state was not Ready, which is the case for the whole of a model download and after a failed one. The loaded models kept working, so the camera and the result screen did too. The log list and thumbnails had the same check. During a download the live presence gate also fell to 0, so boxes showed on everything, and focus chips disappeared. Present since 0.1/0.3; in-app model updates (0.5) made it easy to reach.
  - **Send:** `deviceReport()`'s local `put(k, Any?)` inside `buildJsonObject` bound its own `put(k, JsonPrimitive(..))` calls to itself. The string re-quoted and doubled until OutOfMemoryError, so every Send closed the app before any request (since 0.6, 22405a0).
  - **Species retry:** a load retried on the same variant with fewer threads completed `speciesLoaded` with false first, so a retry that loaded fine still failed every identification until restart (since 0.2).
  - **Interrupted updates:** an update to a new version moves the installed version's unchanged files into the new directory before fetching the rest. If it was interrupted, the installed bundle stopped loading (Setup, no models on the phone) until the update was retried and finished.
- **Changes** (`AppViewModel`, `BundleRepository`, `core/Report.kt`, Settings, Live and Forage screens):
  - `inUse` is the bundle the loaded models came from (set by `loadModels`). Save, the log, thumbnails, the device report, focus, the live gate and the forage screen read it instead of the download state. A result records the bundle of the model that produced it (`identifierFiles`, set on the species thread), and that bundle's versions go in the log row.
  - Save reports failure ("Could not save to the log: ...") and ignores a second tap while saving.
  - The device report is written by `Report.json`.
  - The species retry completes `speciesLoaded` only once, with the retry's result.
  - A finished download goes to the camera only from Setup; elsewhere it says "New models installed". A failed download keeps the installed bundle Ready when it still loads ("Model download failed (...). Still using models 0.8.").
  - Settings model actions (re-plan, variant, threads, runtime) say why they wait while a download runs. Settings shows the models in use.
  - `BundleRepository`:
    - A failed download moves the files back.
    - `load()` repairs a bundle whose update was killed: a file the installed manifest lacks is taken from another version directory when its size and SHA-256 match.
    - One lock across the process serialises downloads and that repair. An earlier screen's download can outlive its ViewModel.
  - Thumbnails also look in the directory being downloaded.
- **Checks:**
  - Unit tests: 58 pass, 2 opt-in skipped. New: `ReportTest`, `ObservationLogTest` (add, entries, header migration and upload against a local server with the bundle server's rules), and `BundleRepairTest` (move-back after a failed update, repair after a killed one, and a same-size changed file never taken).
  - `DownloadTest` against the local bundle server passes.
  - Two adversarial review rounds; their confirmed findings are fixed. Left as known, rare and pre-existing: a species-retry token race across a concurrent `loadModels`, and capture rules swapped mid-identification by a finished download.
- **Not changed:** downloads still run inside the app, not in a background service. Closing the app can interrupt one (it is resumed from Setup, keeping the files already fetched). That is what happened at 21:05 and 21:13.
- **Published 2026-11-26 22:29** on the bundle server (app.json → 0.7.2, versionCode 13, sha256 34c4d062…). Checked over the LAN and the tailnet. 0.7.1 is offered the update in-app.

## D-051 Four deficits: second trait sources, false part boxes, the mosaic AP drop, downloads that survive closing the app (2026-11-30)
- **Request:** "Correct the following or propose solutions": USDA PLANTS and Clemson as second sources; about 0.44 false boxes per photo, mostly on parts of a plant; the unexplained 0.036 mosaic AP50 drop (D-046); downloads that stop when the app is closed, and the two races D-050 left.
- **Method:** one investigator and one adversarial reviewer per deficit, then one implementer, reviewer and fixer per stream; CPU only except the GPU runs listed below. Evidence and scripts: `$TRANSFERNER_DATA/ops/scripts/`, `results/tables/*_d051.csv`.
- **User decisions (2026-11-30):**
  1. USDA PLANTS ratings may raise the severity shown (Slight → low, Moderate → moderate, Severe → high), worded as USDA's rating for people or livestock, part and route not stated. "None" never makes a row or lowers anything.
  2. Drop the separate boxes inside a frame-filling plant (rule C4a) only if val photos confirm it under criteria fixed in advance. They did not (below).
  3. The bundle server may be restarted once for HTTP Range.
  4. Walk-mode buzz from people-focused sources only.

### Trait sources
- **USDA PLANTS** (`data/traits_usda.py`; not copyrighted, free for any use; no robots.txt; 838 requests at ≤ 1 per 1.1 s, cached in `raw/usda_plants/`).
  - Matched by each species' guarded USDA symbol (`growth_habit.csv`); the 120 perennials through SynonymGuard, misapplied names ('auct.', 'non') refused. A rating belongs to the taxon it names; a record naming another label species is not used.
  - 88 rows on 82 species (51 low, 20 moderate, 17 high). Part `unspecified`, ingestion 1, `scope` humans_or_livestock, `level` species/cultivar/infraspecific, `propagate` only for species-level Moderate/Severe (31 rows). Each row cites the species' own `plant-profile/<SYMBOL>/characteristics` page (tested).
  - USDA's field is coarse and has errors: it rates mountain laurel and nandina "None" (89 NC-toxic species are "None"), and buckwheat Severe. It covers none of the deadliest wild forbs (poison ivy, the hemlocks, jimsonweed have no characteristics record).
- **Clemson HGIC:** no structured fields; factsheets are copyrighted, so `data/traits/clemson_curated.csv` holds facts and links, no quotes. 5 rows used (serviceberry fruit; turnip and rutabaga leaves and roots). 4 contact facts (bloodroot, Carolina jessamine and Chinese tallow sap, tallow seed) are left out: they state no severity and would replace NC State's stated one.
- **Merge** (`traits_build`): all rows kept, the app takes the maximum severity. An edible claim on a species any source lists as toxic is shown as conditional (13 rows, 8 species; `category` keeps what the source says). Disagreements in `results/tables/trait_conflicts.csv` (USDA higher for 14 species, lower for 10). `species_flags.py` not re-run (training caps unchanged).
- **Coverage:** species with rows 953 → 982, toxic 643 → 677; test-image share with rows 24.96% → 25.85%; top-500 regional toxic 139 → 152; bryophytes still 0 of 521.

### Warning rules (app 0.7.3, mirrored in `eval/warning_flags.TraitRules`)
- (a) Severity is the maximum over all toxic rows, USDA included (decision 1). A cultivar-only rating (Bradford pear Severe) raises its species, and the chip names the cultivar.
- (b) Relatives, the congener union and the live genus level use only rows with `propagate`. An own milder row no longer hides a congener's spreading Moderate/Severe.
- (c) **Carrot family, fixed (a bug since D-045):** a genus with only mildly toxic cited species of its own read lower than one with none. Daucus (wild carrot), Heracleum, Angelica and Levisticum showed "Possibly mildly toxic". Now live level = max(genus, family), and carrot-family species with rows of their own, or with only mild genus relatives, also get the family's hemlocks. Wild carrot, American wild carrot, lovage and Angelica venenosa read "relative of a poisonous species", naming poison and water hemlock. Other families unchanged.
- (d) Walk-mode buzz (decision 4): a separate buzz level, computed like the live level but only from people-scoped rows (NC State, Clemson, hand rows). The on-screen warning still uses USDA. Buzzing genera 141 → 145 (the four carrot-family genera). 13 genera show "Possibly poisonous" but do not buzz, oaks among them.
- (e) **Monotone gate** (`bundle.py`, runs before every build): no species' banner or chip rank, no genus' live level and no buzzing genus may fall against the published catalog. Against 0.8: 0 decreases (254 increases).
- **Measured** (regional test, bundle 0.8 models, people-scoped truth; `results/tables/warning_flags_d051.csv`):

  | | 0.7.2 + bundle 0.8 | 0.7.3 + bundle 0.9 |
  |---|---|---|
  | Capture: toxic photos missed / severity-serious missed | 0.100% / 0.308% | 0.097% / 0.229% |
  | Capture: false alarms | 27.55% | 29.38% |
  | Live row: severity-serious missed / false alarms | 1.76% / 26.93% | 1.18% / 27.29% |
  | Walk buzz: serious missed (D-038) / false buzzes | 34.4% / 5.47% | 32.5% / 5.55% |

  Buzzing on every level-2 genus would have caught 11 more severity-serious test photos at 155 more false buzzes (oaks 36).
- **Parity:** the shared fixture `tests/fixtures/warning_parity.json` (44 species) and the full catalog give 0 mismatches between Kotlin and Python.

### False boxes on plant parts
- **Box rules re-selected on val** (`eval/box_rules.py`; val dumps of `mnv4_live_d046`, ~10 GPU min). Criteria fixed before val:
  - (a) whole-plant hits fall ≤ 1% overall and ≤ 2% under 25% of the frame, on real photos and scenes;
  - (b) Open Images val AP50 ≥ −0.005 and hits ≤ −1%;
  - (c) lower bound of the whole-plant AP50 change ≥ −0.005.
- **Result: no candidate passes; B0 stays.** C4a cuts drawn false rectangles 0.455 → 0.271 per val photo (test 0.489 → 0.306, INT8 −38%), but loses 14 of 257 whole plants under 25% of the frame on real photos and 11 of 162 in scenes. Those are separate small plants absorbed into a larger box, the plants D-046 was asked to find.
- **App 0.7.3 makes the rule tunable:** `contain_exempt_fill`, `contain_outer_ratio`, `max_candidates`, `max_shown` in tuning.json; bundle 0.9 ships today's values (0.8, 0, 6, 3). Kotlin/Python parity: 544 cases.
- **Training fix under test (T2, `--part-negatives R`, off by default, bit-identical at 0):**
  - Today an anchor half inside any target box is never mined as a negative, so a leaf or flower inside a plant's box is never taught as background.
  - With R, part-sized anchors (< R × the box) inside a whole-plant target covering ≥ 30% of the view, on non-scene real photos, become minable.
  - A/B: two 3,000-step arms from `mnv4_live_d046` (`mnv4_live_d051_ctl`, `_pn` with R 0.3), `ops/scripts/chain_partneg_d051.sh`, started 16:35.
  - **Pass rule, fixed before results** (pn vs ctl, val; Y2a = whole plants with 'a wildflower' counted as ambiguous):
    - (a) Y2a hits fall ≤ 1% on the v1/rebox slice, scenes and all val real photos; ≤ 2% under 25% of the frame on all val real photos; the interval's upper end ≥ 0 under 25% on v1/rebox and scenes.
    - (b) Open Images AP50 ≥ −0.005 and hits ≤ −1%.
    - (c) the lower bound of the Y2a AP50 change ≥ −0.005 on each real set.
    - (d) Y2a drawn false rectangles fall on the v1/rebox slice, interval below 0.
    - (e) no loss in genus or pool top-1 beyond 0.3 pt, and no rise in the plant-free box rate.
    - (f) Y2 is reported, not used.
  - If pn passes, the full run follows (~7.4 h). Result (2026-12-01): fails (a); see D-052.

### The mosaic AP50 drop: explained, a metric artifact
- The 500 test mosaics are deterministic. A third of their tiles are photos with no real box, whose target is the whole hard-edged tile.
- On untiled photos d046 draws the whole-frame box as often as d044, and better (AP50 0.608 → 0.653). With feathered pastes there is no deficit.
- The deficit is in scoring a box bounded by hard rectangular edges. On one photo pasted as a tile on black, at a matched box budget, whole-tile recall is 0.939 for d044 and 0.654 for d046.
- **Cause confirmed by A/B** (`chain_zoomout_d051.sh`, 2 × 3,000 steps from d044, ~65 GPU min): the real-scene stream's `RandomZoomOut` (D-046) pastes a whole photo with hard edges onto a flat fill, where only the small plants inside are targets. With it, the single-tile recall is 0.814 (reproducing the earlier A/B's 0.809); without it (`--no-scene-zoom-out`) it is 0.961.
- On the 4-tile grids at 3,000 steps it changes nothing (0.643 vs 0.638); that part of the drop grew over the remaining 41k steps and is not further isolated.
- Zoom-out helps small plants (solo-tile recall for plants at 5–20% of the tile 0.45 vs 0.32), and the app never sees hard edges (it squashes whole camera frames), so it stays.
- **Decision:** mosaic AP50 is no longer quoted in comparisons or decisions. D-046's "fallback boxes, which the trainer no longer learns" was wrong: d044 already had them off for vascular photos. Note: the val mosaic slice is all ToL photos (uuid order) and test is all regional.
- **Side fix:** `--preset d046` silently reset an explicit `--oi 0`, `--scene 0` or `--min-ratio 0` to its defaults; they now default to None. No earlier run passed a zero.

### App 0.7.3 (versionCode 14): downloads in a foreground service, the D-050 races
- **Why:** on 2026-11-26 the phone needed four runs for bundle 0.8. The download ran in the ViewModel, Android 15+ cuts the network of a backgrounded app, and each file restarted from byte 0. The phone is on API 36 (Android 16).
- **Foreground service** (`data/Downloads.kt`, `DownloadService.kt`, `HttpFetch.kt`): type dataSync, one process-wide controller, started inside the tap. Progress notification with Cancel. POST_NOTIFICATIONS is asked for, not required. onTimeout (6 h a day) cancels cleanly. WorkManager was not used: the cached 2.9.1 lacks the dataSync-timeout fix.
- **BundleRepository:**
  - `.part` files resume with `Range` and are checked by size and SHA-256; a 200 or a bad prefix means one full fetch.
  - Up to 6 files at once.
  - Unchanged files are moved only at the commit, so the installed bundle keeps loading during an update; the D-050 move-back and repair are kept. The APK download resumes the same way.
- **ViewModel:**
  - The installed bundle loads whenever none is in use; progress shows in Setup, the Live pill and Settings.
  - A download that finishes in the background loads its models at the next start.
  - A crash flag steps the plan down only when ApplicationExitInfo blames the model.
  - Install is disabled while a model download runs.
- **Races** (`core/SpeciesRunner.kt`): a generation number per load, so a stale load or retry never replaces a newer model; the model, its bundle and its capture rules read once per identification; two photos fuse only over the same species list.
- **Server** (`scripts/bundle_server.py`): HTTP/1.1 keep-alive, TCP_NODELAY, single byte ranges (206/416). Restarted 2026-11-30 15:55 after 18 h idle (decision 3); checked over the LAN and the tailnet. Old apps see the same 200 responses.

### Checks and release
- Unit tests: Kotlin 110 pass (3 opt-in skipped; 58 in 0.7.2); pytest 60 pass.
- Staging server on 127.0.0.1:8766: app 0.7.3 downloads bundle 0.9 (Moto CPU variant, 1.2 s) and updates 0.8 → 0.9 in 0.4 s with the species model moved, not fetched (`UpgradeTest` now takes `-Ptransferner.mirrorFrom/mirrorTo`).
- **Bundle 0.9** built with `--no-publish --min-app 14`, then published (below). Same models as 0.8; a phone on 0.8 fetches 4 files, 3.4 MB (catalog, forage, species, tuning). Goldens rewritten (0.8's in `app_golden.0.8`). App 0.7.2 refuses it until updated.
- **APK 0.7.3** built (sha256 13226201…, same signing key).
- **Published 2026-11-30 16:41** with the user's approval ("Publish both now"): app.json → 0.7.3 (versionCode 14, sha256 13226201…), then latest.json → 0.9 (min_app 14). Checked over the LAN and the tailnet (latest.json, app.json, the APK's hash, 0.9/catalog.json). 0.7.2, its app.json and 0.8's latest.json are kept in `$TRANSFERNER_DATA/ops/app_backup/0.7.2/` for rollback.
- **Not yet:** the T2 result, and checks only the phone can do:
  - Home within 1 s of the Download tap;
  - screen off until done;
  - swipe away and reopen mid-download (Live and Save still work);
  - Cancel from the notification;
  - Task Manager Stop, then resume.

## D-052 Part negatives: result and two variants; the input-size series on high-resolution photos (2026-12-01)

### T2 part negatives (D-051): result
All arms are 3,000 steps from `mnv4_live_d046`, scored on val against `mnv4_live_d051_ctl` with the app rule B0 at the default slider. Y2a counts 'a wildflower' as ambiguous. Tables: `results/tables/box_partneg{,_pnv1,_pnv2}_d051.csv`.

| val, all 52,376 real photos | ctl | pn (`--part-negatives 0.3`) | V1 (+ `--pn-nested-ignore`) | V2 (+ `--pn-unflag "a wildflower"`) |
|---|---|---|---|---|
| drawn false rectangles per photo (Y2a) | 0.290 | 0.172 (−41%) | 0.189 (−35%) | 0.186 (−36%) |
| app-rule AP50 (Y2a) | 0.604 | 0.723 | 0.716 | 0.702 |
| whole-plant hits (Y2a) | 19,133 | +345 | +294 | +283 |
| small whole plants hit (< 25% of the frame, 2,208 targets) | 985 | −59 [−78, −37] | −87 [−116, −57] | −63 [−83, −41] |
| Open Images val hits (human boxes, 4,869) | 1,294 | −14 [−32, +4] | +8 [−19, +36] | +1 [−16, +17] |
| Open Images val AP50 | 0.251 | 0.261 | 0.262 | 0.256 |
| genus top-1 / pool top-1 / plant-free box rate | 0.786 / 0.863 / 0.101 | 0.787 / 0.863 / 0.097 | 0.786 / 0.863 / 0.099 | 0.786 / 0.862 / 0.096 |

- **pn fails the pre-set rule** on (a): small plants −2.7% against a 2% limit; on the v1/rebox slice −12 of 284, in scenes −12 of 219. It also misses (b) by its point estimate (Open Images hits −1.08%). It passes (c), (d) and (e).
- **The variants (user 2026-11-30: "Run both and compare"; each changes one thing in pn):**
  - V1: whole-plant boxes nested in a larger box become ignore regions instead of background; 61,264 boxes on 45,277 photos.
  - V2: 'a wildflower' boxes, mostly flower heads, are not flagged as whole plants; 87,511 targets.
  - Neither recovers the small plants. V1 recovers Open Images (+8) but loses the most small plants. V2 is pn with less precision.
- **By eye** (48 of the small targets ctl finds and an arm loses; contact sheet made from `lost_small.py`, not kept): about half are real small plants (ferns, moss, low shrubs, pennywort, one distant tree). The rest are plant parts (held stems, grass seed heads) and trunk-only 'a tree' boxes. Ferns are the largest group lost by all three arms (pn loses 32 of its 84).
- **Decision: the user's** (the 2% limit was set by us, before results). On the table: 41% fewer false boxes and +0.12 AP50, against 59 of the 985 small plants found today. Flags: `--part-negatives`, `--pn-nested-ignore`, `--pn-unflag` (off by default; bit-identical when off; pytest).
- **Decided (user, 2026-12-01): "Use part negatives as is then."** The full retrain uses `--part-negatives` without V1 or V2. The small-plant loss is to be won back by other means: the user asked for alternative training and model changes for distant, small and cluttered plants, and for a search for what causes the misses (overnight, 2026-12-01).

### Input size on high-resolution photos
- **User (2026-11-30):** "See if a larger image size would be beneficial (like 720p)", 200 ms on average with jumps to 300 acceptable; then "Do 640 and download higher resolution images", "Enqueue the 576 run and then the 720 ... (conditional on higher resolution photos). Also make sure to include photos below the training resolution on these runs as well as true negatives", and "All arms on high-res".
- **Photos:** `data/download_hr.py` fetched 1,280 px copies of the detector's boxed photos (iNat originals, 2,048 px). The stored copies are 640 px, made from iNat's 1,024 px "large".
  - `manifests/images_hr.parquet`: 427,244 rows. Status: ok 425,315 (val 68,189), skipped_small 1,923 (original ≤ 640 px), failed 5, rejected_mismatch 1.
  - A copy is ok only if its aspect ratio is within 1% and its phash at the stored size is within 6 bits.
  - Pixel audit of 3,049 random ok copies, area-resized to the stored size: mean absolute difference median 3.3/255, max 12.0/255; aspect within 0.27%.
- **Trainer** (`train_live_head.py`, off by default; bit-identical when off, frozen-copy tests):
  - `--images-hr MANIFEST`: the real-photo, real-scene, composite and whole-frame streams decode the ok copy; every other photo reads its stored copy. Photos below the training size stay in: 1,844 boxed photos at 720, and 1,275,456 whole-frame photos that have no copy. Open Images, plant-free frames, vegetation scenes and every val/test yardstick keep their stored copies.
  - `--img-negatives P` with `--negatives-manifest`: plant-free frames take a share P of the whole-frame stream, with a uniform target ×0.5, no teacher and no box loss. With P 0.10 they are 11.25% of samples per step.
  - `--min-negative-share F` aborts a run whose plant-free frames are below F of the distinct training images. Today's `negatives.parquet` gives 3.68%. `negatives_v2.parquet` (366,119 train frames, 14.8%) can be used after its OWLv2 vegetation screen.
  - Review fixes carried in: the share check allows a 1e-9 tolerance, and the abort message's suggested value passes its own check. Note that `--max-steps` cannot lengthen a run past `--epochs` passes.
- **Memory:** a 720 px smoke at batch 32+96 ran out of memory at the first step; the step-0 eval worked. `cls_logits` is anchors × 1,399 per photo.
  - A probe peaked at 16.5 GiB for 448 × 128, 16.6 GiB for 640 × 64 and 21.2 GiB for 720 × 64.
  - All four high-res arms therefore use batch 16+48 for 6,000 steps, the same 384K samples as ctl's 32+96 × 3,000. 720 falls back to 12+36 × 8,000 if it runs out of memory.
- **Queue** (`ops/scripts/gpu_queue_hr_d051.sh`, started 2026-12-01 01:00; replaces stages 2–4 of `gpu_queue_d051.sh`, whose 640 arm was on the stored photos). The arms run in the user's order: `hr640`, `hr576`, `hr720`, then `hr448`, the matched control.
  - Each arm is scored on val twice: on the stored copies (today's 640×480 analysis frame) and on the high-res copies (an analysis frame raised to match). It is also scored on Open Images.
  - `dump_val.py --images-hr` and `--rescale 448` write boxes in the 448 frame, so `box_rules compare` applies.
  - Comparisons: each arm against ctl on stored val, and 640/576/720 against hr448 on high-res val.
  - Then the clutter zoom-out arm (czo) is scored against zo, and the negatives v2 OWLv2 screen runs (~3.7 h).
- Shipping a larger input also needs the app's analysis frame raised: today ImageAnalysis is 640×480. Result: pending.

## D-053 Why the live detector misses small, distant and crowded plants: overnight audit (2026-12-01)
- **Request (user, 2026-12-01):** "Use part negatives as is then. Investigate alternative training, model modification, etc. to increase distant/small plant detection and cluttered scene performance", then "Act autonomously through the night and see if you can discover what is causing the misses, and find other performance issues and flaws."
- **Method:**
  - A miss funnel on val (52,376 real photos; Y2a whole-plant targets) for ctl, pn and hr640. For each target it finds the first stage of the app pipeline that loses it: presence gate, no pre-NMS box at IoU 0.5, NMS, score under the slider (0.25), the second-box threshold (0.4), the top-6 candidates, or the box rules.
  - Two independent code audits: the trainer, and the path from app frame to boxes. Their main claims were re-checked here (code, sidecar, CPU reruns).
  - Contact sheets checked by eye.
  - Scratch scripts are in the session scratchpad, not kept.

### Findings, largest first
- **1. The presence gate hides distant and crowded plants (app, `Models.kt:133`).**
  - The gate is the top-5 genus mass of the whole frame, so it measures how sure the genus is, not whether a plant is present. It was fitted to keep 97% of single-subject iNat frames (D-044).
  - Open Images val (1,906 photos, float ctl): 66% of photos are gated (the audit's INT8 run: 67%). Among photos whose largest plant is under 10% of the frame, 94% are gated.
  - App hits on Open Images: 1,294 ungated, 516 gated. Plants under 2% of the frame: 172 → 8. Plants at 2–10%: 337 → 25.
  - Every Open Images number in D-046 to D-052 was scored without the gate, so it overstates what the phone shows about 2.5×. Our yardsticks never measured this.
  - **The warning gate does the same to the live toxic row** (`presence_warn` 0.1982, fitted on close-ups of toxic genera). It hides the row on 50% of Open Images plant photos, and on 79–81% when the largest plant is under 10% of the frame (float ctl; audit INT8: 55% and 84%). The capture result (BioCLIP) is not affected. For distant plants the live row is mostly absent, not silent by design. Any change is a safety trade and is the user's.
  - On iNat val the gate removes 23–28% of the small-plant misses (see 3). It grows with the plants in the frame: 5% of targets are gated on single-plant photos, 11% with 2, 18% with 3–4, and 45% with 5 or more.
  - **Fix measured (float ctl): show boxes when the gate passes OR the top box's objectness is at least τ.** The plant-free cost is the share of 8,483 plant-free val frames that then show a box.

    | τ | Plant-free frames with a box | OI app hits (<2% / 2–10%) | val real Y2a hits <10% / <25% |
    |---|---|---|---|
    | today (gate only) | 0.91% | 516 (8 / 25) | 237 / 985 |
    | 0.8 | 2.05% | 938 (76 / 203) | 252 / 1,032 |
    | 0.7 | 2.65% | 1,063 (100 / 258) | 255 / 1,046 |
    | 0.5 | 4.82% | 1,184 (135 / 308) | 269 / 1,066 |

    - Val false rectangles per photo rise from 0.290 to 0.293–0.298.
    - This is a bundle tuning value plus a few lines in `Models.kt`; no retrain is needed.
    - The trade (more boxes on plant-free frames) is the user's. Field use is woods and fields by day, where plant-free frames are rare.
  - **Gates compared at a matched cost** (06:45; float ctl, CPU pass over val: 8,483 plant-free frames, all 1,906 Open Images photos, the 2,563 scene photos plus 3,000 other real photos, 1,557 vegetation frames). "Shows a box" = the gate passes and the top box reaches the 0.25 slider. Columns: by the largest whole plant's share of the frame.

    | Gate | Plant-free | OI <2% | OI 2–10% | OI 10–25% | OI all | iNat <10% | iNat 10–25% | Scenes |
    |---|---|---|---|---|---|---|---|---|
    | no gate | 9.54% | 0.79 | 0.88 | 0.91 | 0.85 | 0.97 | 1.00 | 0.99 |
    | today: top-5 ≥ 0.523 | 0.91% | 0.06 | 0.06 | 0.12 | 0.32 | 0.81 | 0.97 | 0.96 |
    | top-5 ≥ 0.161 (tuning only) | 2.04% | 0.22 | 0.23 | 0.36 | 0.49 | 0.95 | 1.00 | 0.99 |
    | top-5 ≥ 0.523 OR top box ≥ 0.8 | 2.05% | 0.23 | 0.40 | 0.52 | 0.52 | 0.88 | 0.99 | 0.97 |
    | top-5 ≥ 0.4 OR top box ≥ 0.8 | 2.29% | 0.26 | 0.41 | 0.53 | 0.54 | 0.92 | 0.99 | 0.98 |
    | top-5 ≥ 0.3 OR top box ≥ 0.8 | 2.50% | 0.28 | 0.42 | 0.55 | 0.57 | 0.94 | 1.00 | 0.99 |
    | presence probe (see below) | 2.04% | 0.54 | 0.65 | 0.67 | 0.66 | 0.89 | 0.95 | 0.97 |
    | presence probe OR top box ≥ 0.8 | 2.04% | 0.50 | 0.65 | 0.66 | 0.64 | 0.94 | 0.99 | 0.97 |
    | presence probe OR top box ≥ 0.8 | 2.63% | 0.56 | 0.70 | 0.72 | 0.69 | 0.95 | 0.99 | 0.98 |

    - Lowering today's threshold alone is nearly as good as the OR rule, keeps iNat close-ups better, and needs no app code: `presence_boxes` is a bundle tuning value. The OR rule reaches more 2–25% plants.
  - **The user's own walks** (`field_logs/moto-g-power-2025-f76688`, walk mode on 2026-11-25, bundle 0.8 = d046 INT8). The phone saved one frame per second plus a log line per frame (presence, top genera, best objectness, boxes).
    - **Correction (user, 2026-12-01): "that data is partly incorrect due to user error ... it's partly indoor/residence non-plant data."** The first version of this bullet counted every frame of the two longer walks.
    - All 166 matched frames were then labelled by eye (`walk_check_labelled.csv` in the session scratchpad, not kept): 77 with a plant clearly in view (a sidewalk at dusk with fig plants, fennel, weeds; often motion-blurred), 10 marginal (plants only at the edge), and 79 without a plant (60 indoors, the rest porch, door and appliance shots).
    - Plant frames: float d046 has a box at or above the 0.25 slider on 64 of 77. Today's gate shows it on 40 of those 64 and hides 24 (38%), including fig plants boxed at 0.70–0.91 with presence 0.26–0.34. The genus is uncertain (dusk, blur), not the plant.

      | Gate | Plant frames showing a box (of 64 with one) | No-plant frames showing a box (of 79) |
      |---|---|---|
      | today (top-5 ≥ 0.523) | 40 | 0 |
      | top-5 ≥ 0.4 OR top box ≥ 0.8 | 46 | 0 |
      | top-5 ≥ 0.3 | 50 | 0 |
      | top-5 ≥ 0.3 OR top box ≥ 0.8 | 51 | 0 |
      | top-5 ≥ 0.161 | 57 | 0 |

    - The no-plant frames are a small field check of the cost. Before any gate, 8 of 79 have a box at or above 0.25, mostly on the couch and floor. Every setting above, the loosest included, still hides all 8: their top-5 mass is 0.00–0.01.
    - Phone against float on the same saved frames: the saved JPEG and the nearest log line can be up to 0.6 s apart while the camera swings, so per-frame agreement is loose. Over the plant frames, the phone's median best objectness is 0.31 against float's 0.40, which fits the INT8 objectness shift (5b). A YUV range error would be baked into the saved JPEG too, so this check cannot see one.
    - The uniform genus output on 30% of logged frames (Abdra, Abelia, Abelmoschus at 0.001 each, the alphabetical first) comes mostly from the indoor frames. It is the model's own "no plant" answer. Plant-free frames are trained toward a flat distribution, and float gives the same on those frames (top-5 mass 0.005). It is not the INT8 logit clamp: the frames' top logits are −2 to −9, far above −38.1.
    - The logsumexp and the max of the genus logits are useless as gates: plant-free frames score higher on them than plant photos do (at 0.91%, they pass 0.4% of Open Images photos).
    - **Presence probe:** a logistic regression on the whole-frame head's 1,280-d hidden layer, fit on train photos (4,000 plant-free, 2,500 iNat, 2,500 Open Images), scored on val. That layer is what a dedicated presence logit would read: one more output row of the head's last 1×1 conv. At equal cost it shows boxes on 66% of Open Images photos against 49–52% for the best tuning, and 54% of those with plants under 2% against 22%. Trained with the network rather than probed afterwards, it can only do better. It needs a training target (any plant against plant-free), an export output and app code, so it belongs in the full retrain.
- **2. About 30% of val's "small whole plants" are tree-trunk slices.**
  - 5,593 'a tree' boxes (19% of them) are over 3× taller than wide. 4,554 of those touch the top edge, and 4,541 are in the train split.
  - By eye, 22 of 24 random train ones are trunk slices of background trees. BioCLIP crop_p has a median of 0.14 for them, against 0.99 for other tree boxes. They passed the box check (D-046) at rank ≤ 10.
  - They are 285 of the 950 Y2a val targets under 10% of the frame (402 of 2,208 under 25%). No anchor fits them, and the model rarely boxes them: a trunk is a part (D-051).
  - Training teaches them as whole plants carrying the photo's genus.
  - Excluding them, ctl finds 32.8% of real small plants under 10% (24.9% with them) and 51.5% under 25% (44.7%).
- **3. Where the real small-plant misses go** (trunk slices excluded):
  - ctl, under 10% of the frame (665 targets) and under 25% (1,806):
    - the model scores the plant under 0.25: 45% of misses (pn: 50%);
    - presence gate: 23–28%;
    - no box at IoU 0.5 among the top 300: 11%;
    - second-box threshold 0.4: 9–12%;
    - containment or max shown: 5–7%;
    - NMS: 2%.
  - The top-6 candidate cut does not bind: `max_candidates` 10 or 20 changes nothing (both sweeps).
  - hr640 lowers the share under 0.25 (to 33%), but the gate share is unchanged.
- **4. Training teaches small and distant plants as background** (`ssd_loss_batched`, `LiveBoxSet`; confirmed in the code):
  - **(a) A small plant's neighbouring anchors are hard negatives.** A plant smaller than the 45 px anchor gets one positive, its forced best match, which usually has IoU < 0.5. No anchor lies half inside it, so `inside_ignore` protects nothing. The neighbours that see the same plant have the highest objectness among unmatched anchors and are mined first.
    - Audit sample: 51 GTs ≤45 px had about 1 positive each and 112 mined negatives at IoU ≥ 0.1. On Open Images, 1,035 of 1,705 mined negatives overlap a GT at IoU ≥ 0.1.
  - **(b) The 32-negative floor (D-044) applies to every image, not only plant-free frames.** It binds on 79% of real photos and 51% of scenes: 32 negatives against one small plant, on the least exhaustively labelled photos.
  - **(c) Composites' vegetation canvases are mined as background.** Composites are 25% of boxed samples, pasted on forest, field and meadow scenes. 68% of their mined negatives touch no GT and sit on background trees and shrubs, which the Open Images stream teaches as positives.
  - These fit the main symptom in 3: small plants scored under 0.25.
- **5. INT8 box output clamps shrinkage** (`detector_app.py` export; sidecar `boxes` scale 0.0217, zero point −23).
  - Regressions are limited to [−2.28, 3.26], so a box can never be narrower than 0.634× its anchor. The smallest square box INT8 can draw is 28 px at 448.
  - Audit (150 OI photos): 17% of the float top-300 regressions fall outside the range. For plants under 1%, a box at IoU ≥ 0.5 exists for 33.7% in float and 26.4% in INT8.
  - ~~Cause: the calibration photos are close-ups.~~ **Corrected (05:55–06:40):** the calibration photos are not the cause.
    - A histogram observer on the whole boxes tensor, calibrated on 256 train close-ups, picks [−9.3, 3.5]; with Open Images in the mix it picks [−9.7, 3.5].
    - The real cause is the export graph. The boxes output joins the 6 levels with one `torch.cat`. The PT2E quantizer's cat rule never fires, because it matches on `source_fn_stack`, which `torch.export` no longer records. So each level keeps its own range: 28×28 [−9.69, 3.67], 14×14 [−3.52, 3.28], …, 1×1 [−2.28, 3.26].
    - TFLite's CONCATENATION needs one scale, and the converter requantizes every input to the last one's. Seen in the shipped `.tflite`: level 0's tensor (scale 0.0524) is requantized to 0.0217 before the concat. The small-plant level is clamped by the whole-frame level's range.
  - **Fixed in the export** (`detector_app.py`; default on; `--box-range-last-level` restores the old graph):
    - The cat sits in a submodule (`BoxCat`). `box_range_over_levels()` gives it one observer shared by its six inputs and its output, as the quantizer's cat rule intends.
    - The output stays int8, so the app is unchanged. Tests are in `tests/test_detector_live.py`; the PT2E part runs in the export venv.
  - **Trial export of d046** (`--out-dir` in the scratchpad; nothing staged or published):
    - Boxes range [−9.46, 3.65], scale 0.0514. The smallest box is 0.15× its anchor, not 0.634×.
    - On 1,000 test photos: AP50 float 0.6656, INT8 0.6701; genus top-1 −0.4 ± 1.2 pt (n.s.); 14.15 MB.
    - Open Images val, all 4,869 plants: share with a top-300 box at IoU ≥ 0.5 (shipped / fixed / float). Plants under 0.5% of the frame: 0.105 / 0.135 / 0.146. 0.5–1%: 0.590 / 0.602 / 0.643. 1–2%: 0.688 / 0.696 / 0.761. 2% and larger: equal.
    - Ranked by float objectness, the fixed INT8 boxes match float in every size band (0.5–1%: 0.650 against 0.643; 1–2%: 0.761 against 0.761). The box precision is fully restored; what remains is objectness (5b).
- **5b. INT8 objectness runs low, most at level 0** (found 06:30; the shipped graph):
  - On 500 Open Images val photos, for float's top-300 anchors with objectness ≥ 0.02, the INT8 minus float objectness logit has a median of −0.41 at level 0 (28×28; IQR −0.62 to −0.23). It is −0.21 at level 1 and −0.10 to −0.12 at levels 2–5.
  - Level 0 keeps 70% of its float top-300 anchors in the INT8 top 300 (89 → 73 per photo); levels 2–5 keep 86–97%. Paired with float boxes, the INT8 objectness alone gives 0.58–0.60 at 0.5–1% and 0.69–0.70 at 1–2%: all of the remaining INT8 small-plant loss.
  - **Not the cause** (simulated in float, the rest of the graph float):
    - Level 0's genus logits are the only int8 genus call; the shared classifier runs in float at levels 1–5. Its range [−61.8, 0.00] is the quantizer's zero bound: no photo has a positive level-0 logit. Rounding them, with any calibration, changes nothing.
    - Level 0's int8 genus weights (per channel), its embedding output and its background logits: each below 0.002 logits.
    - The histogram observer: the min/max observer is worse (level 0 −0.44, level 1 −0.81; genus top-1 −3.8 pt).
  - So the shift comes from upstream INT8 noise (backbone or the heads' depthwise layers), and it is uneven across levels.
  - **Fixed in the export** (`detector_app.py`; default on; `--no-obj-shift` turns it off): per-level bias correction.
    - The export converts once. It measures each level's median INT8 − float objectness logit over float's top-300 anchors with objectness ≥ 0.02, on the 256 calibration photos plus 128 Open Images train photos (`--obj-shift-oi`). It adds that shift to the level's background-logit bias and quantizes again. The sidecar's `objectness_shift` records the shifts and the residual.
    - d046 shifts: −0.334, −0.161, −0.073, −0.153, −0.129, −0.156 (levels 0–5). Residual after the second pass: ±0.004.
    - On Open Images val (300 photos, not used for the fit): level-0 bias −0.41 → −0.07; level-0 anchors in the INT8 top 300 per photo 75.7 → 91.6 (float 91.4).
    - Trial export, both fixes (1,000 test photos): AP50 float 0.6656, INT8 0.6679; genus top-1 unchanged (the whole-frame head is untouched).
  - **Both fixes on Open Images val** (all 4,869 plants; share with a top-300 box at IoU ≥ 0.5):

    | Plants at | Shipped INT8 | Fixed INT8 | Float |
    |---|---|---|---|
    | <0.5% of the frame | 0.105 | 0.141 | 0.146 |
    | 0.5–1% | 0.590 | 0.631 | 0.643 |
    | 1–2% | 0.688 | 0.728 | 0.761 |
    | 2% and larger | equal | equal | equal |

    - The fixes recover 88%, 77% and 55% of the INT8 loss in these three bands.
    - App-rule hits (`box_rules.int8_dump`, the app's rules at the 0.25 slider; 4,869 plants):

      | Graph | Hits, no gate | <1% | 1–2% | 2–10% | ≥10% | Drawn boxes | Hits, today's gate |
      |---|---|---|---|---|---|---|---|
      | float | 1,254 | 41 | 100 | 325 | 788 | 2,606 | 493 |
      | shipped INT8 | 1,170 | 34 | 88 | 288 | 760 | 2,292 | 482 |
      | fixed INT8 | 1,218 | 42 | 99 | 296 | 781 | 2,484 | 490 |

      The fixes win back 48 of the 84 hits that INT8 loses. Under today's gate only 8 show, because the gate hides almost every distant plant (finding 1). The remaining 2–10% gap (296 against 325) is not box availability, which is equal there. It is INT8 noise in scores near the 0.25 and 0.4 thresholds.
    - Plant-free val (2,000 frames) whose top objectness reaches the 0.25 slider, before the gate: float 8.6%, shipped INT8 6.25%, corrected 7.45%. The phone moves back toward the float graph that every yardstick and threshold is measured on.
  - Neither fix changes the trained model or the app. Each needs the next export, the bundle's goldens and the app's golden test; publishing needs the user's approval.
- **6. Anchors.** The only tall anchors (1:2, 1:3) are at each level's main scale, so 15.9% of real boxes and 33% of OI boxes at 64–90 px have no anchor at IoU 0.5 (audit). Most of the zero-anchor small val targets are the trunk slices of 2.
- **7. Smaller flaws:**
  - The real-photo stream never zooms out while composites are on (`zoom_out=p_comp == 0`): only 4.5% of boxed samples are zoomed out. The median scene GT side is 147 px in training, against 109 px in eval.
  - With `--images-hr`, ClutterZoomOut's feather (4–16 source px) shrinks to 0.5–2.8 px.
  - RandomIoUCrop turns a partly visible plant whose centre leaves the crop into minable background (1.3% of real-photo and 3.7% of scene samples).
  - Suspected, not verified: the tracker (IoU 0.3 against the EMA box) drops small boxes while the phone pans; CameraX's YUV→RGB may use limited range; a landscape hold feeds the model a sideways scene.
- **8. Yardsticks.**
  - The "small plant" bucket (<25%, 2,208 Y2a targets) holds only 140 targets under 2%; 57% of it is 10–25%.
  - Open Images is scored without the gate (1).
  - `box_rules` app AP50 uses 100 candidates and no thresholds. That is not what the phone draws.

### Done tonight
- `box_rules.same_photos`: boxes equal within 0.01 px. A dump rescaled from another input size (D-052) differs by float rounding (3e-5 px), which stopped the hr640 compare. Test added.
- Trainer options, off by default (frozen-copy and synthetic tests, `tests/test_mine_protect.py`; full suite 154 passed):
  - `--mine-protect T`: anchors with IoU ≥ T against a GT, or holding at least half of a GT, are never mined. Part-negative anchors stay minable.
  - `--neg-floor-empty-only`: the floor applies only to images without positives.
  - `--no-comp-negatives`: no hard negatives on composites.
  - `--assign atss`: ATSS assignment. Per GT, the 9 anchors per level nearest its centre are candidates; a candidate with IoU ≥ the candidates' mean + std and its centre inside the GT is positive, and each GT keeps its best anchor.
    - Anchors at 448: a 24 px plant gets 5 positives (IoU 0.5 gives none, only the forced one). 60–70 px plants get 7–8 (4–5 at IoU 0.5). A 300 px plant gets 11 (16 at IoU 0.5); the whole frame gets 6 (6).
- `box_rules compare` gains rows (the existing rows are unchanged):
  - Y2t: Y2a with trunk slices ambiguous too.
  - Hit strata under 2% and at 2–10%.
  - With `--oi-presence-a/-b`, an `oi_gated` set: Open Images under the app's gate. The presence files come from a CPU pass, `ops/oi_presence_d051_<arm>.npz`.
  - pn against ctl on Y2t: hits under 25% −51 of 1,806 (−2.8%), so the trunk slices do not explain pn's small-plant loss.
- Data: `manifests/boxes_v3t.parquet` is boxes_v3 without the 4,541 train trunk slices.
  - After `drop_nested` and the trainer's filters, 1,969 of them were training positives: train boxes go from 391,994 to 390,025.
  - 434 photos lose their only box and leave the boxed stream. 3,731 ignore regions apply to the remaining train photos. `manifests/boxes_v3t_thin_ignore.parquet` holds them as ignore regions. Val and test are unchanged.
- **Queued A/B** (`ops/scripts/ab_mining_d053.sh`, after the candid GPU stages, ~12:15; 3 × ~1 h 20 min). Cumulative arms on the pn recipe (from d046, 3,000 steps, `--part-negatives 0.3`), each compared with the one before:
  - m1 = pn + `--mine-protect 0.3 --neg-floor-empty-only`;
  - m2 = m1 + `--no-comp-negatives`;
  - m3 = m2 + the trunk slices as ignore regions.
  - m4 = m3 + `--assign atss` (`ops/scripts/ab_atss_d053.sh`, after m3), compared with m3.
- **Input size so far:** hr640 against ctl on stored val gives Y2a hits +573 and OI +119, but false rectangles +0.14 per photo (+50%). Hits under 10% are +6 (n.s.). hr448 (the matched control) separates size from recipe.
- **Open Images under the app's gate** (`--oi-presence-a/-b`, CPU presence passes at each arm's own size; scratch tables, not committed). The gate hides about 1,250 of the 1,906 photos for every arm:
  - hr576 against ctl: hits +125 ungated, but only +30 [+6, +55] gated (516 → 546). False rectangles per gated photo 0.079 → 0.154.
  - hr640: +119 ungated, +22 [−5, +48] gated. hr720: +133 ungated, +10 [−16, +36] gated. Every size about doubles the false rectangles per gated photo (0.079 → 0.15–0.16).
  - pn against ctl: hits −14 ungated, +5 [−8, +18] gated; false rectangles 0.079 → 0.057.
  - So most of the size series' Open Images gain lands on photos the phone hides. The app-rule AP50 row ignores the gate in both sets (yardstick flaw 8).
  - hr720 (batch 12+36 after an out-of-memory, 8,000 steps) against ctl on stored val, all real photos (Y2t): hits +325 [+211, +432], AP50 −0.035, false rectangles +0.14 per photo, hits under 10% −12 (n.s.). hr576 gave hits +570 and AP50 +0.04, so 720 px is worse than 576 px.

### Results that landed 2026-12-01 morning and afternoon
- **Input size, against the matched control** (hr448 = the high-res recipe at 448; each arm on high-res val, all real photos, Y2t):

  | Arm | Hits | AP50 | False rectangles per photo | Hits <25% | Hits 2–10% | Hits <2% |
  |---|---|---|---|---|---|---|
  | hr576 | +347 [+240, +445] | −0.009 | 0.278 → 0.464 | +50 [+22, +82] | +20 [+4, +38] | +4 (n.s.) |
  | hr640 | +359 [+238, +463] | −0.044 | → 0.470 | +55 [+24, +89] | +26 [+8, +43] | +6 [+2, +11] |
  | hr720 | −13 (n.s.) | −0.101 | → 0.504 | +48 [+17, +77] | +17 [+0, +34] | +2 (n.s.) |

  - A larger input finds about 5% more plants under 25% of the frame. But it draws 67–80% more false rectangles at the same slider, and AP50 is flat or worse. Under the app's gate the Open Images gain is +10 to +30 hits (above).
  - It costs 1.65× (576) to 2.6× (720) the compute, and the app's analysis frame would have to grow.
  - hr448 against ctl (the recipe alone, stored val): hits +185, AP50 +0.044, false rectangles −0.035; 2–10% −18 [−34, −3].
  - **Conclusion: input size is not the lever. Keep 448.** 576 is the only candidate, and only with a slider retuned for its false rectangles.
- **Mining A/B, first arms** (`ops/scripts/ab_mining_d053.sh`; all real val photos, Y2t):
  - **m1** (pn + `--mine-protect 0.3 --neg-floor-empty-only`) against pn: whole-plant hits +2,053 [+1,957, +2,144], AP50 +0.069, false rectangles +0.025 per photo. But hits under 25% are −37 [−60, −13] and 2–10% −29 [−41, −17].
    - False "fills the frame" brackets rise from 1,973 to 4,105. Training-time scene AP50 is 0.534 → 0.459. The gain is mostly whole-frame boxes on close-ups.
    - **Cause: a flaw in `--mine-protect` as built tonight.** It protects every anchor holding half of any GT, which includes the whole-frame anchor, and every anchor at IoU ≥ 0.3, which includes the enclosing anchors of large plants. Standard mining taught those as background. Protection was meant only for small plants' neighbours (finding 4a).
    - **Fixed:** `--mine-protect-px S` limits protection to GTs under S px (square root of area) and to anchors up to 16× the GT's area. The default is off, so m1–m4 are unchanged; there are tests.
  - **m2** (m1 + `--no-comp-negatives`) against m1: about neutral. Hits +10 (n.s.), 2–10% +9 [+1, +18], Open Images +62 [+39, +85].
  - m3 and m4 share m1's flaw. Their pairwise compares (trunk slices out against m2, ATSS against m3) still isolate their own change.
  - **m3** (m2 + trunk slices as ignore regions, `boxes_v3t`) against m2, all real val photos (Y2t): hits +100 [+39, +161], AP50 +0.011, false rectangles +0.012, under 25% +15 (n.s.); Open Images +34 [+8, +61]. On scenes, 2–10% is −4 [−8, −1] of 56. Mildly positive: keep the trunk-free manifest for the retrain. Training-time scene AP50 stays at m1's lower level (0.447 against pn's 0.534).
  - **m4** (m3 + `--assign atss`) against m3, all real val photos (Y2t):
    - Hits +35 (n.s.), AP50 +0.0065 [+0.0034, +0.0093], false rectangles +0.0135.
    - **Under 2% of the frame: 4 → 10 of 99 [+2, +11]**, the only arm so far that moves the tiniest plants. Under 10%: +10 (n.s.). Under 25%: −15 (n.s.).
    - Open Images hits +44 [+15, +74], but false rectangles +0.071 per photo. Training-time plant-free box rate 0.122 → 0.165; scene AP50 0.447 → 0.427.
    - Verdict: ATSS gives tiny plants positives they never had, at a cost in false boxes, most of all on plant-free frames. It is a candidate for the retrain only with the false-box cost paid back, for example by a stricter slider. That needs a matched-precision comparison.
  - **At matched precision** (each arm at the slider where it draws pn's 0.172 Y2t false rectangles per val photo; app rule B0, all real val photos; interpolated over sliders 0.20–0.50; no intervals):

    | Arm | Slider | Whole-plant hits | <25% | <10% | <2% | Whole-frame brackets drawn |
    |---|---|---|---|---|---|---|
    | pn | 0.250 | 19,424 | 879 | 209 | 5 | 19,789 |
    | ctl | 0.464 | 16,914 | 835 | 182 | 4 | 15,860 |
    | m1 | 0.297 | 21,365 | 830 | 175 | 4 | 24,775 |
    | m2 | 0.317 | 21,323 | 840 | 184 | 5 | 24,807 |
    | m3 | 0.333 | 21,427 | 838 | 188 | 4 | 25,403 |
    | m4 (ATSS) | 0.342 | 21,433 | 814 | 191 | 9 | 25,629 |
    | m1a (`--neg-floor-empty-only` alone) | 0.289 | 19,220 | 874 | 200 | 4 | 19,522 |

    - The ~2,000 extra hits of m1–m4 come with ~5,000 more whole-frame brackets: close-ups boxed whole again, which m1's unbounded protection allowed. They are not small plants.
    - The negative floor alone (m1a) is pn or slightly worse. It is not a lever.
    - No arm beats pn on plants under 25% or 10% at equal precision. ATSS is the only change that lifts the tiniest (4 → 9 under 2%, against m3).
    - pn against ctl at equal precision: +2,510 hits, +44 under 25%, +27 under 10%. The part negatives' small-plant "loss" at the default slider is a precision trade, not a loss.
  - **Queued** (`ops/scripts/ab_mining2_d053.sh`, after m4, about 45 minutes each):
    - m1a = pn + `--neg-floor-empty-only`;
    - m1b = pn + `--mine-protect 0.3 --mine-protect-px 64`;
    - m1c = both.
    - Each is compared against pn, and m1c against m1.
- **Clutter zoom-out** (czo against zo, both 3,000 steps from d044; all real val photos, Y2t): AP50 +0.018, false rectangles −0.022, hits +23 (n.s.), 2–10% −13 (n.s.). On scenes, 2–10% is −4 [−8, −1]. On the composite controls czo loses whole-frame fallback recall at 0.25 (0.34 against 0.71). It is not a small-plant lever.

- **Negatives v2 finished** (the user: "ensure true negatives account for at least 10% of the total dataset"):
  - The OWLv2 plant screen covered 429,931 frames (11:59).
  - The cut was fixed by eye (`ops/negv2/rule.json` `owl_cut` 0.15) on 20 random non-firing new frames per band of the best plant-prompt box score. Frames with real vegetation: 0.10–0.15 about 1–2 of 20; 0.15–0.20 about 4; 0.20–0.25 about 8; 0.30–0.40 about 10; ≥ 0.40 about 14 (lawns, palms, shrubs, potted plants). Background vegetation taught as "no plant" is what finding 4c warns about.
  - `manifests/negatives_v2.parquet` rewritten: 302,190 plant-free train frames. That is 12.5% of the distinct training images by the trainer's count (366,119 and 14.8% before the screen), and 11.2–12.6% by `share_report`. 84,777 new train frames became `plant_suspect`.
  - For the retrain: `--negatives-manifest manifests/negatives_v2.parquet --min-negative-share 0.10`, with `--img-negatives` set to the value the start-up check prints.
- **Candid photos, `scenes` stage run** (`data/candid_boxes.py scenes`, CPU, after this morning's owl/embed/check GPU stages: 95,986 boxes scored on 44,137 photos):
  - 42,688 photos; 99.3% confirmed and 85.8% with a target. 1,449 were left out because the photographer logged a test observation of the same genus that day.
  - `manifests/boxes_candid.parquet`: 73,183 target boxes on 36,616 photos (61,198 train boxes). Median box 24% of the frame; a quarter under 6%.
  - `boxes_candid_ignore.parquet`: 2,603. `candid_scenes.parquet`: 3,817 scenes (3,194 train).
  - These are real distant and cluttered photos of the observed genus.
  - **`--candid`** (`train_live_head.candid_items`; test `tests/test_candid_items.py`) adds the candid train targets to the boxed real-photo stream, after `drop_nested` and the checkpoint's genera, with whole flags for part negatives and their ignore boxes. That is 30,634 photos and 37,077 targets. 4,562 of them (15%) are scene-like and reach the real-scene stream through `scene_flags`.
  - Arm m5 = pn + `--candid` is queued after m1a–m1c (`ops/scripts/ab_candid_d053.sh`) and compared against pn.
- **Plant-presence logit built** (`--presence-head W`, off by default; `tests/test_presence_head.py`):
  - One more 1×1 conv on the whole-frame head's 1,280-d hidden layer (after its ReLU, before the dropout): the layer the probe above read.
  - BCE loss per sample of both streams: 1 for every plant sample (photos, composites, Open Images, scenes, whole-frame photos), 0 for plant-free frames.
  - The genus outputs are unchanged with it (same weights, eval mode). `detector_prior` and the export load checkpoints that carry it. The export does not emit it yet: that needs an output, a sidecar entry and app code.
  - Arm m6 = pn + `--presence-head 1.0` is queued after m5 (`ops/scripts/ab_presence_d053.sh`). Its box and genus rows against pn show what the head costs. Its own logit is then compared with its top-5 gate at matched plant-free cost on the gate-study sets.

### Results that landed 2026-12-01 evening
- **m1b and m1c** (the fixed protection, `--mine-protect-px 64`), all real val photos against pn (Y2t, app rule B0 at 0.25):
  - m1b: hits +17 [−27, +64], under 25% −4, under 10% −4, false rectangles +231 [+149, +301], AP50 −0.005. Neutral.
  - m1c (m1b + `--neg-floor-empty-only`): AP50 −0.016, false rectangles +1,490, under 25% +18 [+3, +32], under 10% −1. Worse.
  - At matched precision (0.172 Y2t false rectangles per photo), table above: m1b 19,364 hits, 869 / 202 / 5 under 25% / 10% / 2%; m1c 19,066, 872 / 201 / 4. pn: 19,424, 879 / 209 / 5.
  - **Closed:** protecting small plants' anchors from hard-negative mining is not a small-plant lever. Mining is not what hides them.
- **m5 (`--candid`) against pn:**
  - Scenes (2,563): AP50 +0.019 [+0.000, +0.037], hits +19 [+4, +33], false rectangles −40 [−72, −7].
  - All real val photos: AP50 +0.016 [+0.012, +0.020], false rectangles −318 [−455, −179], hits +25 (n.s.), under 10% −17 [−31, −2], false 'fills the frame' brackets +139 [+73, +199].
  - Open Images: training-time AP50 0.277 against 0.272; drawn false rectangles −27 [−59, +4].
  - At matched precision it cannot reach pn's false-rectangle rate within the slider sweep (0.168 at 0.20): 19,538 hits, 872 / 194 / 3 under 25% / 10% / 2%.
  - **Leak check:** the candid split follows `splits.parquet`, and `boxes_v3` keeps its own split (finding 6). 437 candid train observations have photos in boxes_v3 val: 1,009 of the 52,376 real val photos and 14 of the 2,563 scenes. Without those photos the result holds: all real AP50 +0.0157 [+0.012, +0.020], false rectangles −324; scenes AP50 +0.019, hits +19 [+4, +34], false rectangles −39 [−70, −5].
  - **Verdict:** the only arm that helps cluttered scenes, at a small cost on plants under 10% and on whole-frame brackets. Carry it into the retrain, with `--clean-split`.
- **Finding 6, the live head's validation is partly on its training photos** (since D-045):
  - `boxes_v3` (built 2026-11-25) keeps the split of its build. The D-045 re-split (`splits.parquet`, `img_emb_v2`) moved 19,839 of its val photos into `img_emb_v2`'s train, and 19,821 of its train photos into `img_emb_v2`'s val. Test is identical in both (11,812 photos), so test numbers are clean. 528 observations also span boxes_v3's own train and val (665 val photos).
  - The whole-frame stream trains on `--emb artifacts/img_emb_v2` train with genus labels. So it sees 29% of the detector's val photos.
  - Whole-frame genus top-1 (pn, val): ToL photos it trained on 0.830, the rest 0.739; regional 0.882 against 0.853. The gate passes 96.8% against 95.6% of ToL photos.
  - The trainer's regional pool (`pool_top1`, `encounter_top1`, `top50_recall`) and trait set read `artifacts/img_emb/val` (v1). 14,160 of its 20,352 photos (70%) are in `img_emb_v2`'s train. These metrics are inflated, and `--preset d044` selects on pool top-1.
  - **Box metrics are not affected.** pn's whole-plant recall on val photos the whole-frame stream trained on, against the rest: ToL 0.771 against 0.773; regional 0.848 against 0.859. False rectangles per photo 0.186 against 0.172 (ToL). Every box result in D-051 and D-053 stands. Genus-metric deltas between arms share the inflation.
  - **Fix: `--clean-split`** (off by default so running arms stay comparable; `tests/test_clean_split.py`):
    - The whole-frame stream leaves out the box manifest's val/test photos and their observations: 21,124 of 1,614,525.
    - `--candid` leaves out photos of those observations: 703 of 30,634.
    - The regional pool and trait set read `--emb`'s val without the box manifest's train photos and observations. The pool is 7,503 photos (20,352 today); the trait set 7,790.
    - **Size of the inflation** (pn, GPU, `pool_check.py` second run; the first was void, see below):

      | Pool | Photos | pool top-1 | encounter top-1 | top-50 recall | top-5 gate passes (0.5233) |
      |---|---|---|---|---|---|
      | Today's (img_emb v1 val, regional) | 20,352 | 0.863 | 0.878 | 0.874 | 97.48% |
      | its photos in img_emb_v2's train | 14,160 | 0.873 | 0.886 | 0.881 | 97.54% |
      | its other photos | 6,192 | 0.840 | 0.864 | 0.853 | 97.37% |
      | `--clean-split` pool | 7,502 | 0.847 | 0.864 | 0.866 | 97.47% |

      Pool top-1 reads about 1.6 points high, encounter top-1 about 1.4. The gate's calibration pool (`presence_gate.py` reads the same v1 pool) is not materially affected: 97.5% pass on either half.
  - A full re-split of `boxes_v3` to `splits.parquet` would also clean the box stream. It would invalidate every val target table and yardstick, so it is not proposed now.
- **m6 (`--presence-head 1.0`) against pn:**
  - All real val photos: AP50 +0.0175 [+0.014, +0.022], hits +146 [+62, +229], false rectangles −546 [−671, −411], under 10% −12 (n.s.), false brackets +108 [+46, +161].
  - Scenes: AP50 +0.021 [−0.002, +0.043], false rectangles −38 [−70, −8]. Open Images false rectangles +3 (n.s.).
  - Training-time val: genus top-1 0.785 against 0.787, pool top-1 0.861 against 0.863, scene AP50 0.540 against 0.534, OI AP50 0.277 against 0.272, plant-free box rate 0.103 against 0.097.
  - The extra objective helps the boxes as well (likely through the shared trunk) at no genus cost. Carry it into the retrain.
  - **As a gate** (m6's own logit against its top-5 gate, `presence_feats.py` val sets; share of photos that show a box, the gate passing and the top box ≥ 0.25):

    | Gate, at plant-free cost | Plant-free | OI all | OI < 2% | OI 2–10% | iNat < 10% | iNat 10–25% | iNat ≥ 25% | Scenes | Vegetation |
    |---|---|---|---|---|---|---|---|---|---|
    | Top-5 ≥ 0.523 (today) | 0.73% | 0.334 | 0.091 | 0.084 | 0.797 | 0.961 | 0.943 | 0.948 | 0.148 |
    | Presence ≥ 4.67 | 0.72% | 0.466 | 0.262 | 0.344 | 0.844 | 0.939 | 0.917 | 0.929 | 0.386 |
    | Top-5 ≥ 0.175 | 2.04% | 0.566 | 0.360 | 0.377 | 0.922 | 0.989 | 0.985 | 0.975 | 0.515 |
    | Presence ≥ 3.16 | 2.04% | 0.645 | 0.480 | 0.564 | 0.938 | 0.989 | 0.985 | 0.974 | 0.654 |

    - At today's cost the presence gate shows boxes on 2.9× the OI photos whose largest plant is under 2% of the frame, and 4× those at 2–10%, but loses 2–3 points on iNat close-ups and scenes. An OR of the two gates at the same cost does not escape that trade (best OR: OI 0.46, iNat ≥ 25% 0.91).
    - At 2% plant-free cost the presence gate matches top-5 on iNat and wins on OI (0.645 against 0.566).
    - Using it needs an export output, a sidecar entry, app code and a gate re-fit. The cost point is the user's choice.
- **m7 (D-049's "if revisited": only the box check's whole-plant rejects as ignore regions,** `manifests/boxes_v3_ignore_whole.parquet`: 23,434 train boxes on 15,042 photos, 9,715 of them under 0.5% of the frame) against pn:
  - All real val photos: AP50 −0.008 [−0.010, −0.002], hits −187 [−278, −106], under 25% −30 [−56, −3], under 10% −28 [−41, −14], false rectangles +15 (n.s.). Scenes: neutral.
  - Open Images at 0.25: 1,274 hits against pn's 1,280, the same by size; training-time OI AP50 0.277 against 0.272.
  - **Closed:** teaching the rejected small whole plants as background is not what hides distant plants. Ignoring them costs small-plant hits.
- **m8 (negatives v2 at the user's 10% rule)** against pn. The start-up check: plant-free frames are 14.72% of the 2,052,756 distinct training images and 10.50% of each step's samples ((0.15 × 32 + 0.09 × 96) / 128). pn's recipe reads 66,843 plant-free frames and no whole-frame negatives: about 4% of images and 3.75% of samples, short of the rule.
  - All real val photos: AP50 +0.002 (n.s.), hits −121 [−207, −30], false rectangles +140 [+1, +274], under 10% −8 (n.s.). Scenes: neutral. At pn's precision: 19,259 hits (pn 19,424), 871 / 200 / 5 under 25% / 10% / 2%.
  - Part of the hit loss is the gate: m8's top-5 gate passes 96.49% of real val photos against pn's 96.66%.
  - Open Images at 0.25: 1,320 hits (pn 1,280), 0.433 false per photo (0.389). The training-time plant-free box rate (raw boxes on the fixed v1 val frames) is 0.112 against 0.097.
  - Genus: top-1 0.785 against 0.787, encounter top-1 0.879 against 0.877.
  - **Verdict:** a small box cost, the price of the rule. It goes into the retrain.
  - **Top-5 gate at matched plant-free cost** (`presence_feats.py` val sets; share of photos that show a box). At 0.73% of plant-free frames: pn OI 0.309, iNat < 10% 0.797, 10–25% 0.928, ≥ 25% 0.930, scenes 0.944; m8 0.313 / 0.844 / 0.923 / 0.934 / 0.941; m6 0.333 / 0.797 / 0.961 / 0.941 / 0.947. m8's gate is no worse than pn's; m6's top-5 gate is better than pn's as well as its own presence logit being better still on distant plants. At today's threshold the plant-free cost is pn 0.83%, m8 0.79%, m6 0.73%.
- **m9, the retrain recipe at arm length** (pn + trunk slices out + `--candid` + `--presence-head 1.0` + negatives v2 + `--clean-split`; `ops/scripts/ab_combo_d053.sh`). Start-up as designed: 21,124 whole-frame photos left out, 29,931 candid photos, plant-free 14.66% of images and 10.50% of samples, a clean pool of 7,503.
  - Against pn, all real val photos: AP50 −0.002 (n.s.), hits −44 (n.s.), false rectangles +233 [+101, +369], under 25% +14 (n.s.). Scenes: AP50 +0.008 (n.s.), hits +13. OI false +52.
  - Against m6: AP50 −0.020 [−0.024, −0.017], hits −190, false rectangles +779.
  - At pn's precision: 19,303 hits (pn 19,424; m5 19,538 and m6 19,662 at their lowest slider, both already under pn's false rate; m8 19,259).
  - OI at 0.25: 1,304 hits, 0.416 false per photo. Training-time val: genus top-1 0.783, clean pool top-1 0.847 (pn reads 0.847 on that pool), scene AP50 0.543, OI AP50 0.277.
  - **The parts do not add up**: m5 and m6 were each about +0.017 AP50 over pn, m8 +0.002, and the combination is −0.002.
- **Methodological gap, run-to-run noise:** every interval in D-051 and D-053 is a photo bootstrap for two fixed checkpoints. It does not cover the training run itself (data order, sampler draws, augmentation), and every arm is a single 3,000-step run. A ±0.015 AP50 spread between identical recipes would explain m9. Seed replicates are queued (`ops/scripts/ab_seed_d053.sh`: pn, m6 and m5 with `--seed 1`; compared pn_s1 against pn, each replicate against pn_s1 and against its seed-0 run). The full retrain waits for them.
  - **pn_s1 against pn (the same recipe, `--seed 1`):** all real val photos AP50 +0.0109 [+0.0075, +0.0155], hits +65 (n.s.), false rectangles −278 [−418, −152], false brackets +166 [+104, +224], under 25% −21 (n.s.). Scenes: AP50 +0.017 [−0.002, +0.037], false rectangles −31 [−61, −1]. OI false −30. Training-time val: genus top-1 0.785 (0.787), scene AP50 0.533 (0.534), OI AP50 0.282 (0.272).
  - **So the run-to-run noise of a 3,000-step arm is about ±0.01–0.015 AP50 on all real val photos, ±300 false rectangles, ±150 brackets and ±0.01 OI AP50**, and the photo bootstrap calls it significant. m5's (+0.016, −318, +139) and m6's (+0.0175, −546, +108) gains over pn have the same shape and size: mostly pn being an unlucky draw. m7's −0.008 and m8's −121 hits are inside it too.
  - Read every D-053 arm-against-arm box delta under ~0.02 AP50 or ~400 false rectangles as unresolved until replicated. What stands: the INT8 export fixes (measured on one model), the size series (−0.04 to −0.10 at 640–720), m1–m4's 2,000 extra whole-frame brackets, finding 6, the OI funnel and the tile pass (one model, many photos), and the presence logit as a gate (within one model at matched cost).
  - **Seed replicates landed (2026-12-02 01:21).** Against pn_s1, all real val photos:
    - m6_s1 (presence head): AP50 −0.001 (n.s.), hits +176 [+95, +259], false rectangles +256 [+130, +382], under 25% +43 [+19, +69], false brackets +150. Scenes level.
    - m5_s1 (candid photos): AP50 +0.000, hits +9 (n.s.), false rectangles +294 [+163, +418]. Scenes level.
    - Each replicate against its seed-0 run: m6 −0.007 AP50 and +524 false rectangles; m5 −0.005 and +334. With pn (+0.011, −278), three identical-recipe pairs spread 0.005–0.011 AP50 and 280–520 false rectangles at a fixed slider.
  - **At a matched false rate** (0.160 Y2t false rectangles per real val photo, interpolated on each arm's slider sweep; `matched1.py`), whole-plant hits:

    | | seed 0 | seed 1 | mean |
    |---|---|---|---|
    | pn | 19,219 | 19,377 | 19,298 |
    | m6 (presence head) | 19,544 | 19,478 | 19,511 (+213) |
    | m5 (candid) | 19,348 | 19,287 | 19,318 (+20) |

    - Identical-recipe pairs differ by +159, −66 and −60 hits, so one run carries about ±75 hits of noise and a two-seed mean difference about ±75 too.
    - Presence head: +325 and +100, mean +213, about 3 noise widths. Candid: +129 and −90, mean +20.
  - **OI at 0.25** (hits; hits under 2% of the frame): pn 1,280 / pn_s1 1,302 (164 / 168); m6 1,289 / m6_s1 1,293 (156 / 166); m5 1,293 / m5_s1 1,307 (150 / 153). No arm moves Open Images; candid is 14 under pn on small plants in both seeds, too small to call.
  - **Verdict:**
    - The presence head replicates: about +200 whole-plant hits (+1.1%) at matched precision on real val photos, in both seeds. Its AP50 gain does not (+0.018 at seed 0, −0.001 at seed 1). It does nothing for Open Images or small plants. With the gate result, it stays in the retrain.
    - Candid photos have no replicated box effect; the seed-0 gain was pn's low draw. They stay in the retrain as varied training data at no measured cost (and the clean split keeps them off val and test).
    - The full retrain (`ops/scripts/full_d053.sh`, the m9 recipe at 2 epochs) started at 01:21. Its single run against D-046 carries the same ±0.01 AP50 run noise.
- **Open Images at 0.25 for the other arms** (pn: 1,280 hits; 10 / 39 / 115 / 329 / 209 / 578 by size; 0.389 false per photo): m5 1,293 (0.375 false), m6 1,289 (0.390). None moves the sizes under 2%.
- **Pool check, first run void:** the gate helper ran the model in train mode after `encounter_eval` (which ends in train mode), so BatchNorm statistics moved and every number after the first line is wrong. The one valid number is pn's pool top-1 on today's pool, 0.863 (the trainer's 0.863). The fixed script runs again after m8.
- **Where Open Images plants are lost** (pn, OI val, 1,906 photos and 4,869 human boxes; ungated). 31% of the OI targets are under 0.5% of the frame (under 32 px at 448). Share of targets with a detection at IoU ≥ 0.5, by stage:

  | Stage | < 0.5% (1,515) | 0.5–1% (420) | 1–2% (481) | 2–10% (1,003) | 10–25% (385) | ≥ 25% (1,065) |
  |---|---|---|---|---|---|---|
  | Any raw detection (top 100 after NMS) | 0.118 | 0.602 | 0.740 | 0.820 | 0.919 | 0.842 |
  | Raw, score ≥ 0.25 | 0.028 | 0.276 | 0.464 | 0.559 | 0.668 | 0.608 |
  | App rule B0 at 0.25 | 0.007 | 0.095 | 0.243 | 0.344 | 0.556 | 0.564 |

  - Under 0.5% there is rarely any candidate: the anchors start at 45 px (the floor of finding 3a).
  - From 0.5% to 10%, the app rule keeps about half of the scored hits. Its caps are a second threshold (secondary boxes need max(slider + 0.15, 0.4)), at most 6 candidates, 4 kept and 3 shown.
  - **Raising the caps** (12 candidates, 6 kept, 6 shown) at 0.25: OI hits 1,280 → 1,405 (+125; 0.5–10%: +111), OI false rectangles 0.39 → 0.55 per photo. Real val photos: hits +49, false rectangles 0.172 → 0.181. Scenes: hits +2, false 0.167 → 0.179. A secondary threshold equal to the slider adds more hits but costs more (real val false 0.28 per photo).
  - **OI's false rectangles are mostly unlabelled plants.** Of 40 random OI false rectangles at 0.25 (contact sheet, by eye), about 25 lie on vegetation OI does not box (trees, shrubs, a palm, a houseplant, dandelions, a hanging basket) or on another extent of a labelled plant. About 6 lie on no plant (a cyclist, a rider, a reindeer, a boy, a speaker stack), and the rest on parts or ambiguous scenes. OI hits at a fixed slider are a sound measure; OI false rectangles overstate the false-alarm cost about threefold, and matched-OI-precision comparisons undervalue any change that shows more boxes. Precision is better read on the real val photos and plant-free frames.
  - Read that way, raised caps are a cheap clutter lever: +10% OI hits for +5% false rectangles on real val photos. Six boxes on screen is a product choice (clutter on the live view), so it is left to the user.
  - Small plants under 0.5% are lost to proposals. From 0.5% to 10% they are lost to their scores against the false positives' and to the caps.
- **A zoomed tile pass at inference finds them** (no retraining; pn, float, CPU; scratch `tile_oi_views.py`, `tile_val.py`, `tile_cond.py`; per-view boxes in `ops/tile_d053/`):
  - Frames as the phone sees them: downscaled to a 640 px long side (the analysis stream is 640 × 480; val photos from their verified high-res copy). Views: the full frame and the four overlapping 0.6 × 0.6 quadrants, each squashed to 448 (1.67× zoom).
  - Merge: tile boxes back in frame coordinates; drop those touching an inner tile edge (cut plants) and those covering 2% of the frame or more (the full frame's job); NMS 0.55 with the full frame's boxes; then the app rule B0 at 0.25 and the gate as today.
  - The CPU full-frame pipeline reproduces the GPU dump (OI 1,274 hits against 1,280).

    | At 0.25 | OI hits | OI < 0.5% / 0.5–1% / 1–2% (1,515 / 420 / 481) | OI false per photo | Scenes false per photo | Other val photos false per photo | Plant-free frames showing a box |
    |---|---|---|---|---|---|---|
    | Full frame (today) | 1,274 | 8 / 34 / 105 | 0.373 | 0.171 | 0.170 | 0.92% |
    | + tiles | 1,359 | 55 / 61 / 125 | 0.407 | 0.226 | 0.211 | 0.94% |
    | + tiles when the full frame's top box covers < 25% | 1,352 | 51 / 58 / 123 | 0.401 | 0.211 | 0.190 | 0.94% |
    | + tiles under 1%, when the top box covers < 10% | 1,314 | 48 / 56 / 91 | 0.386 | 0.185 | 0.176 | 0.93% |

  - Larger OI plants are unchanged; whole-plant hits on val photos are unchanged (their targets hold almost no plants under 2%: the box check rejects most).
  - Keeping tile boxes of any size up to 9% of the frame adds hits at 2–10% (423 against 330) but loses large plants and costs more (OI false 0.51). Suppressing tile boxes inside a confident full-frame box removes hits, not false boxes.
  - **What the extra val false boxes are** (40 random tile-added ones, by eye): mostly a single leaf or a single flower in a close-up, some small seedlings or moss clumps. Hence the close-up condition. On plant-free frames the gate already blocks 98.7% of frames, so tiles cost nothing there.
  - **Phone cost:** the Moto's live frame is 87 ms p50 (model 63 ms, preprocessing 23 ms; device log 2026-11-30) against the user's 200 ms budget. Four tiles every frame do not fit. Full frame plus one tile per frame, round robin (each quadrant every 4th frame, the tracker holding its boxes), is about 175 ms p50. It needs app work (Live.kt: the tile schedule, the box mapping and merge, the close-up condition) and a tuning entry; the Kotlin must match the Python port. Not done: the app is another workstream's, and it is the user's call.

### Where the misses go, per target and per photo (2026-12-02 night)
- **Method** (pn_s1, float, app rule B0 at 0.25; scratch `fate.py`, `photo_outcome.py`, `nohit_kind.py`): for each whole-plant target, the furthest app stage any detection at IoU ≥ 0.5 reaches. Order: gated, no detection in the top 100, ranked below the 6 candidates (split by score), score under the slider, second box under 0.4, contained in a kept box, beyond 4 kept, beyond 3 shown, shown. "Shown" counts any shown box at IoU ≥ 0.5, so it reads ~3% above the one-to-one hit counts.
- **Open Images val (ungated, 4,869 targets):**

  | Stage | < 0.5% | 0.5–1% | 1–2% | 2–10% | 10–25% | ≥ 25% |
  |---|---|---|---|---|---|---|
  | No detection in the top 100 | 1,348 | 175 | 118 | 182 | 27 | 135 |
  | Rank > 6, score < 0.25 | 115 | 109 | 112 | 168 | 50 | 139 |
  | Rank > 6, score ≥ 0.25 | 19 | 39 | 46 | 100 | 15 | 11 |
  | Top 6, score < 0.25 | 15 | 17 | 28 | 78 | 38 | 137 |
  | Second box under 0.4 | 8 | 21 | 23 | 51 | 23 | 29 |
  | Contained, or beyond 4 kept / 3 shown | 1 | 12 | 38 | 80 | 16 | 0 |
  | Shown | 9 | 47 | 116 | 344 | 216 | 614 |

- **Open Images' small plants are mostly crowded plants.** 86% of targets under 0.5% sit in photos with more than 3 targets (median 12 per photo), as do 77% at 0.5–1% and 66% at 1–2%. With 3 boxes shown, a perfect detector could hit at most 3,111 of the 4,869 targets (64%); with 6 shown, 3,870.
  - The 326 crowded photos (2,736 targets) get 384 hits against a 3-box ceiling of 978; only 44 photos reach it. The cap is not what binds first.
  - In the 1,580 uncrowded photos (≤ 3 targets), plants are still lost by size: shown 4 of 216 under 0.5% (168 have no detection), 15 of 96 at 0.5–1%, 51 of 164 at 1–2%, 177 of 413 at 2–10%.
  - The tile pass helps isolated plants too (uncrowded, < 0.5% / 0.5–1% / 1–2% / 2–10%: 5 / 11 / 44 / 174 → 18 / 18 / 61 / 210), not only crowded ones.
- **Real val photos (24,272 Y2t whole-plant targets, 94% of them ≥ 25% of the frame):** lost at the gate 1,377; score under the slider 1,376; second box under 0.4 927; rank > 6 at < 0.25 673; no detection 278; contained 40; the kept and shown caps 90; shown 19,496.
  - Per photo (23,773 with a whole-plant target): a hit 81.7%, boxes but none on a whole plant 11.4%, gated 5.5%, nothing drawn 1.3%. By the largest plant: 2–10% of the frame (359 photos) 43% hit, 36% boxes elsewhere, 18% gated; 10–25% (999) 64%, 27%, 7%.
  - **What the app draws instead**, real photos whose largest plant covers 2–25% (403 photos with boxes and no hit): the best box is a "fills the frame" bracket on 138 (34%), a part target on 79, an unlabelled spot on 78, a box 1–4× too big on 58, a sub-extent on 36. Scenes: a bracket on 22 of 44. For plants ≥ 25%, 87% of the drawn boxes are sub-extents of the plant (a branch, a cluster): extent disagreement with OWLv2, mostly harmless to the user.
  - So on wide real photos the leading miss is the whole-frame prior: 69% of val photos have a plant filling ≥ 80% of the frame, and the model fires the bracket when the plant is small.
- **A bracket-aware second-box threshold is not the fix** (`rule_brk.py`, d051 pn): letting boxes after a bracket need only the slider adds 27 hits at 0.25 but raises false rectangles 0.172 → 0.214 per photo; at matched precision it is worse (19,049 hits at 0.181 against B0's 19,424 at 0.172). Closed.
- **Training sizes:** whole-plant train boxes under 2% of the frame are 12% of `boxes_v3t` and 53% of the Open Images boxes. Composites never go below 2.25% (15% of the side). The real-photo stream never zooms out while composites are on (finding 7); the Open Images stream only zooms in (RandomResizedCrop 0.4–1.0).
- **New option, `--real-zoom-out P`** (off by default; `tests/test_real_zoom.py`; full suite 171 passed): with probability P a real-photo stream sample is shrunk by s ~ U(1, `--real-zoom-side`, default 3) and feathered onto a plant-free frame (`--real-zoom-fill`), so the anchors around it are true negatives when mined. A contact sheet of 12 samples shows the boxes following the shrunken photo; the inset's edges stay visible, as in the composites.
- **Queued** (`ops/scripts/ab_small_d053.sh`, starts after the full retrain's '[full] done', about 1 h 25 min per arm), two seeds each on the pn recipe so an effect can be told from run noise: at = pn + `--assign atss`; zo = pn + `--real-zoom-out 0.3`; at_s1 and zo_s1 with `--seed 1`. at and zo are compared against pn, the replicates against pn_s1 (`results/tables/box_small_*_d053.csv`). Nothing is exported.
- **The gate fails by plant type** (real val, Y2t targets lost at the gate): grass 467 of 2,874 (16%), moss 113 of 554 (20%), trees 422 of 3,687 (11%), against shrubs 3%, ferns 1% and "a plant" 2%. The top-5 genus mass is low where genera look alike.
  - m6's presence logit does not fix that at today's cost (grass 0.88 against top-5 0.90, trees 0.90 against 0.91, moss 0.91 against 0.86 of photos passing). It does at 2% cost (0.98, 0.99, 0.96). The next finding explains why the matched cost was the wrong reference.

### The plant-free yardstick holds plants (2026-12-02 night)
- **Every "plant-free cost" in D-044 to D-053 is measured on the v1 val frames** (`manifests/negatives.parquet`, 8,483: 5,404 COCO and 3,079 Open Images). COCO frames were chosen on COCO-stuff segmentation (no tree, grass, bush or flower pixels). Open Images frames were chosen on a human-verified negative "Plant" image label.
- The negatives v2 OWL screen (`owl_cut` 0.15) scored every Open Images frame but dropped only the new ones. **Half of the v1 Open Images frames score at or above the cut** (1,531 of 3,079 in val; 12,126 of 23,967 in train).
- **The frames where the gate fails are those.** d051 pn shows a box (gate and top box ≥ 0.25) on 70 val frames (0.83%): all 70 are Open Images, none COCO; 47 have OWL ≥ 0.30. By eye (contact sheet in the scratchpad), about 47 show real plants or leaves (palms, grass, foliage under an insect, a cycad, succulents, a maple leaf on pavement), about 8 are borderline (fruit, bark, an aquarium) and about 15 are plant-free (a chandelier, a toy, food, a honeycomb, an insect on paper).
- **On the 6,952 clean val frames** (COCO, plus Open Images under the cut), today's gate costs 0.20% (pn) and 0.14% (m6), not 0.83% and 0.73%. Shows a box = gate and top box ≥ 0.25 (`presence_feats.py` sets: all 1,906 OI photos, 5,563 real val photos, by the largest plant):

  | Gate (arm) | Clean plant-free | OI all | OI < 2% | OI 2–10% | Real < 10% | Real all |
  |---|---|---|---|---|---|---|
  | top-5 ≥ 0.5233, today (pn) | 0.20% | 0.322 | 0.058 | 0.076 | 0.797 | 0.953 |
  | top-5 ≥ 0.188 (pn) | 0.49% | 0.460 | 0.200 | 0.195 | 0.938 | 0.980 |
  | top-5 ≥ 0.026 (pn) | 0.99% | 0.696 | 0.484 | 0.626 | 0.953 | 0.980 |
  | top-5 ≥ 0.5233, today (m6) | 0.14% | 0.334 | 0.091 | 0.084 | 0.797 | 0.952 |
  | presence logit ≥ 4.24 (m6) | 0.14% | 0.530 | 0.324 | 0.428 | 0.906 | 0.958 |
  | top-5 ≥ 0.198 (m6) | 0.49% | 0.540 | 0.316 | 0.336 | 0.922 | 0.978 |
  | presence logit ≥ 3.02 (m6) | 0.49% | 0.657 | 0.491 | 0.569 | 0.938 | 0.978 |

  - **Lowering `presence_boxes` from 0.5233 to about 0.19 costs about 0.5% of truly plant-free frames** and shows boxes on 46% of Open Images photos (32% today), 20% of those with plants under 2% (6%), and 94% of real photos whose plants are under 10% (80%). It is a bundle tuning value: no retrain and no app code. On the user's walk frames, top-5 ≥ 0.161 showed 57 of 64 plant frames and 0 of 79 no-plant frames (finding 1).
  - With the presence logit (the retrain carries it; export and app work needed) the same 0.5% shows 66% of Open Images photos and 49% of those under 2%.
  - The threshold is the user's call, and the warning gate (`presence_warn`) is a safety trade left alone here.
- **Training data fixed:** the cut now applies to the v1 Open Images frames too. `manifests/negatives_v2.parquet`: 15,099 of them become `plant_suspect` (12,126 train), leaving 290,064 plant-free train frames (14.15% of training images, 10.50% of samples). Backups and the decision are in `ops/negv2/` (`*.bak-1202`, `rule.json` `owl_cut_v1`).
  - The full retrain had run 25 minutes (about 1,700 of 33,194 steps) on the old manifest. It was stopped by PID and restarted at 01:41 on the fixed one; the stopped log is `train-mnv4_live_d053_full.stopped-0150.log`.
  - The v1 manifest, which the yardsticks and the pn-recipe arms read, is unchanged, so earlier numbers stay comparable. From now on, read plant-free costs on the clean subset as well: the v1 val paths whose v2 kind is `plant_free`.

### Two app-side losses, measured (2026-12-02 night; d046 float on CPU; the app is another workstream's, so nothing changed there)
- **A landscape hold turns the scene sideways** (finding 7's suspicion, confirmed in code). The app is portrait-locked (`AndroidManifest.xml`) and turns frames by the sensor's `rotationDegrees` only (`AppViewModel.kt:818`), which a portrait-locked display never changes. Open Images val, 640 px long side, app rule B0 at 0.25 (scratch `rot_oi.py`, `rot_score.py`):

  | Frame | Hits, no gate | < 0.5% / 0.5–1% / 1–2% / 2–10% / 10–25% / ≥ 25% | False per photo | Gate pass | Hits under today's gate |
  |---|---|---|---|---|---|
  | upright | 1,238 | 6 / 31 / 94 / 315 / 209 / 583 | 0.366 | 0.328 | 494 |
  | turned 90° | 875 | 1 / 10 / 35 / 146 / 138 / 545 | 0.249 | 0.308 | 444 |

  - Sideways, plants under 10% of the frame drop from 446 to 192 (−57%); plants over 25% lose 7%. Turning frames by the device's physical orientation (an `OrientationEventListener` setting the analysis use case's target rotation) would fix it. How often the user holds the phone sideways is unknown.
- **The box tracker hides small plants while the camera moves** (`Live.kt` BoxTracker: IoU ≥ 0.3 against the EMA box, 2 hits to show, 2 misses to drop, 4 tracks, 3 shown; walk mode runs at `walk_fps` 4, about 268 ms per frame in the user's logs).
  - Simulation (scratch `tracker_sim.py`, `tracker_eval.py`): 400 Open Images val photos holding a plant under 4% of the photo, viewed through a window of 0.6 × the photo that pans right by 1–10% of its width per frame for 6 frames, with a small vertical shake; d046 float, B0 at 0.25; a Python port of the tracker replayed on the organized boxes. Retention = frames a target is shown / frames an organized box hits it (frames 1–5):

    | Pan per frame (per second at 4 fps) | < 1% of the frame | 1–2% | 2–10% | 10–25% | ≥ 25% | Shown boxes per frame |
    |---|---|---|---|---|---|---|
    | 1% (4%/s) | 0.62 | 0.58 | 0.95 | 1.13 | 1.00 | 1.25 |
    | 2.5% (9%/s) | 0.41 | 0.53 | 0.87 | 0.89 | 0.88 | 1.23 |
    | 5% (19%/s) | 0.09 | 0.26 | 0.66 | 0.98 | 0.84 | 1.22 |
    | 10% (37%/s) | 0.10 | 0.07 | 0.34 | 0.63 | 0.78 | 1.10 |

    Retention can exceed 1: a confirmed box coasts on, or its EMA box hits, in frames where organize kept none.
  - **Not the cause:** the match rule (IoU 0.1, matching the last raw box instead of the EMA box, a centre-distance match within half the box side), more track slots (8) and shorter coasting (1 miss) each move small-plant retention by a few points at most.
  - **The cause is the two-hit confirmation on flickering small detections.** A small plant's box comes and goes between frames, and by the time it returns the camera has moved more than its own width, so it starts a new track instead of confirming the old one. Showing a box on its first frame (`confirm 1`) keeps 0.65–0.78 of the small-plant frames at every speed, but draws 13% (slow pan) to 50% (fast pan) more boxes per frame, the flicker the tracker exists to stop.
  - In the user's walks, 150 frames passed the gate with a box at 0.25 or more and 103 showed one. 19 of the 47 losses are the confirmation rule's first frames; no shown box was under 10% of the frame.
  - Options, all the user's: a confirmation rule by size or score (show a small box at once when its score is high); motion compensation (shift tracks by the frame's median box motion or the gyroscope) before matching; a higher `walk_fps` if the battery allows (8 fps halves the motion per frame). Steadier small-plant scores from the model would help every option.

### Two suspects checked and cleared, and the anchor floor measured (2026-12-02 night, CPU)
- **The camera's YUV→RGB range is right.** Finding 7 suspected CameraX converts the full-range (JFIF) camera YUV with limited-range BT.601 constants, which would stretch contrast and clip shadows and highlights. The app's analyzer asks for `OUTPUT_IMAGE_FORMAT_RGBA_8888` (`LiveScreen.kt:144`), which CameraX converts in `libimage_processing_util_jni.so` (libyuv `Android420ToABGR`). The arm64 copy in the app's own release build holds exactly one constant table: UV coefficients 90 / 113 / 46 / 22 and Y gain 16,320. Those are libyuv's full-range JPEG constants. The limited-range table (Y gain 18,997) is absent from both the arm64 and x86_64 copies. Not a cause.
- **The app squashes the frame to 448 as training does** (`Detections.kt`: boxes in squashed model-input pixels; `Preprocess.detectorInput`). Not a cause.
- **Lowering the 45 px anchor floor is not the small-plant lever; a stride-8 level would be** (scratch `anchor_ceiling.py`, `anchor_ceiling2.py`, `anchor_ceiling3.py`). Open Images val, 4,869 targets. The table gives the share with any anchor at IoU ≥ 0.5, which is the most an IoU-matched anchor can ever learn:

  | Anchors | Count | < 0.2% (949) | 0.2–0.5% (566) | 0.5–1% (420) | 1–2% (481) | 2–10% (1,003) | ≥ 10% (1,450) |
  |---|---|---|---|---|---|---|---|
  | Today: 6 levels, `min_ratio` 0.1 | 6,300 | 0.00 | 0.00 | 0.91 | 0.91 | 0.82 | 0.99 |
  | `min_ratio` 0.05 (the 6 levels' scales move) | 6,300 | 0.10 | 0.49 | 0.44 | 0.65 | 0.81 | 0.99 |
  | + a stride-8 level (56 × 56) at 0.05, ratios 1 and 2 | 18,844 | 0.21 | 0.89 | 0.94 | 0.91 | 0.82 | 0.99 |
  | + a stride-8 level at 0.04 | 18,844 | 0.38 | 0.76 | 0.94 | 0.91 | 0.82 | 0.99 |

  - Moving the floor to 0.05 on today's stride-16 grid trades the 0.5–2% band (901 targets: 0.91 → 0.44–0.65) for the 0.2–0.5% band (566: 0 → 0.49). A 22 px anchor on a 16 px grid is rarely centred on a plant that size. Not worth an arm.
  - A stride-8 level adds anchors without moving the others, so only the tiny bins change. The 566 plants at 0.2–0.5% of the frame (20–32 px at 448) go from no anchor at IoU 0.5 to 89%.
  - **Its cost:**
    - The app's objectness needs every location's genus logits (1,398 genera), so a full stride-8 head adds about 1.2 GMACs (the genus 1 × 1 on 3,136 locations). The cheap form takes the genus evidence from the stride-16 map, upsampled ×2, and adds only a background logit and box regression at stride 8 on MNv4's 80-channel features (about 10M MACs). The app decodes against the sidecar's anchors, so 18,844 anchors need no app change beyond the top-k cost.
    - Training materialises `cls_logits` as a float32 (batch, anchors, 1 + genera) tensor: 1.1 GB per step at batch 32 today, 3.4 GB with the stride-8 anchors, before log-softmax and gradients. The GPU already sits near 24 GiB. It needs `ssd_loss_batched` to compute the per-anchor cross-entropy from the background logit, the location's log-sum-exp over genera and the target genus's logit, without the full tensor. Its tests must show the same losses and gradients. That rewrite would also cut today's memory.
    - Append the level last, with its own anchor generator concatenated after today's six. Then every existing module index, d046's weights and the whole-frame head's `feats[1]` stay as they are.
  - **Its likely upside is small.** The zoomed tile pass (above) is a proxy: 1.67× zoom took Open Images hits under 0.5% from 8 to 55 of 1,515. Most of these plants are in crowded photos where the 3-box cap binds anyway, and no box shown in the user's walks was under 10% of the frame. The larger, cheaper levers for small plants stay app-side: the gate, the caps, the tracker's confirmation and the orientation.
  - Not built. It is a design change with an export and a new sidecar, so it needs the user's go-ahead after the ATSS and zoom-out arms report.

### The full retrain: `mnv4_live_d053_full` (2026-12-02 morning)
- **Recipe:** m9 at full length, from d046 best, 2 epochs (33,194 steps, 01:41–07:00; `ops/scripts/full_d053.sh`). That is pn (part negatives 0.3), trunk slices out (`boxes_v3t` and thin-slice ignore), `--candid`, `--presence-head 1.0`, negatives v2 with the OWL cut on the v1 Open Images frames too, and `--clean-split`. True negatives are 14.15% of images and 10.50% of samples. Analyses on `final.pt` (float, CPU): `results/tables/box_full_d053_vs_d046_{val,test}.csv` and scratch `post_full.sh`, `secondary_sweep.py`, `walk_models.py`, `clean_cost.py`.
- **Training val, final against step 0** (d046 on the same sets): whole-frame genus top-1 0.7950 against 0.7971; encounter top-1 0.8753 against 0.8675; pool top-1 0.8659 against 0.8579; composite AP50 0.959 against 0.959; scene AP50 0.544 against 0.562; Open Images AP50 0.285 against 0.267; raw plant-free box rate 0.123 against 0.087. The run dipped early and recovered, as D-046's own run did; the box rate peaked at 0.154 (step 4,000) and was still falling at the end.
- **Against d046, app rule B0 at today's slider 0.25** (paired, 95% intervals):

  | | Real val, all (Y2t) | Real test (Y2t) | Open Images val | Open Images test |
  |---|---|---|---|---|
  | Whole-plant hits | +244 [+154, +323] | +43 [+11, +72] | +138 [+105, +170] | +135 [+103, +167] |
  | False rectangles per photo | 0.270 → 0.159 | 0.266 → 0.140 | 0.381 → 0.439 | 0.343 → 0.403 |
  | App-rule AP50 | +0.125 | +0.131 | +0.017 | +0.011 |
  | Hits under 25% of the frame | −54 [−80, −28] | −8 [−17, +0] | | |
  | Hits under 10% | −18 [−35, −4] | +0 [−4, +4] | | |

  - It is far more conservative on real photos, where it draws 41% fewer false rectangles. Its losses at 0.25 are targets that now score under the slider: 1,138 → 1,567 of 24,272. Fewer are lost to the gate (1,257 → 1,170) and to the second-box threshold (1,096 → 919). `fate.py`.
  - The slider cannot buy the small plants back. Both models move little between 0.20 and 0.25, because every box after the first needs max(slider + 0.15, 0.4) and the 0.4 floor binds at both.
- **At a matched false rate it beats d046 and every 3,000-step arm on every count** (0.160 Y2t false rectangles per real val photo, interpolated on each slider sweep; `matched1.py`):

  | Model | Slider at 0.160 | Whole-plant hits | < 25% | < 10% |
  |---|---|---|---|---|
  | d046 | 0.461 | 17,219 | 823 | 180 |
  | pn / pn_s1 | 0.275 / 0.264 | 19,219 / 19,377 | 863 / 852 | 202 / 200 |
  | m6 / m6_s1 (presence head) | 0.254 / 0.273 | 19,544 / 19,478 | 872 / 888 | 196 / 207 |
  | m9 (this recipe at 3,000 steps) | 0.285 | 19,094 | 873 | 194 |
  | **full** | 0.216 | **19,706** | **888** | **205** |

  At 0.12 false rectangles per photo the order is the same: full 18,873 hits; m6 18,734; pn_s1 18,547; m9 18,152. The full-length run gains about 600 hits over its own recipe at 3,000 steps; run-to-run noise is about ±75.
  - **Open Images at a matched false rate** (`oi_size_sweep.py`): +60 to +75 hits, mostly plants of 2–10% and ≥ 25% of the frame. Under 1% is unchanged (8 and 43 hits against 7 and 34 at 0.25).
  - **Per photo at 0.25** (`photo_outcome.py`): Open Images photos with a hit 55.0% → 60.2%, with nothing drawn 17.9% → 10.9%; real val 81.2% → 82.3%; scenes 80.1% → 81.4%. Real photos whose largest plant covers 2–25% lose 1–3 points at 0.25 (the conservative scorer).
- **A looser second-box rule spends the precision it gained** (bundle tuning `secondary_floor`, `secondary_offset`; no retrain, no app code; slider 0.25; `secondary_sweep.py`):

  | Model, second boxes need | Real false per photo | Real hits | < 25% | < 10% | OI hits | OI 0.5–10% | OI false per photo |
  |---|---|---|---|---|---|---|---|
  | d046, max(s + 0.15, 0.4) (today) | 0.270 | 19,385 | 938 | 223 | 1,254 | 459 | 0.385 |
  | full, max(s + 0.15, 0.4) | 0.158 | 19,629 | 884 | 205 | 1,392 | 505 | 0.442 |
  | full, max(s + 0.05, 0.3) | 0.215 | 20,114 | 924 | 222 | 1,461 | 542 | 0.543 |
  | full, the slider (floor 0.25) | 0.258 | 20,424 | 944 | 229 | 1,496 | 556 | 0.616 |

  - With the slider as the only threshold, the full model draws fewer false rectangles on real photos than d046 does today and hits more plants in every size band: +1,039 whole plants, +242 Open Images plants (+19%), +97 Open Images plants of 0.5–10%. The price is Open Images false rectangles (0.385 → 0.616 per photo). Most of those lie on vegetation Open Images leaves unboxed: of 40 random Open Images false rectangles checked by eye on 2026-12-01, about 25 lay on unboxed plants and about 6 on no plant.
  - Applied to d046, the same loosening costs more: floor 0.25 takes its real false rate from 0.270 to 0.414.
- **The user's walk frames** (local only; float; 77 frames with a plant, 79 without, as labelled in finding 1; `walk_models.py` reproduces d046's numbers there):

  | Model | Plant frames with a box ≥ 0.25 | Shown, today's gate | Shown, top-5 ≥ 0.19 | No-plant frames shown, any of these |
  |---|---|---|---|---|
  | d046 | 64 | 40 | 55 | 0 |
  | full | 67 | 40 | 57 | 0 |

  - The full model's presence logit: median +8.2 on the plant frames and −4.1 on the no-plant frames. At 5.02 (the cut that matches today's plant-free cost, below) it shows 58 of the 67 plant frames with a box, and 1 "no-plant" frame. On inspection that frame holds plants, and it was taken with the phone sideways: it was mislabelled in finding 1's by-eye pass. Corrected, the walk counts are 78 plant frames and 78 without; no frame without a plant shows a box under any gate here.
- **The gate at a matched plant-free cost** (6,952 clean plant-free val frames; shows a box = gate passes and top box ≥ 0.25; `presence_feats.py` sets, `clean_cost.py`):

  | Gate (model) | Clean plant-free | OI all | OI < 2% | OI 2–10% | Real < 10% | Real all |
  |---|---|---|---|---|---|---|
  | top-5 ≥ 0.5233, today (d046) | 0.17% | 0.313 | 0.044 | 0.054 | 0.844 | 0.964 |
  | top-5 ≥ 0.5233, today (full) | 0.16% | 0.332 | 0.058 | 0.060 | 0.812 | 0.959 |
  | presence logit ≥ 5.02 (full) | 0.16% | 0.665 | 0.462 | 0.585 | 0.938 | 0.981 |
  | top-5 ≥ 0.103 (d046) | 0.49% | 0.505 | 0.236 | 0.263 | 0.969 | 0.991 |
  | top-5 ≥ 0.183 (full) | 0.49% | 0.531 | 0.222 | 0.268 | 0.922 | 0.982 |
  | presence logit ≥ 3.37 (full) | 0.49% | 0.758 | 0.578 | 0.686 | 0.953 | 0.982 |

  - Today's gate costs the same on both models. At that cost the full model's presence logit doubles the Open Images photos that show a box (0.33 → 0.67) and lifts those whose plants are under 2% from 6% to 46%. Its raw plant-free box rate is higher than d046's (above), but the gate absorbs it.
  - The presence logit is stronger here than on m6 (0.527 at 0.14%), the same head at 3,000 steps.
  - Real < 10% at today's gate is lower for the full model (0.812 against 0.844) because fewer of its boxes reach 0.25, the same conservatism as above.
- **Verdict: the full retrain is better than d046 and is the ship candidate.** At matched precision it wins every count, small plants included, and its presence logit is the best gate measured. Nothing is exported or published. Shipping it needs, all the user's:
  1. An INT8 export with the D-053 export fixes (boxes range over all levels, objectness shift), checked against float as before. Export `final.pt`: the run's `best.pt` is step 0, a copy of d046 (next bullet).
  2. A slider and second-box choice. At today's tuning it draws 41% fewer false rectangles on real photos and 6% fewer small-plant hits (under 25%). With second boxes needing only the slider (floor 0.25, offset 0) it beats today's d046 on real false rectangles and on every hit count.
  3. The gate. Today's top-5 gate works unchanged. The presence logit at 5.02 needs the export to emit it and the app to read it (`presence_boxes` on a new output).
  4. Re-fitting `presence_warn` and `presence_boxes` (`presence_gate.py`). The warning gate is a safety trade and stays the user's.
- **The checkpoint selection key picked the init.** `results/tables/detector_live.csv` records `best_step` 0 for this run. The d046 preset's key is pool top-1 + 0.25 × the mean of composite, scene and Open Images AP50 − 0.25 × the raw plant-free box rate. That gives 0.9851 at step 0 against 0.9841 at the end: pool +0.008 and the box term even, but the raw box rate (0.087 → 0.123) costs 0.009. That rate is measured before the gate, which absorbs it (above), and the AP50 terms ignore the app's rule and the matched-precision view where the model wins. For a run from a shipped model, read `final.pt` and the app-level yardsticks, not `best.pt`.
  - A better key would measure plant-free frames that show a box (the gate included) and use a matched-precision hit count. It is not changed here, so that running arms stay comparable.

### ATSS and real-photo zoom-out: two seeds each (2026-12-02 morning)
- **Arms** (`ops/scripts/ab_small_d053.sh`; the pn recipe, from d046, 3,000 steps; compared with pn and pn_s1 on the same seed): `at` = `--assign atss`; `zo` = `--real-zoom-out 0.3` (the real-photo stream zooms out onto plant-free frames, s ~ U(1, 3)); `at_s1` and `zo_s1` repeat them with `--seed 1`. Tables `results/tables/box_small_{at,zo,at_s1,zo_s1}_vs_{pn,pn_s1}_d053.csv`; scratch `matched1.py`, `oi_size_sweep.py`, `fate.py`, `caps_sweep.py`.
- **Training val:** OI AP50 0.285 and 0.292 for ATSS against 0.272 and 0.282 for pn and pn_s1; zoom-out 0.273 and 0.274. Scene AP50: ATSS 0.522 and 0.525, zoom-out 0.552 and 0.543, pn 0.534 and 0.533. Raw plant-free box rate: ATSS 0.109 and 0.113, pn 0.097 and 0.101.
- **At a matched false rate** (0.160 Y2t false rectangles per real val photo; Open Images at 0.39 false rectangles per photo, by share of the frame):

  | Model | Real whole-plant hits | < 25% | < 10% | OI hits | OI < 0.5% | 0.5–1% | 1–2% | 2–10% | ≥ 25% |
  |---|---|---|---|---|---|---|---|---|---|
  | pn / pn_s1 | 19,219 / 19,377 | 863 / 852 | 202 / 200 | 1,282 / 1,320 | 10 / 10 | 39 / 45 | 115 / 115 | 329 / 329 | 579 / 609 |
  | ATSS (at / at_s1) | 18,919 / 19,236 | 834 / 844 | 193 / 203 | 1,308 / 1,322 | **34 / 30** | 45 / 50 | 122 / 117 | 339 / 328 | 563 / 584 |
  | zoom-out (zo / zo_s1) | 18,644 / 18,897 | 853 / 866 | 199 / 203 | 1,267 / 1,304 | 9 / 9 | 35 / 35 | 105 / 107 | 330 / 333 | 574 / 606 |
  | full (for scale) | 19,706 | 888 | 205 | 1,339 | 6 | 37 | 98 | 345 | 636 |

- **Zoom-out is a loss on both seeds.** At matched precision it loses 480–575 real whole-plant hits, almost all on plants that fill the frame (at 0.25, ≥ 80% of the frame −251 and −394). It draws 118–271 fewer false "fills the frame" brackets, and leaves small plants and Open Images where they were. Dropped.
- **ATSS triples the tiniest Open Images plants on both seeds** (under 0.5% of the frame: 8–10 → 30–34 hits at a matched false rate; at 0.25, +63 and +49 Open Images hits, both intervals above zero). It loses 141–300 real whole-plant hits at matched precision, and more plants ≥ 25% of the frame get no box near them at all (real val 266 and 212 against 170 for pn_s1; Open Images 195 and 182 against 135). `fate.py`.
- **Why, counted on the 448 px anchor set** (`atss_count.py`; random square and 2:1 boxes):

  | Box side (share of frame) | IoU ≥ 0.5 positives | ATSS positives | Lowest ATSS positive IoU |
  |---|---|---|---|
  | 20–30 px (0.2–0.45%) | 1 (the forced best anchor) | 6–7 | 0.16–0.28 |
  | 45–64 px (1–2%) | 3–5 | 7.5–9 | 0.33–0.37 |
  | 90 px (4%) | 7–8 | 8 | 0.36–0.38 |
  | 128–256 px (8–33%) | 11–14 | 6.5–10.7 | 0.45–0.54 |

  ATSS gives a plant under the 45 px anchor floor six or seven positives instead of one. That is the Open Images gain. It halves the positives of plants over about 8% of the frame, which explains the large-plant losses. It also swaps about half of a 45–90 px plant's IoU ≥ 0.5 anchors for IoU ~0.35 ones.
- **The app's caps hide part of the gain.** ATSS's extra small boxes score ≥ 0.25 but rank past the 6-candidate cap: under 2% of the frame, "rank > 6, score ≥ 0.25" holds 236 Open Images targets for at against 104 for pn_s1, and the kept and shown caps take more. With 12 candidates, 6 kept and 6 shown, ATSS reaches 56 and 49 hits under 0.5% at 0.25, against 11 and 12 for pn, at a higher Open Images false rate (0.62–0.66 against 0.52–0.55). Real hits barely move. `caps_sweep.py`.
- **Crowded photos lose plants mostly because their plants are small** (full and d046 dumps, B0 at 0.25; scratch `clutter.py`, `clutter_fate.py`, `clutter_real.py`, `clutter_real2.py`, `nms_sweep.py`, `multi_sheet.py`):
  - **Open Images:** per-target recall falls from 0.58 with one plant in the photo to 0.10 with 6 or more, and 2,133 of 4,869 targets sit in photos with 6+. But 78% of those are under 2% of the frame, and 73% of these have no box at IoU ≥ 0.5 anywhere in the top 100. Within a size band, crowded and sparse photos do about the same: for plants of 2–10% of the frame, a box ≥ 0.25 ranks in the top 6 for 50% (1 plant), 58% (2–3), 53% (4–5) and 41% (6+). The 6+ photos lose more of that band to the 6-candidate cap (17% rank past 6 with a score ≥ 0.25).
  - **Raising the app's caps barely helps:** 12 candidates, 6 kept and 6 shown take the 6+ photos from 0.100 to 0.131 recall for full, at 0.44 → 0.63 Open Images false rectangles per photo.
  - **NMS is not the cause.** Sweeping the app's NMS IoU from 0.55 to 0.30 on the pre-NMS top-300 leaves multi-plant recall on real val at 0.40–0.39. Lost multi-plant targets have no other target at IoU > 0.55, and 88% have a box at IoU ≥ 0.5 in the top 100; that box mostly scores under 0.25.
  - **Real val shows a crowding penalty Open Images does not.** At the same size, a plant with one other plant in the photo is shown far less often than a lone one (10–25% of the frame 0.35 against 0.66; 25–80% 0.61 against 0.86). Of 16 such lost second plants checked by eye, about half are sound labels: small, cut off at the edge, in the background or out of focus. The other half are OWLv2 label noise: a grass or moss region, a part of the first plant, a wall corner. With human labels, Open Images plants in photos of 2–3 do about as well as lone ones of the same size (a box ≥ 0.25 in the top 6: 58% against 50% at 2–10% of the frame, 65% against 70% at ≥ 10%). So the penalty is half yardstick and half a real bias against secondary subjects, and it touches 3.7% of real whole-plant targets (904 of 24,272).
  - So for clutter the lever is the same as for distance: boxes on plants under 2% of the frame. That is what `atss_small` (next) and a stride-8 level go after.
- **`--assign atss_small` (2026-12-02 midday; `ops/scripts/ab_atss_small_d053.sh`, arms `as` and `as_s1`).** Every plant keeps its IoU ≥ 0.5 positives, and plants under `--atss-max-px` 64 (2% of the frame) also get their ATSS positives. Large plants train exactly as today (`tests/test_mine_protect.py`). Tables `results/tables/box_small_{as,as_s1}_vs_{pn,pn_s1}_d053.csv`.
  - **At a matched false rate** (as above): real whole-plant hits 18,856 / 19,104 against 19,219 / 19,377 for pn / pn_s1 (−363 and −273; ATSS −300 and −141). Open Images under 2% of the frame 205 / 212 against 164 / 170 (under 0.5%: 33 / 36 against 10 / 10), about ATSS's gain; Open Images ≥ 25% of the frame 566 / 579 against 579 / 609.
  - **At the default slider** the real hits rise (+210 and +282; under 10% of the frame +373 and +418) but so do the false rectangles (+0.042 and +0.037 per real photo), so the gain does not survive matching.
  - **Keeping the large plants' positives did not remove the cost, so their positives were not the cause.** On real val at the same slider (seed 1, `lost_large.py`, `small_false.py`), every size of false box stays level except those under 2% of the frame, which double (883 → 1,774). 60% of these sit inside a labelled whole plant. By eye (24 drawn), nearly all are single flowers, single leaves, flower heads or fallen dead leaves. Plants that fill the frame lose the top spot to them: of 287 frame-filling plants pn_s1 shows and as_s1 does not, 183 have a box inside the plant ranked above their own, so the whole-plant box needs the secondary threshold.
  - **Why: what training calls a plant at that size.** Training keeps every OWLv2 box as a genus positive, part prompts included, unless it sits 90% inside a larger kept box (`drop_nested`). After `drop_nested`, the 24,722 train boxes under 2% of the photo are 14.0k "a wildflower" (mostly single flower heads, D-051 review), 7.3k "a leaf", 1.9k "a fruit", 0.7k "a flower" and 0.2k "a tree trunk". Only 629 (2.5%) carry a whole-plant prompt (tree, moss, fern, shrub, plant, vine). ATSS multiplies these boxes' positives by six to seven. The Open Images stream's boxes are human whole plants. Composites rarely go under 64 px (cut-outs at 15–50% of the frame's side).
- **Next arm, running: `--assign atss_oi`** (`ops/scripts/ab_atss_oi_d053.sh`, arms `ao` and `ao_s1`): `atss_small` for the class-agnostic boxes only (label −1, the Open Images stream). OWLv2 boxes keep today's IoU ≥ 0.5 rule.
- **Flaw: training teaches plant parts as plants, and the real-scene stream does so most.**
  - **Training labels.** After `drop_nested`, 188,751 of the 314,973 non-fallback train boxes (60%) carry a part or wildflower prompt. Under 25% of the photo, 101k of 112k do (90%). 144k of the 267k boxed train photos have no whole-plant box at all. Every one of these trains as a genus positive.
  - **What the model gets wrong.** On real val (pn_s1, B0 at 0.25), 70% of the Y2t false boxes sit at least 80% inside a labelled whole plant, at every size: under 2% of the frame 559 of 883, 2–10% 2,348 of 3,379, 10–25% 1,941 of 2,500, ≥ 25% 1,345 of 1,968 (scratch `false_parts.py`). D-051 and the tile check found the same by eye: single leaves and flowers.
  - **Where the small ones enter** (1,500 sampled training views per stream, `part_views.py`). The real-photo stream's crops zoom in, so 1,261 of its 1,295 targets cover ≥ 25% of the view and only 15 are under 10%. The real-scene stream (D-046, 0.15 of boxed samples, zoomed out) has 1,230 targets under 10% of the view, and 1,167 of them (95%) are part or wildflower boxes. The stream meant to teach distant plants mostly teaches single flowers and leaves.
  - **The yardstick and the other streams disagree with training.** Y2t ignores part and wildflower targets, D-051 part negatives mine parts inside whole plants as background, and the Open Images stream makes bloom boxes ignore regions.
- **Queued: `--part-ignore-below 0.10`** (`ops/scripts/ab_part_ignore_d053.sh`, arms `pi` and `pi_s1`). On the real-photo and real-scene streams, a part or wildflower box covering under 10% of the training view becomes an ignore region, neither positive nor negative. A scene view left with no target mines no negatives, so its unboxed flowers are not taught as background either. 637 of the 1,500 sampled scene views would have no target left. Off by default, and sampling is unchanged bit for bit (`tests/test_part_negatives.py`). Candid photos get the same flags from their own prompts (`candid_items`, tested).
- **Composites paste parts too.** The composite stream (0.25 of boxed samples) cuts out each source photo's first box. For 55% of the 265,685 sources that box carries a part or wildflower prompt, and it is pasted as a plant at 15–50% of the frame's side. The median part cut-out covers 35% of its photo; the median whole-plant one covers 98%. Only 2,497 of these photos also hold a whole-plant box.
- **The training-val box metrics share the flaw.** `composite_ap50` scores val composites made by the same cut-out rule, and `scene_ap50` scores the val scene slice's OWLv2 boxes after `drop_nested`; both count part boxes as targets. The d046 preset's selection key is pool top-1 + 0.25 × the mean of composite, scene and Open Images AP50 − 0.25 × the plant-free box rate. So arms that stop boxing parts will look worse there, and are judged on Y2t and Open Images at a matched false rate instead.
- **Queued: `--comp-whole-only`** (`ops/scripts/ab_comp_whole_d053.sh`, arms `cw` and `cw_s1`). Composites cut out a photo's first box without a part or ambiguous prompt and skip photos with only part boxes (`whole_cutouts`, tested). Candid photos are flagged the same way.
- **Queue mishap (2026-12-02 12:58).** The `pi` and `cw` scripts gated on log text that their own "queued" lines contained, so both started together when the GPU went idle between `ao` and `ao_s1`. `cw` was stopped by PID after 3 minutes, and `pi` was left to finish; sharing the GPU only slows a run. One sequential chain (`ops/scripts/ab_chain_d053.sh`) now runs `pi`, `ao_s1`, `pi_s1`, `cw` and `cw_s1`. Two more problems followed. (1) Fourteen DataLoader workers of the stopped `cw` run were orphaned and kept `/dev/kfd` open, so `cw`'s VRAM was never freed and `pi` hit an OOM at step 0 (13:04). (2) The chain's idle-GPU wait saw those workers as a GPU job and blocked from 13:04 to 21:15. The workers were stopped by PID at 21:15, and the chain restarted `pi` at 21:16. Stopping a run now means stopping its workers too, then checking that `rocm-smi --showpids` lists nothing.

### Proposed next, not done (need a decision or the A/B)
- Gate: OR with box objectness (τ 0.7–0.8; pn costs about the same as ctl on plant-free frames, 1.9–2.5% against 0.83% today), or gate on the region windows' maximum.
  - The principled fix is a dedicated plant-presence logit in the whole-frame head: one more output, trained with a binary target (any plant, including scenes, Open Images and composites, against plant-free frames). The gate would then stop depending on how sure the genus is. It needs an export, app and gate re-fit.
  - Score Open Images with the gate (`--oi-presence-a/-b`) from now on.
- Float `boxes` output in the next export.
- If m1–m3 help: carry them into the full retrain. Then try a stride-8 level or ATSS-style assignment, the in-between tall anchors, zoom-out on the real-photo stream, and per-GT loss weights. All need an export and app check. (2026-12-02: ATSS and zoom-out are measured above; zoom-out is dropped; `atss_small` costs real hits through flower and leaf boxes, and `atss_oi` is running.)
- Yardsticks: add <1% and <2% strata, and treat trunk slices as ambiguous like wildflowers.

## D-054 The security review (`security/`, EmmaLee, 2026-11-30) joins this branch; what is applied here and what is not (2026-12-04)
`main` held a security workstream this branch lacked: a threat model, 11 ranked findings (S-01 to S-11), a remediation plan, a bundle-signing design and two read-only tools. It was merged here unchanged (it only adds `security/`). Its ground rules now bind this branch too:
1. A change to a shipped warning path needs the monotone gate (D-051 (e)) re-run against the published catalog.
2. A security control must fail closed.
3. Every fix needs a test that fails before and passes after.

- **Applied here (2026-12-04), all within the ML and repo lane:**
  - S-11: `.gitattributes`, with `*.sh` and `gradlew` forced to LF. The `* text=auto eol=lf` default leaves the seven files already committed with CRLF byte-identical; an explicit `*.bat text eol=crlf` would have rewritten `gradlew.bat`, so it is left out. The secret patterns from the finding were added to `.gitignore`; no tracked file matches them.
  - S-08 (in part): `weights_only=True` is explicit at 22 `torch.load` calls (all but `data/candid_boxes.py`, another workstream's uncommitted file). Both venvs (torch 2.9.1 and 2.14.1) already default to it, so nothing changes today. pytest: 178 passed, and real probe and detector checkpoints load.
  - `bash security/tools/scan_repo.sh` finds no secrets beyond the known S-03 password. The remaining flags are the app findings below.
- **Checked for S-07:** GitHub reports `main` as not protected. A deploy key cannot be limited to one branch, so the key this branch pushes with can also push `main`. Branch protection on `main` is a GitHub setting for the owner. `overnight.sh` still runs rounds with `--permission-mode auto`, and is not in cron.
- **Not applied, for the user or the app workstream:**
  - S-03: key rotation, which needs a reinstall on both phones.
  - S-05: server token, bind address and a systemd unit under its own user, which needs sudo.
  - S-01, S-02, S-04, S-06, S-09: app code.
  - S-08 rest: `uv lock`, Hugging Face revision pins, checksums for bulk downloads.
  - S-10: `safe_get`, which touches `openimages_plants.py` (another workstream's uncommitted change).
