# worldnav: temporal System-One decision head for WorldNav (RoboWorld 2026, Track 1)

Team NeuroStars, CodaBench user `mohhakami`. Final Phase 2 submission **1075051**, score **57.611**.
- Submitted file: `submission/test.zip`, sha256 `edc714e84867b5097ee7d1b6b65f80f028f176a1f4eabf603c2ae913b7455f90`.
- Weights that produced it: `runs/{mirvlm_all,mir_all,all_v5_s0,all_v5_s1}/model.pt`.

Built on the LCVN baseline data. Everything runs on one GPU (`CUDA_VISIBLE_DEVICES=0`). No external or commercial API is used.

## Method

Each test episode is predicted from its own initial RGB picture and instruction only.

| Module | What it does | File |
|---|---|---|
| Image encoders (frozen) | DINOv2-large and SigLIP2-so400m: class token + 4x4 pooled patch grid of the picture | `features.py`, `inputs.py` |
| Text encoders (frozen) | Qwen3-Embedding-0.6B, BGE-large-en-v1.5, GTE-ModernBERT-base: pooled instruction embeddings | `features.py`, `inputs.py` |
| Joint picture+instruction (frozen, one model only) | Qwen3-VL-2B-Instruct hidden states: last token and instruction-token mean, from layer 18 and the last layer | `vlm_features.py` |
| Retrieval memory | 12 memory tokens + 1 handover token per episode from a database of the released LCVN trajectories. See [Retrieval](#retrieval) | `memory.py` |
| Temporal System-One head (trained) | Continuous Memory Machine core (SakanaAI/continuous-memory-machines, `external/cmm`). The context tokens above initialise its long-term memory. One tick per pose, with pose feedback. Four question heads (stop / step length / bend / facing) answer from fixed option catalogs, so every sample renders to a valid trajectory | `model.py`, `tokens.py` |
| Decision | Pools trajectory samples from the 4 models; two of them also add samples from the left-right mirrored view, mirrored back. It then submits the candidate with the highest expected official score against the pool (minimum Bayes risk), using a GPU port of the metric. Candidates carry a heading smoothed over 5 poses | `decide.py`, `metric_gpu.py`, `predict.py` |
| Metric | Exact port of the official `demonstration.py` (checked to 1e-15) | `metric.py` |

Head size: d=384, 2 CMM layers, 8 heads, dropout 0.1, 6.8–8.1M trainable parameters. The encoders are never fine-tuned.

The four final models:

| Run | Inputs | Mirror augmentation | Seed | Samples in final pool |
|---|---|---|---|---|
| `mirvlm_all` | images + texts + Qwen3-VL features + memory + handover | yes (p=0.5) | 0 | 128 (64 normal + 64 mirrored view) |
| `mir_all` | images + texts + memory + handover | yes (p=0.5) | 0 | 128 (64 + 64 mirrored) and 128 normal |
| `all_v5_s0` | images + texts + memory + handover | no | 0 | 64 |
| `all_v5_s1` | images + texts + memory + handover | no | 1 | 64 |

Training hyperparameters (all four runs):
- Optimiser: AdamW, lr 5e-4 (300-step linear warm-up, then cosine decay), weight decay 0.05, gradient clipping 1.0, batch 512, 10 epochs.
- Loss: teacher-forced on the recorded trajectory. Binary cross-entropy for stop at each tick, plus cross-entropy of each question head over its option catalog.
- Mirror augmentation: with probability 0.5, a whole batch is replaced by its left-right mirrored view (picture, instruction, memory and target).

Decision settings: 512 pooled samples per episode, with the expected score computed against a seeded subset of 128 (`--refs 128`).

## Data and splits

- LCVN `train`, `val_seen` and `val_unseen` from https://huggingface.co/datasets/fly1113/LCVN (`train.tar`, `val_seen.tar`, `val_unseen.tar`, `metadata.tar`).
- Final models: all three splits are used for training (101,745 episodes) and as the retrieval database.
- Development protocol: train on `train` plus `val_unseen` folds 1–4. Folds are drawn per clip (the three instruction styles of a clip stay together), so clips cut from the same drive can fall on both sides. Hold out all of `val_seen` and TartanDrive fold 0. Test estimate = 0.555 × in-domain + 0.445 × TartanDrive, since about 44.5% of test is TartanDrive, which appears only in `val_unseen`.
- Test: the official Phase 2 inputs `worldnav_test.zip`, sha256 `b3695147c342d3a767ed631b4fd764caf8dbc614dcb43a7cfacfbe96755a212f`. Only the RGB picture (the 48-pixel white bars above and below are cropped) and the instruction are read.
- No test annotations, no other datasets, no raw source datasets.

## Retrieval

**Database.** Built from the three released LCVN splits only, by `memory.Bank(train.members_of('all'))`. For every frame of every released trajectory it stores:
- the DINOv2-large class token (L2-normalised);
- a standardised 32×20 pixel thumbnail;
- the trajectory's recorded poses from the released annotations;
- the trajectory's segment id `<recording>_<index>[_<style>]`, which orders segments of a recording in time.

**Query.** The test picture's own DINOv2 class token and thumbnail. A dot product ranks database frames. The instruction is not used for retrieval.

**What the head receives**, all expressed in the retrieved frame's or the query's own coordinates:
- **8 memory tokens.** The best-matching frame of each of the 8 most similar released segments. Each token holds the similarity, the frame's position in its segment, that segment's remaining recorded path (last pose), and the start and end poses of the next released segment of the same recording. It also holds step lengths, recent speed and the index gap.
- **4 predecessor tokens.** The same contents, for the most similar *last* frames of released segments whose next released segment in that recording is at least two indices later, meaning a segment is missing in between.
- **1 handover token.** Built from the best predecessor candidate. The proposed start is one step past its last recorded pose. If the next released segment of that recording is exactly two indices later, that segment's first pose is given as the proposed end point. The token also gives distance, implied step count, predecessor and successor speeds, and confidence features (similarity and its margin over the runner-up).

**How it affects predictions.** These are input tokens to the learned head; no trajectory is copied into the output. During training, each episode's own segment is removed from the database, so the head learns when the proposals are trustworthy.

Measured on held-out dev data, adding the memory and handover tokens moved the test estimate from 50.33 to 53.80 (`cmm_v1` vs `mem_v5`).

## Reproduce

Environment: Python 3.10.19, PyTorch 2.7.0+cu128, CUDA 12.8, transformers 5.20.2. All pins are in `requirements.txt`.

```bash
# 0. code + environment (run from the repository root that contains worldnav/)
git clone https://github.com/SakanaAI/continuous-memory-machines external/cmm && git -C external/cmm checkout 2bdb6a4d9720aa5014cdb13fc9edcea701952fc7
uv venv --python 3.10 && source .venv/bin/activate && uv pip install -r worldnav/requirements.txt
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PWD

# 1. data (81 GB): LCVN train/val + metadata, official Phase 2 test inputs
mkdir -p data/lcvn data/meta_release data/test
for s in train val_seen val_unseen; do wget -c https://huggingface.co/datasets/fly1113/LCVN/resolve/main/$s.tar && tar -xf $s.tar -C data/lcvn && rm $s.tar; done
wget -c https://huggingface.co/datasets/fly1113/LCVN/resolve/main/metadata.tar && tar -xf metadata.tar -C data/meta_release && rm metadata.tar
gdown 1BO_-s-jIBJJ1sRlNO3rdGhJ2Uhe5uA7v -O worldnav_test.zip && unzip -q worldnav_test.zip -d data/test     # -> data/test/test/LCVN_test_00001 ...

# 2. preprocessing: frozen-encoder features and the retrieval database (cached under data/cache, ~35 GB)
for m in facebook/dinov2-large google/siglip2-so400m-patch14-224; do python -m worldnav.features image $m; done
for m in Qwen/Qwen3-Embedding-0.6B BAAI/bge-large-en-v1.5 Alibaba-NLP/gte-modernbert-base; do python -m worldnav.features text $m; done
python -c "from worldnav import features, inputs
for s in ('val_seen','val_unseen','test','train'):
    for m in inputs.IMAGE: features.encode_image(m, s, mirror=True)
    for m in inputs.TEXT: features.encode_text(m, s, mirror=True)"
python -m worldnav.memory frames train val_seen val_unseen
python -c "from worldnav import memory
for s in ('train','val_seen','val_unseen'): memory.frame_thumbs(s)"
python -m worldnav.vlm_features && python -m worldnav.vlm_features --mirror

# 3. training (writes runs/<name>/model.pt; skip to use the released weights)
python -m worldnav.train --name mir_all    --fit all --mirror --epochs 10
python -m worldnav.train --name mirvlm_all --fit all --mirror --vlmfeat 1 --epochs 10
python -m worldnav.train --name all_v5_s0  --fit all --epochs 10 --seed 0
python -m worldnav.train --name all_v5_s1  --fit all --epochs 10 --seed 1

# 4. inference -> runs/mirvlm_all-tta+mir_all-tta+mir_all+all_v5_s0+all_v5_s1/test.json and test.zip
python -m worldnav.predict --runs mirvlm_all:tta mir_all:tta mir_all all_v5_s0 all_v5_s1 \
       --counts 128 128 128 64 64 --refs 128 --splits test
```

Notes:
- `WORLDNAV_RUNS=/path` points `train`/`predict` to another weights directory (default `runs/`). Per-run sample caches (`samples_test_*.pt`, about 1.5 GB each) are written there.
- `name:tta` means half of that run's samples come from the left-right mirrored picture and mirrored instruction.
- Sampling is seeded (`torch.manual_seed(0)` per run), and so is the 128-reference subset of the decision.
- Pretrained backbones, downloaded automatically by `transformers` at these revisions:
  - [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large) `47b73eefe95e8d44ec3623f8890bd894b6ea2d6c`
  - [google/siglip2-so400m-patch14-224](https://huggingface.co/google/siglip2-so400m-patch14-224) `78e403963a4f6a3640d07803284752326fdf4edf`
  - [Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`
  - [BAAI/bge-large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5) `d4aa6901d3a41ba39fb536a557fa166f842b0e09`
  - [Alibaba-NLP/gte-modernbert-base](https://huggingface.co/Alibaba-NLP/gte-modernbert-base) `e7f32e3c00f91d699e8c43b53106206bcc72bb22`
  - [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) `89644892e4d85e24eaac8bacfd4f463576704203`

## Compute (1x RTX PRO 6000 Blackwell, 96 GB)

| Step | Runtime | Peak GPU memory |
|---|---|---|
| Download | ~1 h | – |
| Preprocessing (features, database, Qwen3-VL features) | not timed (several hours, done in pieces) | not recorded |
| Training, per model | 11–22 min (10 epochs) | 72.9 GB (measured on 2026-12-03 by re-running two epochs of the `mirvlm_all` recipe into a scratch directory; all features and the retrieval database are held on the GPU) |
| Inference (4 models, 15,303 episodes, from weights) | ~3 h: sampling 1 h 43 min + decision 78 min (GPU shared with another job; re-run on 2026-12-02 gave 15,303/15,303 episodes identical to submission 1075051) | 29.3 GB |

## Development checks

```bash
python -m worldnav.metric                       # metric port vs official reference
python -m worldnav.metric_gpu                   # GPU scorer vs exact metric
python -m worldnav.tokens                       # renderer ceiling: render(encode(truth)) vs truth
python -m worldnav.overfit                      # head memorises one stratified batch to the renderer ceiling
python -m worldnav.train --name dev --mirror    # dev protocol: held-out val_seen + one TartanDrive fold
python -m worldnav.predict --runs dev --score   # exact held-out score of a dev run
python -m worldnav.diagnose dev                 # score split by what the retrieval delivered
python -m worldnav.train --name o --oracle end  # diagnostic only: head given the true end point
```

`verifier.py`, `grounding.py`, `frames.py` and `vlm.py` hold experiments that are not part of the final model. `vlm.py` and `frames.py` are imported by `train.py` for optional modes that the final runs do not use.

The only edits made after the deadline are:
- this README;
- `requirements.txt`;
- the `WORLDNAV_RUNS` override in `train.py` and `predict.py`, which defaults to the original `runs/`;
- post-competition experiments that are off by default and do not touch the submission path: `depth.py` with `train.py --depth`, `trace.py` (per-episode error tracing), and `predict.py --scales` with `decide.rescaled`, which adds length-rescaled candidates to the decision. With the defaults (`--depth 0`, `--scales 1.0`), the code regenerates submission 1075051 exactly; see Compute.
- more post-competition options, also off by default: `decide.clip_rule` with `predict.py --clip-rule` and `predict.tartan_pictures` (see "Post-deadline variant without retrieval"), and `train.py --hybrid` with the `frozen_grid` argument of `vlm.raw_context`;
- one fix in `predict.py --score` (dev scoring only): `--refs` was ignored there and is now passed on. Test inference (`--splits test`) always used it;
- `package.sh`, which assembles this release and refuses to include credential files.
- documentation and evidence tooling that does not touch the model: `scenarios.py` with `docs/` (CMM-against-GRU comparison, scenario GIFs, learned-clock figure), `compare.py` and `reproduce.sh` (regenerate the submission and check it against the submitted file), and the repository's top-level `README.md`. The GRU controls `c_gru` and `gru_mir` were trained for that comparison on 2026-12-03.
- robustness analysis that does not touch the submitted model: `robust.py` (corrupted pictures and instructions on held-out clips), `ood.sh` + `ood.py` (retraining with whole TartanDrive drives or days held out, or with one source removed; switches `WORLDNAV_FOLDS=recording|day` in `data.folds` and `WORLDNAV_EXCLUDE=<source>` in `train.build`, both off by default), `imagine.py` (a pretrained action world model, OpenNWM, imagines the view along each path, and is also tried as the decider among 8 candidate paths of the head, once with the instruction and once with the recorded future frame as a goal picture; it was trained on the raw source datasets, so it is analysis only and feeds no model), `test_worldnav.py` (CPU checks of the clip rule, the left/right swap, the metric, the fold protocols, the world-model action units and its selectors). `rosetta.py` (the Rosetta analysis of our WACV 2027 paper on this head: linear CKA between picture, instruction, hidden state and recorded path, probes, and how much of the hidden geometry survives a corrupted picture). `train.py --kenyon 1|2` (default 0, off) makes the head read its context through a mushroom-body code (`model.KenyonCode`: fixed sparse random expansion, 5% winner-take-all, learned readout; 2 adds active dendrites); the analysis models are `c_kc` and `c_kcd`. `train.py --core prnn|ctm|pctm|stpn` (default `cmm`) replaces the core by a cell of [SakanaAI/plastic-rnns](https://github.com/SakanaAI/plastic-rnns) (`model.PlasticCore`, width 256; needs a checkout at `external/plastic-rnns`; analysis models `c_prnn`, `c_ctm`, `c_pctm`; `stpn` ran out of GPU memory on the shared card and has no result). `robust.py --only <words>` runs a subset of the conditions and `robust.py --compare` merges all corruption and Rosetta results into `docs/cores.json` and `cores.png`. `cores.py` draws every analysis model's decision on the same held-out clip, from the clean and from a noisy frame 0 (`docs/cores_*.gif`). `imagine.py --robust` repeats the world-model test with a corrupted frame 0. `platonic.py` reads every analysis model's state, tick by tick, in one shared text space, after [Platonic Reasoning](https://github.com/galilai-group/platonic-reasoning): one ridge map per model from the core's state to the text encoder [galilai-group/platonic-jepa-wiki-bert-l](https://huggingface.co/galilai-group/platonic-jepa-wiki-bert-l) (downloaded on first use, 1.3 GB), fitted on 2,800 held-out pairs of state and sentence; it writes `docs/platonic.json`, `platonic.png` and `platonic_*.gif` and feeds no model. `train.py --augment <share>` (default 0, off) trains on corrupted pictures (`robust.mixed`) in that share of batches; the analysis model `c_aug` uses 0.5.

## Post-deadline variant without retrieval (not the submission)

This section describes a second model that was trained **after** the competition deadline (2026-12-02/03). It did **not** produce submission 1075051 and is included only for reference. Its weights and outputs are kept apart from the original ones, under `post_deadline/`.

**Why it exists.** The submitted model reads memory, predecessor and handover tokens built from neighbouring released segments (see Retrieval). This variant removes all of that: every prediction uses only the episode's own first frame and instruction, plus weights trained on the released splits.

**What is different from the submitted model.**
- `--memory 0 --handover 0`: no database is built or queried; the head receives no retrieved token.
- One member has a live backbone (`--backbone qwen2b`): Qwen3-VL-2B reads the 256×160 picture (40 picture tokens) and the instruction, fine-tuned with LoRA (rank 32, 47.4M adapter parameters) together with the same head. It trains for 6 epochs at batch 48, learning rate 3e-4, with mirrored episodes half of the time and each TartanDrive episode seen twice per epoch.
- Four members keep the frozen encoders of the submitted model and the same head, trained for 10 epochs: `c_mir` (base), `c_mird` (`--depth 1`, Depth Anything V2 grids), `c_t5` (`--tartan-repeat 5`) and `c_vlm` (`--vlmfeat 1`).
- Decision (`predict.py`): half of each member's samples come from the mirrored view (`--tta`); every sampled path is also offered at lengths ×0.8, 0.9, 1.12 and 1.25 (`--scales`); the expected score is averaged over 64 belief samples (`--refs 64`).
- TartanDrive clip rule (`--clip-rule`, `decide.clip_rule`). In the released TartanDrive clips the pose count follows from the distance travelled: a clip ends at the last pose within 10 m; if that is 20 poses or more, it ends at pose 20 once 5 m is covered, otherwise at the first pose past 5 m. About 95% of the 1,500 released clips follow it. The rule is applied to each sampled path's own geometry, so it replaces the head's stop decision and reads nothing but the model's prediction. TartanDrive pictures are recognised by a linear probe on the frozen DINOv2 class token of the episode's own picture (`predict.tartan_pictures`), fitted on the released splits.
- Per-domain pool (`--tartan-runs`): the live member and `c_vlm` decide every episode; the other three frozen members join the pool for TartanDrive pictures only.

**Held-out dev results** (same protocol as the submitted model: all of `val_seen` held out, plus TartanDrive fold 0; estimate = 0.555 × in-domain + 0.445 × TartanDrive):

| Model | In-domain | TartanDrive | Estimate |
|---|---|---|---|
| Submitted retrieval pool (dev versions) | – | – | 55.67 |
| Four frozen members, with clip rule | 41.63 | 68.02 | 53.38 |
| Live member `c_q6` alone, with clip rule | 44.03 | 67.59 | 54.51 |
| `c_q6` + `c_vlm`, others for TartanDrive only, with clip rule | 44.15 | 69.42 | **55.40** |

The clip rule alone moves the four-member TartanDrive score from 67.26 to 68.02. On its own and without the decision options, `c_q6` scores 53.35; the same recipe trained for 12 epochs scores 53.34 (`c_q12`), so 6 epochs were kept. This variant has no leaderboard score: Phase 2 had closed (a submission attempt on 2026-12-03 was refused with "This phase is not currently accepting submissions").

**Commands** (dev protocol; add `--fit all` and the `_all` names for the versions trained on every released split):

```bash
C="--mirror --memory 0 --handover 0"
python -m worldnav.depth                                   # Depth Anything V2 grids, used by c_mird
python -m worldnav.train --name c_mir  $C --epochs 10
python -m worldnav.train --name c_mird $C --epochs 10 --depth 1
python -m worldnav.train --name c_t5   $C --epochs 10 --tartan-repeat 5
python -m worldnav.train --name c_vlm  $C --epochs 10 --vlmfeat 1
python -m worldnav.train --name c_q6   $C --epochs 6 --backbone qwen2b --scale 1 --batch 48 --lr 3e-4 --tartan-repeat 2

D="--tta --refs 64 --scales 0.8 0.9 1.0 1.12 1.25 --clip-rule"
python -m worldnav.predict --runs c_q6 c_vlm --tartan-runs c_mir c_mird c_t5 $D --score          # held-out estimate
python -m worldnav.predict --runs c_q6_all c_vlm_all --tartan-runs c_mir_all c_mird_all c_t5_all $D --splits test
```

Extra pretrained model: [depth-anything/Depth-Anything-V2-Base-hf](https://huggingface.co/depth-anything/Depth-Anything-V2-Base-hf). Compute on the same GPU: the live member trains at about 16 minutes per epoch (6 epochs, 1 h 36 min on all data) with a 64.5 GB peak; each frozen member trains in 7–9 minutes. Test inference for the five-member pool took 1 h 45 min with a 13.5 GB peak while the GPU was shared with a training job.

**Test output.** `post_deadline/test.zip` (sha256 `43820d82db72fb89f00778d4dba10d0177fae923a028fca799b81b159a58ad4a`) holds this variant's predictions for the 15,303 Phase 2 test episodes, produced by the last command above from `post_deadline/runs/*_all/model.pt`. It has no leaderboard score.
