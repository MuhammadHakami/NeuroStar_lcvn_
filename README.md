# NeuroStars: a ticking memory for language-conditioned navigation

**RoboWorld Challenge 2026, Track 1 (WorldNav).** Team NeuroStars, CodaBench user `mohhakami`.
Final Phase 2 submission **1075051**, score **57.611**.

One picture and one sentence go in; a trajectory of up to 31 poses comes out. Our model answers with a
small recurrent head that **ticks once per pose** and carries two memories through time, the
Continuous Memory Machine (CMM). This page tells that story: the problem, the architecture, the
evidence that the CMM is the part that keeps time, and the few lines that regenerate the submission.

![The CMM head against a GRU control on a held-out RECON clip](worldnav/docs/recon_1.gif)

RECON, outdoor. The instruction asks for a right turn at the white building. The CMM bends with the recorded path and stops beside its end; the GRU keeps going straight. Recorded 23 poses; CMM 24 poses, score 69; GRU 20 poses, score 3. Clip `jackal_2019-08-13-14-16-43_1_r00_2_0_2`.

*One held-out clip, tick by tick. Black is the recorded path, blue is our CMM head, orange is the same
model with a plain GRU core. The model saw only the first frame and the sentence above it.*

| | |
|---|---|
| Full technical reference (every hyperparameter, data split, retrieval details, compute) | [`worldnav/README.md`](worldnav/README.md) |
| Regenerate the submitted file from the released weights | [Reproduce](#reproduce-in-a-few-lines) |
| Robustness: a world model as witness, corrupted inputs, unseen drives and robots | [Section 7](#7-robustness-where-it-holds-and-where-it-breaks) |
| Biologically plausible parts: Rosetta geometry, a mushroom-body code, plastic recurrent cores, every variant side by side in GIFs, every model's state read in one shared text space (Platonic Reasoning), research directions | [Section 8](#8-biologically-plausible-parts-adapted-from-our-wacv-2027-paper) |
| The LCVN baseline this repository started from | [`README_LCVN.md`](README_LCVN.md) |

## 1. The problem is a timing problem

A WorldNav episode gives the agent its first RGB frame and an instruction such as *"Walk straight,
turn left, and stop near the glass wall."* The agent must output every action up to the stop. It
never sees a second frame.

The official score multiplies a route term, a heading term and a completion term. The route term is
close to *1 − (end-point error ÷ path span)*, and overshooting is punished twice. Measured on
held-out clips, the largest single loss is therefore not *where* to go but **when to stop and how
far to have travelled by then**. The chart gives the true path with one thing changed; the clip below
it is the problem in one instruction: *"a short distance"*.

![What the score rewards](worldnav/docs/budget.png)

![gostanford_1](worldnav/docs/gostanford_1.gif)

GoStanford, indoor. "Walk straight forward a short distance and stop." The CMM takes the instruction at its word; the GRU runs well past the recorded end. Recorded 12 poses; CMM 6 poses, score 96; GRU 10 poses, score 28. Clip `no23vcF_83_0_2_0_0`.

A model for this task has to keep count. That is what we built the head around.

## 2. The idea: a System-One head with a memory clock

The LCVN baseline pairs a diffusion world model with an actor-critic agent (LCVN-WM + LCVN-AC), or
predicts actions and future frames jointly (LCVN-Uni). We kept the baseline's data, splits and
action format, and put a different action predictor on top of frozen pretrained encoders: a
**temporal System-One decision head** (after arXiv:2611.27489). It is a fast head that does not
deliberate over a generated future; it answers a small fixed set of questions at every tick. No
trained baseline policy weights were released, so none are used.

At tick *t* the head answers four questions about pose *t*:

| Question | Options | Skill it carries |
|---|---|---|
| Stop here? | yes / no | timing of the end |
| How long is the next step? | 128 bins | pace |
| How much does the travel direction bend? | 127 bins | steering |
| Where does the robot face relative to travel? | 127 bins | facing |

![64 sampled trajectories, then the decision](worldnav/docs/belief.gif)

*The head does not output one path. It samples many (here 64, light blue), each stopping at its own
tick, and the decision step submits the one with the best expected official score against all the
others. The recorded path (black) is shown only afterwards.*

Any sequence of answers renders to a valid trajectory, so the head cannot produce an illegal output.
The temporal core that carries the episode from tick to tick is the
[Continuous Memory Machine](https://github.com/SakanaAI/continuous-memory-machines) cell. It has no
released weights; it is trained here.

## 3. Architecture: backbone, neck, head

```mermaid
flowchart LR
  subgraph IN["Inputs"]
    P["first RGB frame, 256x160"]
    T["instruction"]
  end
  subgraph BB["Backbone (frozen)"]
    D["DINOv2-L: 16 patch tokens + class token"]
    S["SigLIP2-so400m: 16 patch tokens + pooled token"]
    E["3 text encoders: 2 tokens each"]
    R["retrieval memory: 12 + 1 tokens"]
  end
  subgraph NK["Neck (trained)"]
    J["per group: LayerNorm, Linear to 384; token-kind embedding; LayerNorm"]
  end
  subgraph HD["Head (trained), one tick per pose"]
    L[("long-term memory, 53 x 384")]
    C["CMM cell: synapse, short-term memory, memory transformer, neuron-level models, synchroniser"]
    Q["4 answer heads: stop, step length, bend, facing"]
    L <--> C
    C --> Q
    Q -- "previous answers + pose so far" --> C
  end
  P --> D
  P --> S
  P --> R
  T --> E
  D --> J
  S --> J
  E --> J
  R --> J
  J --> L
  Q --> M["decision: best expected score over pooled samples"]
  M --> O["trajectory"]
```

Shapes below are per episode for the submitted model `mir_all` (7.35M trained parameters). The other
three submitted models differ only in their inputs; see the [technical reference](worldnav/README.md#method).

| Stage | Layer | Output | Trained parameters |
|---|---|---|---|
| **Backbone** (frozen) | DINOv2-large, 224 px: patch map pooled to 4×4, plus class token | 17 × 1024 | 0 |
| | SigLIP2-so400m, 224 px: patch map pooled to 4×4, plus pooled token | 17 × 1152 | 0 |
| | Qwen3-Embedding-0.6B, BGE-large-en-v1.5, GTE-ModernBERT-base: mean and class/last token | 2 × 1024, 2 × 1024, 2 × 768 | 0 |
| | Retrieval memory over the released trajectories ([details and caveat](#5-what-the-submitted-model-also-used-retrieval)) | 12 × 309, 1 × 130 | 0 |
| **Neck** | Per group: LayerNorm → Linear(width → 384) | 53 × 384 | 4.03M |
| | Learned token-kind embedding (one per token), LayerNorm | 53 × 384 | 0.02M |
| **Head: input of tick *t*** | Embeddings of the three previous answers, tick embedding, Linear over the pose reached so far (x, y, distance, direction, Fourier features), Linear over the mean context | 384 | 0.34M |
| **Head: CMM cell** | Synapse MLP: [input, previous activation] → pre-activation | 384 | 0.44M |
| | Short-term memory: every neuron's last 10 pre-activations (first in, first out) | 384 × 10 | 0 |
| | Memory transformer, 2 layers, 8 heads, over [sink, 53 long-term tokens, 10 short-term slots]; rewrites both memories | 64 × 384 | 1.80M |
| | Neuron-level models: each neuron applies its own private weights to its own 10-tick history | 384 | 0.01M |
| | Synchroniser: 384 neuron pairs, each averaged over time with its own learned decay | 384 | <0.01M |
| **Head: answers** | Linear(384 → 1) stop; Linear(384 → 128 / 127 / 127) length, bend, facing | 1 + 382 logits | 0.15M |
| **Decision** | 512 sampled trajectories per episode from the four models; submit the one with the highest expected official score against the pool | one trajectory (recorded clips have 8–31 poses) | 0 |

Training is teacher-forced on the recorded trajectory: binary cross-entropy for the stop at each tick
plus cross-entropy for each question. AdamW, learning rate 5e-4, batch 512, 10 epochs, 11–22 minutes
per model on one GPU.

## 4. The CMM tick, read as NeuroAI

The CMM is the only place in the model where time exists, so it is worth saying exactly what happens
in one tick and why we wanted a brain-inspired cell there. These are design inspirations, not claims
that the model is a simulation of cortex.

| In the cell | Biological reading | What it does for navigation |
|---|---|---|
| **Long-term memory** (53 tokens), initialised once from the backbone | A stored scene and goal, consolidated before acting | Perception is read once and stays available at every tick; the head never re-encodes the picture |
| **Short-term memory** (each neuron's last 10 pre-activations) | Working memory as a trace of recent activity | The head knows what it just did: recent step lengths and bends |
| **Memory transformer** over both memories, every tick | Exchange between working memory and long-term store | The stored goal is re-read in the light of progress; progress is written back |
| **Neuron-level models** (private weights per neuron over its own history) | Neurons as temporal filters, not memoryless units | Each unit can respond to a *pattern over ticks*, such as "has been turning for three steps" |
| **Synchronisation with a learned decay per neuron pair** | Neural synchrony as the code, integrated at many timescales | This is the **clock**: pairs with fast decay report the last tick, pairs with slow decay integrate the whole episode. The stop and pace answers read this vector |
| **One tick = one pose**, with the pose reached so far fed back | Action–perception loop | The head's own motion is its sense of elapsed distance |

![Learned memory horizons of the synchroniser](worldnav/docs/clock.png)

*The clock the model learned.* Each of the 384 synchrony channels has a learned decay rate. The plot
shows the resulting memory horizon in ticks for the submitted model `mir_all`: 43% of the channels
remember under 2 ticks, 44% between 2 and 8 ticks, and 14% more than 8 ticks, up to the whole clip.
The decay rates start uniformly spread (31% under 2 ticks, 13% over 8); training moved channels
toward the short end and kept the long ones. So the head reads a mix of "what just happened" and
"how long this has been going on" at every tick.

## 5. What the submitted model also used: retrieval

The submitted model receives 12 memory tokens and 1 handover token built from the released LCVN
trajectories that look most like the test picture. They are inputs to the head; no trajectory is
copied to the output. On held-out data they moved the test estimate from 50.33 to 53.80. The full
mechanism is documented in the [technical reference](worldnav/README.md#retrieval).

After the deadline the organizers clarified that a test sample may use only its own frame and
instruction, without information from adjacent released segments. Our retrieval tokens read exactly
such segments. We therefore also provide, **clearly separated and never submitted**, a variant with
no retrieval at all ([details](worldnav/README.md#post-deadline-variant-without-retrieval-not-the-submission)).
It keeps the same CMM head, adds a LoRA-tuned Qwen3-VL-2B backbone member, and reaches a held-out
estimate of 55.40 against 55.67 for the submitted pool.

![Submitted pool and the variant without retrieval](worldnav/docs/variants.png)

 The per-episode numbers and the GIFs in the
next section use models **without retrieval**, so what they show is the head alone.

## 6. Evidence: what the CMM adds over a plain recurrent core

The control swaps the CMM for a GRU that attends over the same context tokens. Everything else is
identical: inputs, neck, question heads, loss, schedule, seed.

![CMM against GRU](worldnav/docs/ablation.png)

**Whole model, held-out estimate** (all of `val_seen` + TartanDrive fold 0; mirrored-view samples and expected-score decision for both; one seed each):

| Recipe | CMM | GRU control | Gain |
|---|---|---|---|
| Without retrieval (`c_mir` vs `c_gru`) | 51.70 | 49.66 | +2.04 |
| With retrieval, the submitted recipe (`mir_v1` vs `gru_mir`) | 54.70 | 53.02 | +1.68 |
| First ablation, 12 epochs, no mirroring (`cmm_v1` vs `gru_v1`, 800-clip subsample) | 50.33 | 48.32 | +2.01 |

The CMM costs more to train (about 45 s per epoch against 10 s for the GRU) and wins in every recipe we ran.

**Where the gain is** (without retrieval, per held-out episode: 10,806 in-domain, 900 TartanDrive):

| | In-domain CMM | In-domain GRU | TartanDrive CMM | TartanDrive GRU |
|---|---|---|---|---|
| Official score | 40.63 | 38.97 | 65.50 | 63.00 |
| Success rate (end within the threshold) | 0.541 | 0.520 | 0.531 | 0.454 |
| End-point error, m | 1.83 | 1.91 | 1.80 | 1.93 |
| Distance-travelled error, median share of the true length | 0.352 | 0.376 | 0.116 | 0.129 |
| ATE, pose by pose | 0.937 | 0.995 | 1.617 | 1.718 |
| RPE, step by step | 0.153 | 0.158 | 0.260 | 0.261 |
| Stop-tick error, poses | 6.06 | 6.37 | 2.89 | 2.70 |
| Stop within 2 ticks of the recording | 0.287 | 0.285 | 0.556 | 0.604 |

Read honestly, this says two things.

- **The CMM is better at being in the right place at the right tick.** End-point error, distance travelled and the pose-by-pose error (ATE) all improve on both halves, and the TartanDrive success rate rises from 0.454 to 0.531. The CMM wins 46% of in-domain episodes and loses 36%; on TartanDrive 47% against 36%.
- **It is not better at the pose count itself.** The stop-tick error is marginally better in-domain (6.06 against 6.37 poses) and slightly worse on TartanDrive (2.89 against 2.70). With one frame as input, the number of poses in a clip is close to unknowable for any core (clips are cut at arbitrary times); what a core can control is the distance covered by the time it stops, and that is where the CMM helps.

### Scenarios

Each GIF plays one held-out clip. Left: the recorded frames (the model saw only frame 0). Right: a
bird's-eye view in which the recorded path and both predictions advance one pose per tick. Bottom:
the tick clock, with a square where each one stops.

The clips are chosen by a rule in [`worldnav/scenarios.py`](worldnav/scenarios.py), not by hand: per
data source, the held-out clip of at least 12 poses with the largest CMM score gain (two for
TartanDrive). They are therefore the CMM's best cases, not typical ones; the table above is the
typical picture. The last GIF is the opposite case, the clip where the GRU beats the CMM by the most.
The RECON and GoStanford clips chosen by the same rule open this page and section 1.

![tartan_2](worldnav/docs/tartan_2.gif)

TartanDrive, off-road. A right turn onto a dirt road. The CMM traces the recorded curve; note that it gets there in fewer, longer steps, so its tick count is off while its path is right. The GRU drives straight on. Recorded 20 poses; CMM 10 poses, score 85; GRU 20 poses, score 28. Clip `20210829_18_0001_15_1`.

![tartan_1](worldnav/docs/tartan_1.gif)

TartanDrive, off-road. Straight along a path, then stop. The CMM ends next to the recorded end; the GRU runs well past it. Recorded 20 poses; CMM 25 poses, score 79; GRU 20 poses, score 15. Clip `20210903_265_0001_00_2`.

![huron_1](worldnav/docs/huron_1.gif)

HuRoN, indoor corridor. Both go straight; the CMM stops where the recording stops, the GRU travels about twice as far. Recorded 12 poses; CMM 13 poses, score 70; GRU 10 poses, score 4. Clip `Dec-09-2022-bww8_00000011_1_4_0_1`.

![scand_1](worldnav/docs/scand_1.gif)

SCAND, crowd outdoors. A short path with two turns. The CMM stays short; the GRU overshoots. Recorded 13 poses; CMM 10 poses, score 75; GRU 17 poses, score 0. Clip `random_mdps_B_Spot_Thompson_Thompson_Sat_Nov_13_100_0_8_0_0`.

![counter_example](worldnav/docs/counter_example.gif)

**Counter-example**, SCAND: the clip where the GRU beats the CMM by the most. Here the CMM is the one that travels too far. Recorded 11 poses; CMM 18 poses, score 14; GRU 11 poses, score 95. Clip `random_mdps_A_Spot_AHG_AHG_Mon_Nov_8_27_2_3_0_0`.

Regenerate the table and the GIFs:

```bash
python -m worldnav.train --name c_mir --mirror --memory 0 --handover 0 --epochs 10               # CMM
python -m worldnav.train --name c_gru --mirror --memory 0 --handover 0 --epochs 10 --core gru    # control
python -m worldnav.scenarios --cmm c_mir --gru c_gru
```

## 7. Robustness: where it holds and where it breaks

Everything in this section was run after the deadline, on the two no-retrieval models of section 6
(`c_mir` with the CMM core, `c_gru` with the GRU). Nothing here changes the submitted model.

### 7.1 A world model as an independent witness

The official score compares coordinates. A pretrained **action world model** lets us ask a different
question: *if the robot really drove our path, would it see what the recording shows?* We use
[OpenNWM](https://arxiv.org/abs/2611.01844) (November 2026, CDiT-B/2, released real-action weights)
exactly as released: frame 0 and a pose go in, the imagined view at that pose comes out.

![OpenNWM imagines the view along the recorded, CMM and GRU paths](worldnav/docs/imagine_recon_1.gif)

*The same RECON clip as at the top of this page. Top row: the recorded frame, then the world model's
imagined view along the recorded path, the CMM's path and the GRU's path, all from frame 0 alone.
Bottom left: the three paths from above, one pose per tick (a square marks a stop). Bottom right: how
far each imagined view is from the recorded frame. Along the recorded path and the CMM's path the
view turns right toward the white building, as the recording does, and through most of the turn the
CMM's view is closer to the recording than the GRU's; along the GRU's path the view keeps facing the
long building.*

![Imagined view against the recorded view, per source](worldnav/docs/imagine.png)

LPIPS between the imagined and the recorded view at 1, 2 and 4 s, 48 held-out clips per source:

| Source | Recorded path | CMM path | GRU path | No motion | CMM closer than GRU | Judge usable? |
|---|---|---|---|---|---|---|
| HuRoN | 0.310 | **0.366** | 0.384 | 0.430 | 60% of clips | yes (recorded beats no motion on 96%) |
| RECON | 0.298 | **0.416** | 0.427 | 0.444 | 50% | yes (100%) |
| SCAND | 0.315 | **0.366** | 0.375 | 0.388 | 62% | yes (94%) |
| TartanDrive | 0.391 | 0.436 | 0.446 | 0.400 | 58% | weak (56%) |
| GoStanford | 0.623 | 0.631 | 0.622 | 0.530 | 42% | no (12%) |

- **Where the world model is a valid judge, it sides with the CMM, by a small margin.** On HuRoN,
  RECON and SCAND the CMM's paths lead to views closer to the recording than the GRU's in the mean,
  and on 83 of the 144 clips (58%). That is a small sample and a small gap, not a significance claim.
- **Both cores are far from the recorded path** (about 0.31 against 0.37 to 0.43): from one frame and
  one sentence, most of the route is still not recovered. This is the headroom of the task.
- **The world model itself breaks on a scene type it never saw.** OpenNWM was trained on RECON, HuRoN,
  SCAND and TartanDrive and holds GoStanford out. There, imagining *no motion* is closer to the
  recording than imagining the recorded path, on 88% of clips: its pictures fall apart.

![OpenNWM on GoStanford, a source it never saw](worldnav/docs/imagine_gostanford_1.gif)

*GoStanford, indoor: the world model's imagined views distort within a few ticks whichever path it
is given, so it cannot judge paths on this source.*

- **TartanDrive is a weak judge for a different reason.** Our TartanDrive clips step 0.43 m per tick
  at the median while the world model assumes 0.72 m per 4 Hz frame, so the tick-to-time mapping we
  feed it is uncertain there.

#### Letting the world model make the decision

The films above only watch. The next test gives the world model the vote. For the same 240 clips it
gets 8 candidate paths of the CMM head (the head's own decision and 7 other samples of its belief),
imagines the view 1, 2 and 4 s along each (5,760 imagined views), and submits one path by one of two
rules:

- **World model + instruction** uses only what a test episode gives: it submits the path whose
  imagined views match the instruction best ([SigLIP 2](https://huggingface.co/google/siglip2-large-patch16-256) picture-text similarity).
- **World model + goal picture** submits the path whose imagined views are closest to the recorded
  frames (LPIPS), the way navigation world models plan toward a goal image. It reads held-out frames,
  so it is an upper reference for a task that hands over a goal picture, not a method for this one.

![Score of the path each rule submits, per source](worldnav/docs/imagine_select.png)

| Official score of the submitted path | Random candidate | Head's decision | World model + instruction | World model + goal picture | Best of the 8 |
|---|---|---|---|---|---|
| HuRoN + RECON + SCAND (144 clips, valid judge) | 33.9 | 39.3 | 34.5 | **42.6** | 59.3 |
| TartanDrive (48, weak judge) | 47.8 | **60.4** | 47.6 | 58.7 | 73.0 |
| GoStanford (48, unseen by the world model) | 25.2 | **32.9** | 25.5 | 25.7 | 50.1 |
| All five sources (240) | 35.0 | 42.2 | 35.4 | 42.4 | 60.2 |

- **With the allowed inputs alone, the world model does not improve the decision.** Ranking the
  imagined views by the instruction is no better than picking a candidate at random (35.4 against
  35.0) and 6.9 points below the head's own decision (bootstrap 95% interval −9.9 to −3.8). The
  instruction describes a route, and a picture-text model cannot read a route off three imagined
  views.
- **With a goal picture it helps, but only where the world model is a valid judge.** On HuRoN, RECON
  and SCAND its choice scores 42.6 against 39.3 for the head (+3.3, interval +0.1 to +6.4): better on
  47% of the clips, worse on 26%, unchanged on the rest. So the world model does hold path
  information the head lacks, and it needs a picture of the future to use it.
- **Where the world model is not a valid judge, its vote costs score:** −7.2 on GoStanford, its unseen
  source, and −1.8 on TartanDrive (interval spans zero). Over all five sources the two cancel
  (42.4 against 42.2).
- **The larger headroom is in choosing, not in generating.** The best of the 8 candidates scores 60.2
  against 42.2 for the decision: the head's belief usually contains a much better path than the one
  it submits, and neither world-model rule comes close to finding it.

![A clip where the world model's choice beats the head's decision](worldnav/docs/imagine_choice.gif)

*HuRoN, the largest gain. The thin grey lines are the other candidates. The head's decision (blue)
stops early, after 10 poses and 3.4 m; the world model's choice (gold) follows
the left turn for 23 poses and 6.2 m, as the recording does (23 poses, 5.9 m). Score 26 against 81.*

![A clip where the world model's choice is far worse](worldnav/docs/imagine_choice_worse.gif)

*SCAND, the largest loss. The chosen path looks right for the 4 s the world model is asked about, and
then does not stop: 30 poses and 10.7 m against 17 poses and 5.7 m recorded (the film ends with the
recording, so the overshoot is off screen). The views are compared at 1, 2 and 4 s only, so this
rule is blind to **when to stop**, which is exactly what the head's own decision gets right here
(score 78 against 6). The timing problem of section 1 is not solved by imagining views.*

All of this is one run of the world model (one noise draw per clip) on 48 clips per source.

#### Does the world model stay useful when frame 0 is corrupted?

Robustness is a goal of this work, so the same test was repeated with frame 0 corrupted for the head
**and** for the world model (32 clips per source; the goal picture stays clean). The third bar is the
head retrained with corrupted pictures (section 7.4), which needs no world model.

![Head, world-model choice and retrained head under a corrupted frame 0](worldnav/docs/imagine_robust.png)

| Clips | Frame 0 | Head's decision | World model picks (goal picture) | Head trained with corrupted pictures | Best of the 8 |
|---|---|---|---|---|---|
| HuRoN + RECON + SCAND (96) | clean | 39.7 | **42.1** | 38.8 | 60.9 |
| | noise σ 25 | 37.9 | 36.5 | **39.8** | 58.2 |
| | JPEG quality 10 | 38.3 | 34.9 | **39.8** | 58.1 |
| TartanDrive (32) | clean | 62.0 | 57.6 | **62.5** | 74.0 |
| | noise σ 25 | 51.0 | 44.8 | **55.2** | 66.1 |
| | JPEG quality 10 | 45.2 | 42.9 | **59.7** | 60.9 |
| All five sources (160) | clean | **42.7** | 40.8 | 42.1 | 61.5 |
| | noise σ 25 | 39.1 | 35.3 | **41.1** | 58.1 |
| | JPEG quality 10 | 38.1 | 33.0 | **42.5** | 56.2 |

- **The world model's gain does not survive a corrupted picture.** On the sources where it helped
  with a clean frame (+2.3 here, +3.3 on the larger sample above), it is 1.4 below the head under
  noise and 3.4 below under JPEG, even though it is handed a clean goal picture.
- **It is the more fragile of the two.** Over all sources the head loses 3.6 points under noise; the
  world model's choice loses 5.5.
- **Training with corrupted pictures is the fix that works.** The retrained head is the best of the
  three in every corrupted row, and on TartanDrive under JPEG it nearly reaches the best of the
  original head's 8 candidates (59.7 against 60.9).
- With 32 clips per source and one noise draw, differences of one or two points are not separable;
  the direction is the same in all six corrupted rows.

![The world model imagines a different place from a noisy frame 0](worldnav/docs/imagine_robust.gif)

*Why it fails. GoStanford, a hallway, with noise (σ 25) on frame 0. The film opens on the noisy input.
From it the world model imagines outdoor vegetation for every path, so every imagined view is equally
far from the recorded frame (LPIPS about 0.82) and it can no longer tell a good path from a bad one.
The paths themselves differ a lot: the CMM head overshoots the stop (score 5), the head trained with
corrupted pictures stops where the recording does (score 83).*

Regenerate: `python -m worldnav.imagine --robust --clips 32`.

Because the world model was trained on the raw source datasets, it is analysis only: under rule 4 it
must not feed a submitted model, and it does not.

### 7.2 Corrupted pictures and instructions

Every held-out picture, or every instruction, is corrupted, re-encoded and scored. Nothing is retrained.

![Held-out estimate under 13 corruptions](worldnav/docs/robustness.png)

- **Lighting barely matters**: half or one-and-a-half times the brightness moves the CMM model by
  +0.15 and −0.61.
- **The instruction is really used.** Removing it costs 4.80; giving another episode's instruction
  costs 7.18; swapping the words *left* and *right* costs 7.17 and flips the side of 71% of the
  decisions that turn. Typos in 20% of the words cost 1.03.
- **The weak point is heavy pixel noise on TartanDrive.** Under Gaussian noise (σ 25) and JPEG
  quality 10 the CMM model loses 14.7 and 18.6 points on TartanDrive (the GRU 6.2 and 10.4) and only
  1.4 and 2.5 in-domain. The CMM is ahead of the GRU clean and under 11 of the 13 corruptions, and
  behind under these two: it leans harder on the picture, which is what makes it better clean and
  more fragile when the picture is destroyed. Section 7.4 fixes this.

### 7.3 Unseen drives, unseen days, unseen robots

The dev protocol holds out clips, not drives: 88% of the held-out TartanDrive clips have a neighbour
from the same drive in training. So we retrained both cores under harder protocols and scored the
held-out clips of the source that became new.

![Score on a source when it is new to the model](worldnav/docs/ood.png)

| What is new | CMM familiar | CMM new | GRU familiar | GRU new |
|---|---|---|---|---|
| TartanDrive, unseen drives | 65.3 | **63.6** | 62.9 | 62.4 |
| TartanDrive, unseen days | 65.3 | **61.4** | 62.9 | 59.1 |
| TartanDrive, never trained on | 65.3 | **24.5** | 62.9 | 19.9 |
| RECON, never trained on | 40.7 | **27.1** | 38.5 | 15.9 |
| GoStanford, never trained on | 35.2 | **21.1** | 35.3 | 20.3 |
| HuRoN, never trained on | 39.8 | 30.7 | 36.8 | 30.8 |
| SCAND, never trained on | 48.8 | 25.3 | 49.2 | **34.1** |

"Familiar" is the same source under the dev protocol. One seed per run; the unseen-drive and
unseen-day rows hold out different clips than the dev protocol, so read those two as approximate.

- **A new drive costs little, a new day more.** The CMM model loses 1.7 points on drives it never
  saw and 3.9 on days it never saw, and stays ahead of the GRU in both.
- **A new robot is not zero-shot for either core.** With a whole source removed the score falls to
  21–31. One frame does not tell a model how far this robot travels per step; that scale is learned
  per platform.
- **Between the cores the zero-shot picture is mixed**: the CMM is clearly better on TartanDrive and
  RECON, level on GoStanford and HuRoN, and clearly worse on SCAND.

### 7.4 Fixing the weak point: training with corrupted pictures

Section 7.2 localised the fragility: destroyed pixels on TartanDrive. The fix is a training-time
one. In half of the batches every picture is replaced by a corrupted copy (Gaussian noise σ 5–40,
JPEG quality 5–40 or blur σ 1–3, encoded once and cached); the instruction, the head and the recipe
are unchanged (`--augment 0.5`, model `c_aug`).

![The same test for the model trained with corrupted pictures](worldnav/docs/robustness_aug.png)

| Held-out estimate | CMM (`c_mir`) | CMM trained with corrupted pictures (`c_aug`) |
|---|---|---|
| Clean | 50.29 | 50.20 |
| Gaussian noise σ 25 | 42.98 (−7.31) | **49.16** (−1.05) |
| JPEG quality 10 | 40.63 (−9.66) | **49.14** (−1.06) |
| Gaussian blur σ 2 px | 47.30 (−2.99) | **49.82** (−0.39) |
| Grayscale (never trained on) | 48.29 (−2.00) | **49.45** (−0.75) |
| Camera shifted 10% (never trained on) | 48.65 (−1.64) | 48.60 (−1.60) |
| Quarter blacked out (never trained on) | **46.28** (−4.01) | 45.08 (−5.12) |

- **The weak point closes at no clean cost.** The loss under heavy noise and JPEG shrinks from 7–10
  points to about 1, and on TartanDrive from 14.7 and 18.6 points to 1.9; the clean score moves by 0.09.
- **It transfers to one corruption it never saw and not to another.** Grayscale improves; a blacked
  out quarter gets slightly worse. Occlusion is a different failure and would need its own augmentation.
- The instruction tests are unchanged within about a point (left/right swap: −7.57 against −7.17).

`c_aug` is a post-deadline analysis model under the dev protocol. It is not part of the submission.

```bash
python -m worldnav.train --name c_aug --mirror --memory 0 --handover 0 --epochs 10 --augment 0.5
python -m worldnav.robust --runs c_mir c_aug --out robustness_aug
bash worldnav/ood.sh cmm && bash worldnav/ood.sh gru && python -m worldnav.ood   # 16 trainings -> worldnav/docs/ood.json, ood.png
python -m worldnav.robust --runs c_mir c_gru                     # -> worldnav/docs/robustness.json, robustness.png
python -m worldnav.imagine --cmm c_mir --gru c_gru               # -> worldnav/docs/imagine*.json, imagine*.png, imagine_*.gif (setup in the file's header)
python -m worldnav.test_worldnav                                 # CPU checks: clip rule, left/right swap, metric, fold protocols
```

## 8. Biologically plausible parts, adapted from our WACV 2027 paper

Our WACV 2027 paper [*Same States, Different Choices*](https://github.com/MuhammadHakami/human_rat_choices)
trains identical visual agents on the recorded choices of people and rats in the same mazes, and
studies what the choices do to transfer, forgetting and the vision-language-action geometry of the
agents, with brain-like circuits as learners. This section carries its parts over to this model and
compares them with the plastic recurrent cells of a second line of work. All of it was run after the deadline and none of it is in the submitted model.

### 8.1 Rosetta geometry: where the action lives

The paper's Rosetta analysis describes the same moment in several modalities and asks which of them
share a geometry (linear CKA; 1 = the same, 0 = unrelated). Here the moment is the start of a
held-out episode (4,503 episodes), and the modalities are the picture (DINOv2 class token), the
instruction (BGE embedding), the head's hidden state at tick 0 (after reading both, before it has
moved) and the recorded path. CKA is computed inside each source and averaged over the five, so
"which robot is this" cannot produce the result.

![Linear CKA between image, text, hidden state and action](worldnav/docs/rosetta.png)

- **The picture and the instruction say almost nothing linear about the action** (CKA 0.04 and 0.03;
  shuffled rows give 0.00). The paper found the same for its maze agents (image to action 0.09).
- **The head's state is closer to the action than either input** (CMM 0.12, GRU 0.10). The ordering
  is the paper's (hidden to action 0.58 there); the value is much lower here, because one frame and
  one sentence leave most of a real route open.
- **The two cores build similar states** (CKA 0.68), and the GRU's stays closer to the picture
  (0.51 against 0.43).

![What a linear probe reads of the action from each modality](worldnav/docs/rosetta_probe.png)

| Ridge probe, R² on held-out trajectories | Picture | Instruction | Both | Hidden (CMM) | Hidden (GRU) |
|---|---|---|---|---|---|
| The move (position after 1 s) | 0.05 | 0.04 | 0.06 | **0.18** | 0.17 |
| End point | 0.01 | 0.07 | 0.08 | **0.16** | 0.15 |
| Path length | 0.03 | 0.09 | 0.10 | 0.11 | 0.10 |
| Number of poses (when to stop) | 0.02 | 0.09 | 0.09 | 0.09 | 0.08 |

- **One view predicts the move, not the route**, the paper's headline for this analysis: the picture
  reads the first second (0.05) better than the end point (0.01). The route is in the instruction
  (0.07 to 0.09 for end point, length and stop time).
- **The head turns both into a plan for where to go:** its state triples the picture-plus-instruction
  probe for the move and doubles it for the end point.
- **When to stop is not in the starting state.** For path length and number of poses the hidden
  state reads no more than the instruction alone. The timing is decided tick by tick, which is the
  job of the clock of section 4.
- All of these R² are low: most of a recorded path cannot be read linearly from its start.

![How much of the hidden geometry survives a corrupted picture](worldnav/docs/rosetta_robust.png)

**The geometry also explains the robustness results of section 7.** A corrupted picture moves the
DINOv2 class token itself (CKA with its clean self 0.76 under noise, 0.77 under JPEG, 0.86 under
blur). The CMM head amplifies that shift (0.58, 0.55, 0.64), the GRU roughly passes it on
(0.74, 0.71, 0.75), and the CMM trained with corrupted pictures reduces it (0.80, 0.76, 0.84).
For these three models that is the order of their scores under corruption in sections 7.2 and 7.4;
section 8.4 shows where the measure stops being a guide.

### 8.2 A mushroom-body code between the backbone and the head

The paper's brain-like learners keep what they learn behind a mushroom-body code: a fixed, sparse,
random expansion onto many Kenyon cells, a winner-take-all that leaves few of them active, and a
readout that is the only part that learns. `model.KenyonCode` puts that code between the backbone
and the head (`train.py --kenyon 1`, off by default): every context token is spread onto 4,096 cells
that each read 7 of its 384 inputs through wiring that is never trained, the most active 5% keep
their activity, and a learned readout hands the result to the core. The head then sees the picture
and the instruction only through this code. A second variant (`--kenyon 2`) adds the paper's
active-dendrite mechanism (Iyer et al. 2022): each cell has four fixed random dendritic segments
that read the mean context token, and the best-matching segment scales the cell's drive before the
winner-take-all.

![The Kenyon-code heads under corrupted pictures and instructions](worldnav/docs/robustness_kenyon.png)

| Held-out estimate | CMM (`c_mir`) | + Kenyon code (`c_kc`) | + active dendrites (`c_kcd`) |
|---|---|---|---|
| Clean | 50.29 | 50.28 | 49.79 |
| Gaussian noise σ 25 | 42.98 | **44.54** | 43.87 |
| JPEG quality 10 | 40.63 | **42.20** | 42.05 |
| Gaussian blur σ 2 px | 47.30 | **48.10** | 47.40 |
| Camera shifted 10% sideways | 48.65 | **49.06** | 47.87 |
| Quarter of the picture blacked out | **46.28** | 42.22 | 41.30 |
| Left and right swapped in the instruction | 43.12 | 42.75 | 42.88 |

- **The sparse code costs nothing on clean pictures** (50.28 against 50.29), although 4,096 cells
  with fixed wiring now sit between the backbone and the head.
- **It recovers part of the pixel-corruption loss without ever seeing a corrupted picture:** +1.6
  under noise and under JPEG. The gain is all on TartanDrive (+4.9 and +5.5 there); in-domain it is
  1.2 to 1.6 lower.
- **It makes occlusion worse** (−4.1, and −6.9 on TartanDrive). A plausible reading, not tested: a
  winner-take-all is stable when every input moves a little and unstable when a block of inputs is
  replaced outright.
- **Active dendrites do not help here:** lower on clean pictures and no better under corruption.
- **The prior is much weaker than the data.** Training with corrupted pictures (section 7.4) reaches
  49.16 and 49.14 under noise and JPEG; the Kenyon code closes about a fifth to a quarter of that gap.

One seed per model, so gaps under about a point should not be read as differences.

### 8.3 Plastic recurrent cores (SakanaAI/plastic-rnns)

[*Differentiable Plastic Recurrent Neural Networks*](https://github.com/SakanaAI/plastic-rnns) gives
recurrent cells fast weights that change inside an episode, a second biologically motivated kind of
memory. Three of its cells were put in as the core of our head (`train.py --core prnn|ctm|pctm`),
trained with exactly the recipe of the CMM and GRU models of section 6:

- **Plastic RNN:** a Hebbian trace added to the recurrent weights (Miconi et al. 2018).
- **CTM:** the Continuous Thought Machine cell, without plasticity. It is the control for the next one.
- **Plastic CTM:** the same cell with its neural synchrony used as fast weights, the paper's own model.

Each cell reads the tick input plus attention over the context tokens, as the GRU control does. Their
fast weights are width × width per episode, so they run at width 256 (the CMM and GRU at 384), with a
linear layer to the head's width. The repository releases no weights, so they are trained here like
the CMM. A fourth cell (STPN) ran out of GPU memory on the shared card and was not evaluated.

### 8.4 Cross comparison: every core and neck variant

Same data, same recipe, same decision rule, no retrieval, one seed per model. Held-out estimate on
clean pictures and with a corrupted picture; the last two columns are the Rosetta numbers of 8.1.

![Every core and neck variant, clean and with a corrupted picture](worldnav/docs/cores.png)

| Model | Trained weights | In-domain | TartanDrive | Clean | Noise σ 25 | JPEG q 10 | Blur σ 2 | Left/right swapped | Hidden to action (CKA) | Geometry kept under noise |
|---|---|---|---|---|---|---|---|---|---|---|
| **CMM core** (`c_mir`, the submitted kind) | 7.2M | 39.03 | 64.33 | **50.29** | 42.98 | 40.63 | 47.30 | 43.12 | 0.12 | 0.58 |
| GRU control (`c_gru`) | 6.8M | 37.77 | 61.21 | 48.20 | 44.40 | 42.74 | 45.89 | 42.07 | 0.10 | 0.74 |
| CMM + corrupted-picture training (`c_aug`) | 7.2M | 39.28 | 63.83 | 50.20 | **49.16** | **49.14** | **49.82** | 42.63 | **0.13** | **0.80** |
| CMM + Kenyon code (`c_kc`) | 8.7M | 38.68 | **64.75** | 50.28 | 44.54 | 42.20 | 48.10 | 42.75 | 0.10 | 0.44 |
| CMM + Kenyon code + active dendrites (`c_kcd`) | 8.7M | 39.16 | 63.05 | 49.79 | 43.87 | 42.05 | 47.40 | 42.88 | 0.10 | 0.44 |
| CTM (`c_ctm`) | 5.9M | 38.31 | 62.37 | 49.01 | 45.13 | 44.38 | 46.41 | **43.72** | 0.11 | 0.67 |
| Plastic CTM (`c_pctm`) | 6.1M | 38.14 | 63.07 | 49.23 | 43.40 | 42.68 | 47.13 | 43.45 | 0.11 | 0.65 |
| Plastic RNN, Hebbian (`c_prnn`) | 5.9M | 37.81 | 63.78 | 49.37 | 43.35 | 42.66 | 47.36 | 43.56 | 0.10 | 0.61 |

- **On clean pictures the CMM core is still the best core** (50.29). The three plastic-rnns cores
  land between it and the GRU (49.0 to 49.4 against 48.20), at a smaller width.
- **Plasticity itself did not help here.** Plastic CTM against the same cell without plasticity:
  +0.2 on clean pictures, which one seed cannot separate, and −1.7 under noise and under JPEG.
- **The best clean core is the most fragile one.** Under noise and JPEG the CMM core is last of the
  eight; the plain CTM is the most robust core (45.13 and 44.38).
- **No architecture comes close to training on corrupted pictures.** `c_aug` is 4 to 5 points above
  every other model under noise and JPEG and loses nothing on clean pictures.
- **The Kenyon code is the only architectural change that keeps the CMM's clean score and adds
  robustness** (+1.6 under noise and JPEG), with the occlusion cost shown in 8.2.
- **The geometry measure of 8.1 does not rank everything.** It orders the CMM, the GRU and the
  retrained CMM as their scores under noise do, but the Kenyon heads keep the least of their hidden
  geometry (0.44) and still score above the CMM under noise. A sparse code changes which cells are
  active when the picture changes, and the readout absorbs it.

#### The same clip through every model

Tables hide what a decision looks like. Below, every model decides on the same held-out clip. The
clips were chosen by a rule that favours no model: of 240 held-out clips, the one per domain on which
the eight clean scores differ most. Each panel shows the recorded path in black and one model's
decision, all at one scale; the left column shows the recorded frames and the picture the models got.

![All eight models on one in-domain clip, clean frame 0](worldnav/docs/cores_indomain_clean.gif)

*GoStanford, indoor, 21 recorded poses: "turn right, continue straight, turn right again, then turn
left". Only the Plastic RNN follows the first bend to its end (score 71); the CMM, the GRU and the
retrained CMM bend too little (24 to 29); three models turn left and score 0.*

![The same clip when frame 0 is noisy](worldnav/docs/cores_indomain_noise.gif)

*The same clip with Gaussian noise (σ 25) on frame 0. The decisions change for most models: the GRU
and the retrained CMM now take the bend (49 and 44), the Plastic RNN loses half its score (34), and
the two CTM cores still turn left (0).*

![All eight models on one TartanDrive clip, clean frame 0](worldnav/docs/cores_tartan_clean.gif)

*TartanDrive, 20 recorded poses: "drive straight along the muddy track and stop after clearing the
water". Every model drives roughly straight; the scores (30 to 83) are decided mostly by where each one stops.
This is the timing problem of section 1 on a single clip.*

![The same TartanDrive clip when frame 0 is noisy](worldnav/docs/cores_tartan_noise.gif)

*With noise on frame 0 the stops move again, and not always for the worse (the Kenyon head goes from
30 to 82, the Plastic RNN from 78 to 59).*

One clip is an example, not a ranking: decisions are sampled, and on a single clip noise can raise a
score as easily as lower it. The ranking is the table above, which is measured over the whole held-out sets.

### 8.5 What else in the paper could carry over

| Part of the paper | Here |
|---|---|
| Rosetta geometry of vision, language and action | done, 8.1 |
| Mushroom-body code (Kenyon cells), active dendrites | done, 8.2 |
| Memory over time with a CMM | already the core of this model (section 4) |
| Latent-cause gate that protects an old goal while a new one is learned | not tested: this model is trained once, offline; the nearest question here is an unseen robot (section 7.3) |
| Three-factor learning rule with awake replay | not applicable as is: it needs a reward during the episode, and a test episode here is one picture and one sentence |
| Hippocampal goal map on the agent's place belief, inhibition of return | not applicable: they need repeated visits to the same place inside an episode |

### 8.6 Every model's state in one shared text space (Platonic Reasoning)

Sections 8.1 to 8.4 compare what the models **do**. This one shows what their states **say**, tick by
tick, in one space that is the same for all of them. It follows
[Platonic Reasoning](https://github.com/galilai-group/platonic-reasoning): a frozen encoder, a text
encoder trained on text alone (their Platonic JEPA,
[`platonic-jepa-wiki-bert-l`](https://huggingface.co/galilai-group/platonic-jepa-wiki-bert-l)) and
**one linear map** between the two, fitted on a few pairs; what the map gives is read as its nearest
sentence.

- **Frozen encoder:** each head's core. Its state at tick t is the input. No model is retrained.
- **Sentences:** seven descriptions of the next second, such as *"The robot keeps moving and turns to
  the right."*, *"The robot goes straight ahead and comes to a stop within a second."* and
  *"The robot has stopped and stays where it is."*
- **Pairs:** 400 per sentence (2,800), each a state along a recorded held-out path and the sentence
  that describes the next second of that path. Every model gets the same pairs and its own map.
- **Reading:** on 240 other held-out clips, along the recorded path (the table's first two columns)
  and along each model's own decision (the films and the other columns).

The models are grouped as **baseline** (the GRU control) and **biologically plausible** (the CMM core
with its learned clock, the two Kenyon-code necks, and the three plastic-rnns cores).

#### A hard decision: four instructions in one sentence

![Every model's state in words on a multi-turn indoor clip](worldnav/docs/platonic_indomain.gif)

*GoStanford, the in-domain clip of 8.4. Top tape: the recorded path in words (right, right again,
then left, then stop). Each row: one model's path from above and the tape of what its state says
about the next second, at the tick it says it. Left: all seven states at this tick in the text
plane; the ring is the recorded path.*

- **The wrong decision is readable at tick 1.** The CTM and the Plastic CTM say "turns to the left"
  from the second tick while the recorded path says right; they turn left and score 0.
- **The Plastic RNN says "right" for 13 ticks and is right** (score 71), then stops 1.75 s early
  without its state ever saying that a stop is coming.
- **The Kenyon head says "stop within a second" for ten ticks before it stops**, and the head with
  dendrites says "stopped" from tick 9 while it keeps moving: on this clip their states are ahead of
  their actions.
- **The GRU control stops on time, but its state says "keeps moving and turns to the left"** at the
  tick it stops. The CMM core's last state says "stopped".

#### A hard timing: drive straight, stop after the water

![Every model's state in words on a TartanDrive clip](worldnav/docs/platonic_tartan.gif)

*TartanDrive, the clip of 8.4. Almost every state says "straight"; the rows differ in when the shading
(the stop is within a second) starts and where the bar (the model stops) falls against the grey line
(the recorded stop).*

- **The head with Kenyon code and dendrites reads almost like the recording**: straight for 14 ticks,
  "stop within a second" for 4, stopped on time (score 70).
- **The CTM and the Plastic RNN stop on time without warning**: their states say "keeps moving" until
  the very tick they stop.
- **The Kenyon head says the stop is near 8 ticks before it stops**, and stops 0.5 s early.

#### Over 240 clips

![What one linear map reads from each model's state](worldnav/docs/platonic.png)

| Model | Group | Which way, read correctly | When it stops, read correctly | Own stop said 0.5 s ahead | Stop said more than 1 s too soon | Stop error, mean (s) | Stop error, mean absolute (s) |
|---|---|---|---|---|---|---|---|
| GRU control | baseline | 61.5 | 56.1 | 62.1 | 16.4 | −2.00 | 2.08 |
| CMM core | biologically plausible | 62.8 | 56.8 | 70.8 | 13.5 | −1.85 | 1.96 |
| CMM + Kenyon code | biologically plausible | 60.6 | **58.4** | **79.6** | 19.7 | **−1.64** | **1.80** |
| CMM + Kenyon code + dendrites | biologically plausible | 62.6 | 57.7 | 74.2 | 19.1 | −1.69 | 1.81 |
| CTM | biologically plausible | **64.3** | 56.4 | 63.3 | 14.6 | −1.81 | 1.93 |
| Plastic CTM | biologically plausible | 63.8 | 57.3 | 63.3 | **11.2** | −1.93 | 2.01 |
| Plastic RNN | biologically plausible | 62.0 | 55.2 | 57.1 | 11.7 | −2.08 | 2.12 |

The first two columns are balanced accuracy in % over 5,504 ticks of recorded paths (three choices
each, chance 33). The next two are shares in % of each model's own decisions. The stop error is the
model's stop minus the recorded stop; these 240 clips are long ones (at least 17 poses).

- **What a state knows is nearly the same for every model.** One linear map reads which way the next
  second goes (61 to 64%) and whether the stop is near (55 to 58%) from the baseline as well as from
  the biologically plausible models. The models differ in what they do with it.
- **The models with the CMM clock announce their own stop.** Half a second before it stops, the CMM
  core's state already says so in 71% of its decisions, against 62% for the GRU, and it says "stop"
  too soon less often (13.5% against 16.4%). The plastic-rnns cores are at 57 to 63%.
- **The Kenyon necks announce most (74 to 80%) and stop the least early**, but they also say "stop"
  too soon most often (19 to 20%), so part of their lead is a lean towards "stop".
- **Every model stops too early on long clips**, by 1.6 to 2.1 s on average. This is the timing
  problem of section 1, now measured per model.
- **The text space hardly tells left from right.** In the Platonic JEPA the "turns to the left" and
  "turns to the right" sentences have cosine 0.95 to 0.97 after centring; the maps still separate
  them, but this is why the text plane of the films is narrow from left to right.
- These are one seed per model and 240 clips: a share of 60 to 80% carries about ±3 points, so the
  GRU-to-CMM gap is indicative and the gap to the Kenyon heads is clearer.

#### Where this points: research directions

None of these was run. Each follows from a number above.

| Direction | What it rests on |
|---|---|
| **Teach the clock in words.** Add "the stop comes within a second" as a training target for the state, or use the map's reading as a prior for the stop head | the stop is linearly readable (55 to 58%) and yet every model stops 1.6 to 2.1 s early on long clips |
| **Use the tape as a monitor of the decision.** Prefer, among the 64 sampled paths, those whose tape agrees with the path and with the instruction; flag a decision whose state says "keeps moving" at its stop | a wrong decision was readable at tick 1 (the CTM cores on the clip above), and unannounced stops are frequent (38% of the GRU's) |
| **A text space that knows left from right.** Search the rewrites the text encoder is trained with (the paper's view search) for ones that separate directions, then put the instruction itself in the same space as the tape | left and right sentences have cosine 0.95 to 0.97 |
| **Combine the parts that each helped.** A CTM core (most robust core, 8.4) with a Kenyon neck (most announced stops) and corrupted-picture training (7.4) | each was tested alone |
| **Give plasticity something to adapt to.** Fast weights were of no use with one picture and one sentence per episode (8.4); test them where new frames arrive during the episode | Plastic CTM against CTM: +0.2 clean, −1.7 under noise |

Regenerate everything in this section:

```bash
C="--mirror --memory 0 --handover 0 --epochs 10"
python -m worldnav.train --name c_kc  $C --kenyon 1 && python -m worldnav.train --name c_kcd $C --kenyon 2
for core in prnn ctm pctm; do python -m worldnav.train --name c_$core $C --core $core; done    # needs external/plastic-rnns
python -m worldnav.robust --runs c_mir c_kc c_kcd --out robustness_kenyon
python -m worldnav.robust --runs c_prnn c_pctm c_ctm --out robustness_plastic --only "Gaussian noise" JPEG "Gaussian blur" "left and right"
python -m worldnav.rosetta --extra c_kc c_kcd c_prnn c_pctm c_ctm       # -> docs/rosetta.json, rosetta*.png
python -m worldnav.robust --compare                                    # -> docs/cores.json, cores.png
python -m worldnav.cores                                               # -> docs/cores_*.gif
python -m worldnav.platonic                                            # -> docs/platonic.json, platonic.png, platonic_*.gif
```

## Reproduce in a few lines

Verified on 2026-12-02: the regenerated file has **15,303 of 15,303 episodes identical** to
submission 1075051 (log in `worldnav/docs/repro/`).

```bash
# 0. code, environment (the four submitted weights are in runs/ of this repository, the submitted file in submission/)
git clone https://github.com/SakanaAI/continuous-memory-machines external/cmm && git -C external/cmm checkout 2bdb6a4d9720aa5014cdb13fc9edcea701952fc7
uv venv --python 3.10 && source .venv/bin/activate && uv pip install -r worldnav/requirements.txt

# 1. data and frozen features: steps 1 and 2 of worldnav/README.md (81 GB download, ~35 GB cache)

# 2. inference from the released weights, then the check against the submitted file (1.3 h on a free GPU, 29 GB GPU memory)
bash worldnav/reproduce.sh
# -> identical episodes 15303/15303; score of regenerated vs submitted 100.00
```

`reproduce.sh` exits non-zero if the regenerated trajectories agree with the submitted ones below
99.00 on the official metric. Retraining from scratch is step 3 of the
[technical reference](worldnav/README.md#reproduce) (four models, 11–22 minutes each); sampling and
training are seeded.

| Step | Runtime | Peak GPU memory |
|---|---|---|
| Training, per model | 11–22 min | 72.9 GB |
| Inference, 15,303 episodes | 1.3 h on a free GPU (3 h when shared) | 29.3 GB |

Hardware: one NVIDIA RTX PRO 6000 Blackwell (96 GB). No external or commercial API is used.

## Repository map

| Path | Contents |
|---|---|
| `worldnav/` | Everything of ours: features, retrieval, head, decision, metric port, training and inference entry points |
| `worldnav/README.md` | Technical reference required for the reproducibility check |
| `worldnav/docs/` | The figures and GIFs on this page and the JSON files with their numbers |
| `runs/*/model.pt` | The four original weights behind submission 1075051 (`mirvlm_all`, `mir_all`, `all_v5_s0`, `all_v5_s1`) |
| `submission/test.zip` | The submitted file (sha256 `edc714e84867b5097ee7d1b6b65f80f028f176a1f4eabf603c2ae913b7455f90`) |
| `external/cmm` | Pinned checkout of the CMM cell (not vendored; see step 0) |
| `external/plastic-rnns` | Checkout of [SakanaAI/plastic-rnns](https://github.com/SakanaAI/plastic-rnns), only needed for the cores of section 8.3 |
| `lcvn-wm/`, `lcvn-ac/`, `lcvn-uni/` | The untouched LCVN baseline code |

## Credits

- LCVN baseline, dataset and the WorldNav track: Dong, Wu et al., *Language-Conditioned World Modeling for Visual Navigation* ([arXiv:2603.26741](https://arxiv.org/abs/2603.26741)).
- Continuous Memory Machine cell: [SakanaAI/continuous-memory-machines](https://github.com/SakanaAI/continuous-memory-machines), commit `2bdb6a4`.
- Frozen encoders: DINOv2, SigLIP2, Qwen3-Embedding, BGE, GTE-ModernBERT, Qwen3-VL (revisions pinned in the technical reference).
