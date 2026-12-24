[简体中文](README.md) | **English**

# HearthPilot

HearthPilot studies Hearthstone 37.2.2 Standard decisions in an offline simulator. It collects self-play trajectories, trains policy and value models with Expert Iteration (ExIt), and compares search variants on matched seeds and both seats.

> The author reached Legend rank using the `v6` model. This repository open-sources the offline simulator, neural search, training and evaluation stack, and the read-only client that uses Hearthstone's official logs to display a floating recommendation overlay. **This project does not include the final input-execution or clicking layer.**
>
> **Demo Video**: [Watch on Bilibili (BV1DnCiz2EYU)](https://www.bilibili.com/video/BV1DnCiz2EYU/)

## Architecture

~~~mermaid
flowchart LR
    W[".NET 10 search worker<br/>SabberStoneCore + HsSim"] <-->|"Binary TCP: states, policy, value"| G["Python inference server<br/>PyTorch BF16 + CUDA Graph"]
    W --> R["Self-play rollout shards"]
    R --> T["ExIt trainer<br/>AutoStoneNet entity/history Transformer<br/>eot_mask_version=3"]
    T --> C["Model checkpoints"]
    C --> G
~~~

The worker enumerates legal moves, samples hidden information, and simulates candidate continuations. Gumbel Sequential Halving (`search_mode=gumbel`) allocates the search budget across promising root actions. EV Rerank (`ev_rerank_top=N`) can re-score the top candidates by expected value. The server evaluates batched states and actions. ExIt trains against search-improved policy targets and simulated outcomes. The offline JSON decision API accepts externally provided game-state snapshots and can be exercised with a mock binary server.

## FasterStone High-Speed Offline Simulator

FasterStone includes the Patch 37.2.2 hotfix **Build 260747** (2026-12-16), which raised the cost of Arcane Seal (`BE_EVENT_106`) from 4 to 5 Mana. The Standard catalog also includes the updated Chef Druid (主厨德) deck list.

The simulator now handles a missing `CapturedCard` safely, and `LethalSolver` includes Old God damage in its upper bound for lethal searches. When ranking four-way choices, the advisor considers follow-up activations of C'Thun on the board. It also evaluates whether to Rewind.

FasterStone is based on KeyStarr/SoloStone `8f58654` (Patch 37.0.0), which descends from HearthSim/SabberStone (AGPL-3.0). It adds 37.2.2 cards, C'Thun and Old God rules, offline random-generation pools, and a [52-deck Standard catalog](exp/standard-decks-v3722.json).

Through lossless offline simulation optimizations—including copy-on-write cloning, lazy state borrowing, and search-branch caching—FasterStone achieves ~6.65× Beam EV and ~6.8× Gumbel speedups with zero parity diffs against the unoptimized engine.

## Setup and verification

Install a .NET 10 SDK at version 10.0.402 or newer, Python 3.10 or later, and Node.js for the protocol smoke. The engine SDK configuration is in [global.json](fasterstone/global.json). Run the commands from the checkout root.

~~~sh
python -m pip install -r requirements.txt
dotnet build exp/Experiment.csproj -c Release
dotnet build fasterstone/tests/engine-proof/EngineProof.csproj -c Release
dotnet run --project fasterstone/tests/engine-proof/EngineProof.csproj -c Release --no-build -- --b13-tag-isolation-only
dotnet run --project fasterstone/tests/engine-proof/EngineProof.csproj -c Release --no-build -- --retail-3722-only
dotnet exp/bin/Release/net10.0/Experiment.dll advisor-live-smoke
dotnet exp/bin/Release/net10.0/Experiment.dll mulligan-sampling-verify
dotnet exp/bin/Release/net10.0/Experiment.dll autostone-beam-ev-verify
node exp/tests/autostone-protocol-smoke.cjs dotnet exp/bin/Release/net10.0/Experiment.dll --offline-json
python -m pytest exp/test_autostone_fast_inference.py exp/test_train_autostone.py
python -m unittest discover -s client/tests -v
~~~

The focused EngineProof check verifies simulator tag isolation without external fixtures. The default suite requires additional upstream fixtures. `advisor-live-smoke` exercises synthetic game-state snapshots offline.

The experiment defaults to the bundled `fasterstone/` tree. Use `-p:FasterStone=/path/to/fasterstone` to override it. The legacy `-p:SoloStone=...` option still works when `FasterStone` is unset. The fixture-backed cases in the stable-inference and clock tests skip when their inputs are absent. Set `AUTOSTONE_R11_ROOT` to the R11 fixture directory and `AUTOSTONE_CLOCK_TEST_CKPT` to the optional R5 checkpoint to enable those cases.

## Live Advisor Client

Install the dependencies, build `Experiment.dll`, and place the verified `hearthpilot-r12a-eotv3-mild-18k.pt` checkpoint in `checkpoints/`. Start the overlay from the repository root.

~~~sh
python client/overlay.py
~~~

The overlay reads `client/config.example.json` by default. To customize the settings, copy it to `client/config.json` with `copy client\config.example.json client\config.json` in Windows Command Prompt or `cp client/config.example.json client/config.json` on macOS. See the [read-only client guide](client/README.en.md) for log setup, hotkeys, and the decision protocol.

## Models and rollout data

Download checkpoints and `SHA256SUMS.txt` from GitHub Releases and verify the SHA-256 digests before loading:

- **`V7` Release (recommended, `S8` heterogeneous dual-architecture ensemble)**: download `hearthpilot-v7-s8-checkpoints.zip` (all 8 frozen `.pt` weights plus `tokenizer.json`) and `SHA256SUMS.txt`, then extract it at the repository root to populate `checkpoints/v7/...`. Run directly with `python exp/autostone_advisor_bridge.py --v7 --worker exp/bin/Release/net10.0/Experiment.dll` (see [`exp/v62/README.md`](exp/v62/README.md)).
- **`V6` Release (single-model AutoStoneNet & baseline)**: place the following checkpoints under `checkpoints/`:

| Asset | Purpose |
| --- | --- |
| `hearthpilot-r12a-eotv3-mild-18k.pt` | Mask-v3 checkpoint with mild training regularization |
| `hearthpilot-r12-eotv3-18k.pt` | Mask-v3 reference checkpoint |
| `hearthpilot-v6-3722-baseline.pt` | Frozen 37.2.2 evaluation baseline |
| `card_text_emb_256.json` | Optional card text vectors for training or vocabulary expansion |

Put the optional card vectors at `exp/runs/v82-assets/card_text_emb_256.json` for the default behavior-cloning lookup, or supply their path via `bc --embeddings` or `exit --expand-vocab-embeddings`. Released checkpoints already contain their embedding weights.

Start inference in one terminal.

~~~sh
python exp/autostone_gpu_server.py --port 8765 --device cuda --bf16 --fast-sampling --ckpt0 checkpoints/hearthpilot-r12a-eotv3-mild-18k.pt --ckpt1 checkpoints/hearthpilot-v6-3722-baseline.pt
~~~

Use a CUDA-enabled PyTorch build compatible with your driver for the CUDA BF16 and CUDA Graph fast path. For eager inference, use `--device cpu` or try `--device mps` on an Apple Silicon Mac with an MPS-enabled PyTorch build. Omit `--bf16` and `--fast-sampling` on those backends. The server listens on loopback.

In a second terminal, generate a small pair-seeded self-play shard and train one ExIt iteration. Increase the seed count and shard count for a research run.

~~~sh
mkdir data
mkdir data/rollouts
dotnet exp/bin/Release/net10.0/Experiment.dll autostone-rollout model=gpu:127.0.0.1:8765/0 opp_model=self decks=exp/standard-decks-v3722.json first=6900000 seeds=8 workers=2 group_k=4 rollout_k=16 search_mode=gumbel out=data/rollouts/selfplay.jsonl
python exp/train_autostone.py exit --init checkpoints/hearthpilot-r12a-eotv3-mild-18k.pt --offline-dirs data/rollouts --out data/exit-v3 --device cuda --bf16 --iterations 1 --mask-eot-dead-features --eot-mask-version 3
~~~

### Optional cross-game batching and Windows shared memory

The default is synchronous TCP. For concurrent games in one process, add `--async-batch --fast-batch 512` to the CUDA server above. Add `async_batch=1 async_games=128 target_batch=256 coalesce_us=1500` to `autostone-rollout`, `autostone-duel` or `autostone-fair-label`. The three numeric settings shown are the defaults. `workers` limits concurrent simulation work and `async_games` limits games in flight (1–2048). Each model slot queues policy and value separately. A queue flushes when it reaches its target (1–1024 rows), its timer expires or all active games are waiting for inference.

On a single Windows machine, add `--enable-shm` to the server and `ipc=shm slim_wire=1 nn_dedup=1` to the worker. Each channel has two 16 MiB cells. To pack slim frames for history-free models directly into pinned memory, run `python exp/autostone_native_validate.py --build` once in an x64 VS Developer PowerShell using the inference environment. Python decodes frames when the extension is unavailable.

Fast sampling rescores near ties with FP32 CUDA graphs, which can change the top action compared with BF16. For parity tests across concurrency settings, use `--stable-sampling` on the server, `deterministic_search=1` on the worker and fixed seeds and search budgets.

For history-free v3 sampling on Windows, use the following options together to stage columns directly in pinned memory.

| Process | Options |
| --- | --- |
| CUDA server | `--enable-shm --fast-sampling --async-batch --fast-batch 1024 --shm-slots 4 --padded-coarse --fast-dtype fp16` |
| Offline worker | `ipc=shm slim_wire=1 wire_layout=tensor async_batch=1 async_games=512 target_batch=512 nn_dedup=1` |

The defaults remain `wire_layout=slim`, two slots and BF16 for mixed precision. Tensor channels use 2–4 cells of 18 MiB each. Frames exceeding 64 cards, tokens or actions use the original wire format. With `--padded-coarse`, the server groups the in-range rows into one CUDA graph per model and operation and runs oversized rows eagerly. FP16 retains FP32 token projections and final policy scoring, with FP32 recovery for nonfinite outputs. Stable sampling requires BF16 and its original shapes, so it rejects both FP16 and padded coarse execution.

## Paired evaluation

Use the server's two checkpoint slots for a seat-swapped duel. Two hundred seeds produce 400 games. A fixed deck pool, seed window, search budget, and seat assignment make comparisons between arms meaningful. Create the `data/` directory before writing results.

~~~sh
dotnet exp/bin/Release/net10.0/Experiment.dll autostone-duel model=gpu:127.0.0.1:8765/0 opp_model=gpu:127.0.0.1:8765/1 decks=exp/standard-decks-v3722.json first=6800000 seeds=200 workers=4 search_mode=beam_ev lethal_ms=0 out=data/paired.jsonl
python exp/eval_autostone.py --analyze-only data/paired.jsonl
~~~

To measure the bounded prior, add `ev_rerank_top=4 gumbel_scale=0 eot_eval=neural` to the duel in both arms. In the second arm, add `ev_prior_lambda=.002 opp_ev_prior_lambda=0` and change the output to `out=data/paired-prior.jsonl`. Compare the two arms with `python exp/eval_autostone.py --analyze-only data/paired-prior.jsonl --baseline data/paired.jsonl`.

## Evaluation Results

<p align="center">
  <img alt="HearthPilot Elo Ladder (GoldenPilot → v7 Champion)" src="docs/images/elo-ladder-en.svg" />
</p>

| Matchup | Evaluation scope | Win rate |
| --- | --- | --- |
| **v5 vs original GoldenPilot** (SoloStone's built-in heuristic search bot, without a neural network) | Patch 37.0.2, 1,000 paired games. Each of 5 primary Standard decks played 200 seat-swapped games against the 51-deck pool. | **57.39%** vs **51.06%** for the heuristic `GoldenPilot` baseline on the same 5 decks, a net gain of **+6.33 pp** (~**+44 Elo**). |
| **v6 vs v5** (`v6` neural search vs `v5 medium`) | 2,040 paired games across all 51 Standard decks, with 40 seat-swapped games per deck. | **61.67%** (`1,258/2,040`), **61.76%** on valid games, Seat 1 **67.75%** / Seat 2 **55.59%** (**+82.6 Elo** vs `v5`). |
| **v6.1 vs frozen v6-3722** | Patch 37.2.2, C'Thun Druid vs the 51-deck Standard pool.<br>1,600 fresh paired games (`r11b` + bounded prior `λ=0.002`).<br>400 paired games (`hearthpilot-r12a-eotv3-mild-18k`, `λ=0.002`). | **1,600 games**: **56.38%** (`902/1,600`), Seat 1 **58.88%** / Seat 2 **53.88%**.<br>**400 games**: **60.25%** (`241/400`), Seat 1 **64.50%** / Seat 2 **56.00%**. The reference checkpoint `hearthpilot-r12-eotv3-18k` scored **58.00%** (`232/400`). |
| **v7 (`S8`) vs frozen v6-3722** (heterogeneous `V62 + AutoStoneNet` ensemble) | Patch 37.2.2, all 18 Legend decks, virgin blind panel `9600000..9600305` (306 seeds × 4-way cross-mirror = **1,224 games**, 0 errors, `include_privileged=0`, vs frozen `r5-3722 K16 M12`). | **62.09%** (`760/1,224`, 95% CI `[59.68%, 64.50%]`, **+85.7 Elo** vs `v6` / ~**+168 Elo** vs `v5` / ~**+213 Elo** vs `GoldenPilot`). Mirror pairs **195W / 47L / 370T (4.15:1)**, **18/18 decks net positive**, missed free damage (MFD) **0.01% vs 1.12%**. |

In a focused single-deck Egg Warrior evaluation, `v6 vs v5` reached **81.25%** (`325/400`).

## Recent Updates

- Merged the `v7` (`S8` Champion) research and engine stack: Multi-World Value Lab ([`exp/v62_value_lab/`](exp/v62_value_lab/)), heterogeneous `V62 + AutoStoneNet` policy/EOT/SOT/Turn0 routing with checkpoint deduplication (`exp/v62/gpu_server.py`, `exp/v62/goal60_eval.py`, `exp/v62/v7_baseline.json`), safe `CompleteEndTurn` completion and full opponent search isolation, zero-leak fair own-perspective 2-ply search (`reply_mode=ev_reply_own_sot` / `ev_reply_crn`), Assemble (4-option choices + split `comp_role_vocab=9` first/second half roles) / Dark Gift (`DARK_GIFT_ENTITY`) / Bashana Treant (`MEND_046`) offline feature & read-only advisor fixes, and `# Deck ID` deduplication in `client/menu_tracker.py`.
- Merged PRs: #4 keeps awakened native-dormant minions awake in live snapshots; #5 syncs minions captured by live Ectoplasm (`CAP_805t`); #6 enables symmetric four-way duels (`swap_decks=1`); #7 guards against fatigue draw loops in ForagingSlyvern (`BE_859`); #9 adds a lossless search-sampling speedup stack (async cross-game batching, NN dedup, slim/tensor SHM wire, FasterStone fast path, binary shards and an optional Rust + LibTorch CUDA Graph server); #11 honors legal enemy-minion attack targets when a newly played minion gains Rush despite a stale `EXHAUSTED` tag.
- Fixed #2: overload locks are capped at refreshed `BaseMana`. `ClearWeapons` tracks the weapon entity ID, not the hero ID, with snapshot validation. Weapons now support a dynamic `Weapon.HasDeathrattle` override. See `ManaWeaponProof` for regression coverage.
- Fixed #3: once `EndCurrentTaskList` settles, ready Discover, Choose and Mulligan requests can bypass an open `BLOCK_START`. Added a regression test.
- Fixed #8: prevents stale pre-Rewind bracketed `cardId` values in `DebugPrintEntityChoices()` from overwriting updated entity card IDs. Added regression tests.
- #1 (mulligan prior / Firestone): `Turn0Samples` already models Seat 1 (4 cards) and Seat 2 (5 cards), with `mull_draws=16` during search. Fixed-policy B2 vs R1 ablations suggest protecting the `Turn0` head during policy updates helps (~+0.74 to +1.06 pp).

## `v7` Research Progress (`S8` Champion)

**`v7` (`S8` Champion) checkpoints are published on GitHub Releases (`V7`).** Download `hearthpilot-v7-s8-checkpoints.zip` and `SHA256SUMS.txt`, verify the SHA-256 digests, and extract at the repository root (`checkpoints/v7/...`) to run directly with the synced `v7` C# search/feature stack, [`exp/v62/`](exp/v62/), [`exp/v62_value_lab/`](exp/v62_value_lab/), and frozen evaluation manifest [`exp/v62/v7_baseline.json`](exp/v62/v7_baseline.json).

All milestones below were evaluated on the [18-deck Legend catalog](exp/standard-decks-legend18.json) via 4-way cross-mirror matches against frozen `r5-3722 (K16 M12)` (`include_privileged=0`, 0 errors):

| Milestone | Architecture & Search | Panel | Win rate vs frozen `v6-3722` | ΔElo vs `v6` | Cumulative Elo vs `GoldenPilot` |
| --- | --- | --- | ---: | ---: | ---: |
| `v6.2.3 R1` | Text Transformer (`K16 M12`) | `7120` + `7200` (2,448g) | 54.13% | +28.8 | +156 |
| `v6.2.3 VP3` | Shared-trunk Multi-World Value (`K16 M12`) | `7120` (1,224g) | 55.64% | +39.4 | +166 |
| `S4` | CardID Multi-World ensemble + `K48` safe ETC | `7120` (1,224g) | 56.86% | +48.0 | +175 |
| `S5` | Hybrid `V62 + AutoStoneNet v3` policy/value | `7120` (1,224g) | 59.89% | +69.7 | +197 |
| **`v7 (S8)`** | **Dual-Arch Ensemble (`V62 + AutoStoneNet v3` policy/EOT/Turn0) + `K48 M20 EV10×16`** | **Virgin blind `9600` (1,224g)** | **62.09%** `[59.68, 64.50]` | **+85.7** | **+213** |

## `v6.2.3` Research Progress

**Checkpoints are not yet on GitHub Releases.** Only the [Python research code](exp/v62/) and [18-deck Legend catalog](exp/standard-decks-legend18.json) are synced in this repository.

Each panel covers all 18 decks over 306 seeds, with four cross-mirror games per seed against `r5-3722` (1,224 games per arm). K16 and PURE columns compare like with like. Both sides use `K16 M12, λ=0.0` for search unless noted.

### `7120000..7120305`

| Arm | K16 | PURE |
|---|---|---|
| `A1_r1` (R1_pol + R1_val, max_events=128) | **54.33%** [52.06, 56.60] (S1=60.78%, S2=47.88%, p=1.68e-4) | **57.31%** |
| `armB2` (max_events=64) | **51.47%** | **58.74%** [56.43, 61.05] (p=9.31e-14) |

The R1/B2 2×2 policy × value swaps suggest strong synergy in the matched `A1_r1` (54.33% vs `r1p_b2V` 52.29%, `b2p_r1V` 51.23%; `r1p_chV` 52.37%).

| Other K16 arms | λ | Win rate |
|---|---:|---:|
| A0 | 0.002 | 53.51% |
| A5_soup_r1_r2 | 0.002 | 53.59% |
| A7_mgold_ce | 0.0 | 53.68% |
| A8_mgold_sm | 0.0 | 51.14% |
| A2 (S=21) | 0.002 | 52.37% |
| A3b (S=45) | 0.0 | 52.21% |
| A1_r2_ts2 | 0.0 | 51.39% |

One-sided search: R1 K16 vs r5 PURE **72.39%** (+15.07 pp over PURE); R1 PURE vs r5 K16 **33.91%** (r5 gains +23.41 pp, up to +29.71 pp on control archetypes).

### `7200000..7200305`

| Arm | K16 | PURE |
|---|---|---|
| `A1_r1` | **53.92%** [51.42, 56.42] (S1=60.62%, S2=47.22%, p=2.00e-3) | **56.45%** |
| `arm1_cq` (`completed_q` ExIt, fresh EOTs, value_dropout=0.30) | **53.19%** [50.71, 55.66] | **57.64%** [55.32, 59.95] (+1.19 pp) |

Despite record offline EOT BCE/AUC, the policy barely moved (`eval_ref_kl=0.00307`).

Across both panels (612 seeds, 2,448 games), **A1_r1 won 54.13% at K16**. Ongoing work covers cross-model component attribution (policy / EOT / Turn0), deployment-matched collection with `passive_anchor.py` (`record=0, plan_reuse=1`), and unshackled `completed_q` ExIt.

## Repository

| Path | Contents |
| --- | --- |
| `fasterstone/` | Offline simulator, search dependencies, card facts, and engine proofs |
| `exp/` | .NET search, JSON decisions, inference server, trainer, evaluation, and protocol tests |
| `client/` | Official log reader, read-only recommendation overlay, and unit tests |
| [`exp/v62/`](exp/v62/) | `v6.2.3` / `v7` Python research, heterogeneous ensemble inference, evaluation, and collection code |
| [`exp/v62_value_lab/`](exp/v62_value_lab/) | Multi-World Value Lab (CardID / AutoStoneNet / Turn0 value training and tests) |
| `exp/decks/` | Archived deck subsets |
| `tests/r11-speed-client/` | Binary inference client wire fixture |
| `docs/` | Research notes, development plans, and archived benchmark reports |

Use HearthPilot for local simulation, reproducible research, and analysis of authorized data. The author reached Legend with `v6`. The offline simulator, neural search, training and evaluation stack, and read-only overlay for official Hearthstone logs are open source; this project does not include the final input-execution or clicking layer. Respect game rules and platform terms. Hearthstone and Blizzard are trademarks of their respective owners. This independent project is unaffiliated with Blizzard Entertainment.

Thanks to KeyStarr/SoloStone and the HearthSim SabberStone and HearthDb contributors. Attribution and license terms are in [NOTICE](NOTICE) and [LICENSE](LICENSE).

## Community Links

- [LINUX DO](https://linux.do/) — An open, friendly, and technical developer community.

## Star History

<a href="https://www.star-history.com/#AmazingAmbudance/HearthPilot&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=AmazingAmbudance/HearthPilot&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=AmazingAmbudance/HearthPilot&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=AmazingAmbudance/HearthPilot&type=Date" />
 </picture>
</a>
