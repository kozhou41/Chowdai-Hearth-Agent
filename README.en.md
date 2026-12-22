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

Download the three checkpoints and `SHA256SUMS.txt` from GitHub Releases. Place the checkpoints under `checkpoints/` and verify the SHA-256 digests before loading them.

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

## Paired evaluation

Use the server's two checkpoint slots for a seat-swapped duel. Two hundred seeds produce 400 games. A fixed deck pool, seed window, search budget, and seat assignment make comparisons between arms meaningful. Create the `data/` directory before writing results.

~~~sh
dotnet exp/bin/Release/net10.0/Experiment.dll autostone-duel model=gpu:127.0.0.1:8765/0 opp_model=gpu:127.0.0.1:8765/1 decks=exp/standard-decks-v3722.json first=6800000 seeds=200 workers=4 search_mode=beam_ev lethal_ms=0 out=data/paired.jsonl
python exp/eval_autostone.py --analyze-only data/paired.jsonl
~~~

To measure the bounded prior, add `ev_rerank_top=4 gumbel_scale=0 eot_eval=neural` to the duel in both arms. In the second arm, add `ev_prior_lambda=.002 opp_ev_prior_lambda=0` and change the output to `out=data/paired-prior.jsonl`. Compare the two arms with `python exp/eval_autostone.py --analyze-only data/paired-prior.jsonl --baseline data/paired.jsonl`.

## Evaluation Results

| Matchup | Evaluation scope | Win rate |
| --- | --- | --- |
| **v5 vs original GoldenPilot** (SoloStone's built-in heuristic search bot, without a neural network) | Patch 37.0.2, 1,000 paired games. Each of 5 primary Standard decks played 200 seat-swapped games against the 51-deck pool. | **57.39%** vs **51.06%** for the heuristic `GoldenPilot` baseline on the same 5 decks, a net gain of **+6.33 pp**. |
| **v6 vs v5** (`v6` neural search vs `v5 medium`) | 2,040 paired games across all 51 Standard decks, with 40 seat-swapped games per deck. | **61.67%** (`1,258/2,040`), **61.76%** on valid games, Seat 1 **67.75%** / Seat 2 **55.59%**. |
| **Current version vs frozen v6-3722** | Patch 37.2.2, C'Thun Druid vs the 51-deck Standard pool.<br>1,600 fresh paired games (`r11b` + bounded prior `λ=0.002`).<br>400 paired games (`hearthpilot-r12a-eotv3-mild-18k`, `λ=0.002`). | **1,600 games**: **56.38%** (`902/1,600`), Seat 1 **58.88%** / Seat 2 **53.88%**.<br>**400 games**: **60.25%** (`241/400`), Seat 1 **64.50%** / Seat 2 **56.00%**. The reference checkpoint `hearthpilot-r12-eotv3-18k` scored **58.00%** (`232/400`). |

In a focused single-deck Egg Warrior evaluation, `v6 vs v5` reached **81.25%** (`325/400`).

## Repository

| Path | Contents |
| --- | --- |
| `fasterstone/` | Offline simulator, search dependencies, card facts, and engine proofs |
| `exp/` | .NET search, JSON decisions, inference server, trainer, evaluation, and protocol tests |
| `client/` | Official log reader, read-only recommendation overlay, and unit tests |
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
