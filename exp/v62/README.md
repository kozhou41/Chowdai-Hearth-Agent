# v6.2.3 研究代码

牌组见 [Legend18](../standard-decks-legend18.json)。工作目录由 `HEARTHPILOT_WORK_ROOT` 指定，默认为 `runs`。调用引擎时需在 PATH 中提供 `dotnet`。

| 模块 | 用途 |
|---|---|
| `encoder_v2.py`、`model_v2.py`、`gpu_server.py` | 状态编码、模型定义与批量推理 |
| `collect_search_data.py`、`sibling_fork.py`、`passive_anchor.py` | 采集搜索样本、比较同一状态下的候选分支、记录部署配置下的决策 |
| `train_selfsearch_offline.py`、`train_rl.py` | 离线搜索蒸馏（含 `completed_q` ExIt）与强化学习 |
| `omni_critic.py`、`eot_mask.py` | 全信息价值评估与回合结束（EOT）掩码 |
| `compare_evals.py`、`soup.py` | 配对评测比较与模型权重平均 |

## v7 / S8

`v7_baseline.json` is the frozen S8 manifest. It pins the checkpoints by SHA-256,
the V62 policy and value ensembles, the auxiliary AutoStoneNet weights, the EOT
mask, and the opponent search flags. Download `hearthpilot-v7-s8-checkpoints.zip`
and `SHA256SUMS.txt` from the GitHub `V7` Release, verify the SHA-256 digests,
and extract into the repository root (or `HEARTHPILOT_WORK_ROOT`, default: `runs`)
to populate `checkpoints/v7/...`.

The mixed TCP server (`gpu_server.py`) combines V62 policy logits with the
auxiliary AutoStoneNet policy and blends AutoStoneNet value estimates with the
V62 value ensemble. EOT-only value mode and separate start-of-turn (SOT) and
opening (Turn0) auxiliary routes are available per model slot. Models that use
eight component roles fold the new second-half role into the legacy role;
nine-role checkpoints keep it distinct.

From the repository root:

```sh
python -m exp.v62.goal60_eval --ckpt learner.pt --opp-preset v7 --out-dir runs/goal60
python -m exp.v62.collect_v7_data selfplay --first 6800000 --seeds 10 --out-dir runs/v7-selfplay
python -m exp.v62.collect_v7_data multiworld --first 6810000 --seeds 10 --out-dir runs/v7-multiworld
python exp/autostone_advisor_bridge.py --v7 --worker path/to/Experiment.dll
```

Use `--opp-preset r5-3722` for the legacy opponent. Evaluation and collection
require a compatible experimental engine (`--engine-dll` overrides the default);
the advisor requires a worker with `autostone-advisor-serve`. The advisor
only returns advice. For a custom hybrid, use `--v62` with the bridge's
`--v62-policy-ensemble`, `--v62-value-ensemble` and `--v62-aux-autonet-*` flags.

`exp/v62_value_lab` contains EOT and on-policy corpus builders, multiworld
collection and packing, value and policy trainers, fused embeddings, and
checkpoint averaging. Use `python -m exp.v62_value_lab.<module> --help` for
inputs and outputs. The collector rejects frozen held-out seed intervals, and
AutoStone `bc` also keeps the public development seed range below 7,000,000.
