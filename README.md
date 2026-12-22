**简体中文** | [English](README.en.md)

# HearthPilot

HearthPilot 是面向《炉石传说》37.2.2 标准模式的离线决策研究项目。它在模拟器中采集自博弈轨迹，以专家迭代（ExIt）训练策略与估值模型，并用相同种子、交换先后手的配对对局比较搜索方案。

> **说明**：作者已使用 `v6` 版本模型打上传说。本仓库开源离线模拟器、神经搜索、训练与评测框架，以及通过《炉石传说》官方日志提供建议浮窗的只读客户端。**项目中不包含最终输入执行与点击操作层**。
>
> **演示视频**：[Bilibili 实战演示（BV1DnCiz2EYU）](https://www.bilibili.com/video/BV1DnCiz2EYU/)

## 架构

~~~mermaid
flowchart LR
    W[".NET 10 模拟与搜索进程<br/>SabberStoneCore + HsSim"] <-->|"二进制 TCP：状态、策略、估值"| G["Python 推理服务<br/>PyTorch BF16 + CUDA Graph"]
    W --> R["自博弈轨迹分片"]
    R --> T["ExIt 训练器<br/>AutoStoneNet 实体与历史 Transformer<br/>eot_mask_version=3"]
    T --> C["模型检查点"]
    C --> G
~~~

搜索进程枚举合法动作，采样不可见信息，并在模拟器中推演候选路线。Gumbel Sequential Halving（`search_mode=gumbel`）将搜索预算逐步集中到较有潜力的根动作。EV Rerank（`ev_rerank_top=N`）可按期望价值为排名靠前的候选动作重新评分。推理服务批量计算策略和估值。ExIt 从搜索改进后的策略分布和模拟结果学习。离线 JSON 决策 API 接受外部提供的游戏状态快照，可用模拟推理服务验证。

## FasterStone 离线高速模拟器

FasterStone 已同步 37.2.2 补丁的 **Build 260747** 热修复（2026-12-16），奥术封印（`BE_EVENT_106`）从 4 费调整为 5 费。标准模式牌组库也更新了主厨德的牌表。

模拟器修复了 `CapturedCard` 为空时的异常，`LethalSolver` 在估算斩杀伤害上限时会计入古神伤害。决策助手在四选一时会考虑后续激活场上克苏恩的收益，并评估是否使用回溯（Rewind）。

FasterStone 基于 KeyStarr/SoloStone `8f58654`（37.0.0 补丁），源自采用 AGPL-3.0 的 HearthSim/SabberStone。它加入了 37.2.2 卡牌、克苏恩（C'Thun）和古神规则、离线随机生成卡池，以及 [52 套标准模式牌组](exp/standard-decks-v3722.json)。

通过写时复制克隆、惰性状态借用及搜索分支缓存等一系列无损仿真优化，FasterStone 在保持与原引擎一致性无差异的前提下，将 Beam EV 和 Gumbel 搜索分别提速约 6.65× 和 6.8×。

## 安装与验证

安装 10.0.402 或更新版本的 .NET 10 SDK、Python 3.10 或更新版本，以及协议冒烟测试所需的 Node.js。引擎的 SDK 配置见 [global.json](fasterstone/global.json)。请从仓库根目录执行以下命令。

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

上述 EngineProof 命令验证模拟器内部标签隔离，无需外部夹具。默认完整套件需要额外的上游夹具。`advisor-live-smoke` 使用合成游戏状态快照进行离线验证。

实验项目默认引用随仓库提供的 `fasterstone/`，可通过 `-p:FasterStone=/path/to/fasterstone` 指定路径。未设置 `FasterStone` 时仍兼容旧参数 `-p:SoloStone=...`。稳定推理和时钟测试中依赖外部资源的用例会在资源缺失时跳过。可分别设置 `AUTOSTONE_R11_ROOT` 和 `AUTOSTONE_CLOCK_TEST_CKPT` 以使用 R11 夹具目录和 R5 检查点。

## 实时建议浮窗

安装依赖并构建 `Experiment.dll` 后，将已校验的 `hearthpilot-r12a-eotv3-mild-18k.pt` 放入 `checkpoints/`，然后从仓库根目录启动浮窗。

~~~sh
python client/overlay.py
~~~

浮窗默认读取 `client/config.example.json`。如需自定义配置，可将它复制为 `client/config.json`（Windows 命令提示符用 `copy client\config.example.json client\config.json`，macOS 用 `cp client/config.example.json client/config.json`）。日志配置、快捷键和协议见[只读客户端文档](client/README.md)。

## 模型与自博弈

从 GitHub Releases 下载三个检查点及 `SHA256SUMS.txt`，将检查点放在 `checkpoints/`，并在加载前核对 SHA-256。

| 资源 | 用途 |
| --- | --- |
| `hearthpilot-r12a-eotv3-mild-18k.pt` | 使用轻度训练正则化的 mask v3 检查点 |
| `hearthpilot-r12-eotv3-18k.pt` | mask v3 参考检查点 |
| `hearthpilot-v6-3722-baseline.pt` | 冻结的 37.2.2 评测基线 |
| `card_text_emb_256.json` | 供训练或扩展词表使用的可选卡牌文本向量 |

把可选文本向量放在 `exp/runs/v82-assets/card_text_emb_256.json` 以供行为克隆默认读取，或通过 `bc --embeddings`、`exit --expand-vocab-embeddings` 显式指定。发布的检查点已包含自身的嵌入权重。

在一个终端启动推理服务。

~~~sh
python exp/autostone_gpu_server.py --port 8765 --device cuda --bf16 --fast-sampling --ckpt0 checkpoints/hearthpilot-r12a-eotv3-mild-18k.pt --ckpt1 checkpoints/hearthpilot-v6-3722-baseline.pt
~~~

CUDA BF16 和 CUDA Graph 快速路径需要与驱动匹配的 CUDA 版 PyTorch。常规推理可用 `--device cpu`，也可在安装了支持 MPS 的 PyTorch 的 Apple 芯片 Mac 上尝试 `--device mps`。这两种后端均省略 `--bf16` 和 `--fast-sampling`。推理服务监听回环地址。

在另一个终端生成一份配对种子的自博弈轨迹，并训练一轮 ExIt。正式实验可增大种子数并增加轨迹分片。

~~~sh
mkdir data
mkdir data/rollouts
dotnet exp/bin/Release/net10.0/Experiment.dll autostone-rollout model=gpu:127.0.0.1:8765/0 opp_model=self decks=exp/standard-decks-v3722.json first=6900000 seeds=8 workers=2 group_k=4 rollout_k=16 search_mode=gumbel out=data/rollouts/selfplay.jsonl
python exp/train_autostone.py exit --init checkpoints/hearthpilot-r12a-eotv3-mild-18k.pt --offline-dirs data/rollouts --out data/exit-v3 --device cuda --bf16 --iterations 1 --mask-eot-dead-features --eot-mask-version 3
~~~

## 配对评测

使用推理服务的两个检查点槽位进行先后手互换对局。200 个种子对应 400 局。比较消融组时，固定牌组池、种子范围、搜索预算和先后手设置。写入评测结果前请先建立 `data/` 目录。

~~~sh
dotnet exp/bin/Release/net10.0/Experiment.dll autostone-duel model=gpu:127.0.0.1:8765/0 opp_model=gpu:127.0.0.1:8765/1 decks=exp/standard-decks-v3722.json first=6800000 seeds=200 workers=4 search_mode=beam_ev lethal_ms=0 out=data/paired.jsonl
python exp/eval_autostone.py --analyze-only data/paired.jsonl
~~~

测量有界先验时，两组均在上述对局命令中加入 `ev_rerank_top=4 gumbel_scale=0 eot_eval=neural`。第二组另加 `ev_prior_lambda=.002 opp_ev_prior_lambda=0`，并将输出改为 `out=data/paired-prior.jsonl`。执行 `python exp/eval_autostone.py --analyze-only data/paired-prior.jsonl --baseline data/paired.jsonl` 比较两组。

## 评测进展

| 对比 | 评测范围 | 胜率 |
| --- | --- | --- |
| **v5 vs 原始 GoldenPilot**（SoloStone 内置的启发式搜索机器人，无神经网络） | 37.0.2 补丁，共 1,000 局配对对局。5 套主测标准牌组各与 51 套牌组池进行 200 局先后手互换对局。 | **57.39%**，同 5 套牌组上的启发式 `GoldenPilot` 基线为 **51.06%**，净提升 **6.33 个百分点（+6.33 pp）**。 |
| **v6 vs v5**（`v6` 神经网络搜索对 `v5 medium`） | 覆盖全部 51 套标准牌组，共 2,040 局配对对局，每套牌组 40 局先后手互换对局。 | **61.67%**（`1,258/2,040`），有效对局 **61.76%**，先手 **67.75%**、后手 **55.59%**。 |
| **当前版本 vs 冻结 v6-3722** | 37.2.2 补丁，克苏恩德对 51 套标准牌组池。<br>1,600 局新种子配对对局（`r11b` + 有界先验 `λ=0.002`）。<br>400 局配对对局（`hearthpilot-r12a-eotv3-mild-18k`，`λ=0.002`）。 | **1,600 局**：**56.38%**（`902/1,600`），先手 **58.88%**、后手 **53.88%**。<br>**400 局**：**60.25%**（`241/400`），先手 **64.50%**、后手 **56.00%**。参考检查点 `hearthpilot-r12-eotv3-18k` 为 **58.00%**（`232/400`）。 |

在蛋战单牌组专项评测中，`v6 vs v5` 的胜率为 **81.25%**（`325/400`）。

## 目录

| 路径 | 内容 |
| --- | --- |
| `fasterstone/` | 离线模拟器、搜索依赖、卡牌事实与引擎验证 |
| `exp/` | .NET 搜索、JSON 决策、推理服务、训练、评测和协议测试 |
| `client/` | 官方日志读取、只读建议浮窗及单元测试 |
| `exp/decks/` | 归档的牌组子集 |
| `tests/r11-speed-client/` | 二进制推理客户端的协议夹具 |
| `docs/` | 研究记录、开发计划和归档基准报告 |

本项目用于本地模拟、可复现研究和获授权数据的分析。作者已用 `v6` 打上传说。离线模拟器、神经搜索、训练与评测框架，以及使用官方日志的只读建议浮窗均已开源，项目中不包含最终输入执行与点击操作层。请遵守游戏规则和平台条款。Hearthstone 与 Blizzard 商标归各自权利人所有。本项目独立于 Blizzard Entertainment。

感谢 KeyStarr/SoloStone 和 HearthSim 的 SabberStone、HearthDb 贡献者。参见 [NOTICE](NOTICE) 和 [LICENSE](LICENSE)。

## 友情链接

- [LINUX DO](https://linux.do/) — 新的理想型社区，真诚、友善、团结、专业的技术交流社区。

## Star History

<a href="https://www.star-history.com/#AmazingAmbudance/HearthPilot&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=AmazingAmbudance/HearthPilot&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=AmazingAmbudance/HearthPilot&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=AmazingAmbudance/HearthPilot&type=Date" />
 </picture>
</a>
