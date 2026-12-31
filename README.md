**简体中文** | [English](README.en.md)

# HearthPilot

HearthPilot 是面向《炉石传说》37.2.2 标准模式的离线决策研究项目。它在模拟器中采集自博弈轨迹，以专家迭代（ExIt）训练策略与估值模型，并用相同种子、交换先后手的配对对局比较搜索方案。

> **说明**：作者已使用 `v6` 版本模型打上传说。本仓库开源离线模拟器、神经搜索、训练与评测框架，以及通过《炉石传说》官方日志提供建议浮窗的只读客户端。**项目中不包含最终输入执行与点击操作层**。
>
> **演示视频**：[Bilibili 实战演示（BV1DnCiz2EYU）](https://www.bilibili.com/video/BV1DnCiz2EYU/)

## 评测进展

<p align="center">
  <img alt="HearthPilot Elo 天梯进展图（GoldenPilot → v7.1）" src="docs/images/elo-ladder-zh.svg" />
</p>

离线评测使用相同种子互换先后手（`include_privileged=0`），以规则模型 `GoldenPilot` 为 0 Elo。最新一轮为开发消融评测，不是独立盲测。

| 版本 | 对手与评测面板 | 核心架构与搜索 | 参数规模 | 胜率 | 累计 Elo |
| --- | --- | --- | --- | ---: | ---: |
| `v5` | GoldenPilot，1,000 局 | 首个神经搜索模型 | 0.9M / 3 网 | 57.39% | +44 |
| `v6` | v5，51 套牌组，2,040 局 | 神经搜索 + ExIt | 13.6M / 1 网 | 61.67% | +127 |
| `v7 (S8)` | 冻结 `v6-3722`，[18 套传说牌组](exp/standard-decks-legend18.json)，盲测 1,224 局 | V62 + AutoStoneNet v3，`K48 M20 EV10×16` | 171.90M / 8 网 | 62.09% [59.68, 64.50] | +213 |
| **`v7.1`** | 冻结 `v7`，18 套传说牌组，Dev 612 局 | 精简 3 网异构集成（AutoStoneNet v4 ×2 + V62 CardID ×1）+ Gen-6 回望批评 + 2-Ply Expectiminimax | **102.35M / 3 网（参数减少 40.5%）** | **61.27%** [58.17, 64.38]（375/612） | **+293**（对 v7 +79.7，对 v6-3722 约 +166） |

- **`v7.1` 参数压缩与 612 局 Dev 详情**：模型数从 8 降至 **3（-62.5%）**，总参数量 171.90M → **102.35M（-40.5%）**，权重体积 696.2 MB → 412.1 MB。Release 压缩包为 343 MB，较上版压缩包**缩小 43.2%**。开发消融面板 `B28_FULL612`（种子 `9710000..9710152`，0 错误）对冻结 `v7` 净胜 **+79.7 Elo**，先手胜率 **65.36%**，后手 **57.19%**。镜像盘 **89W / 20L / 197T**（4.45:1，p = 1.42×10⁻¹¹），**18/18 套牌组胜率均 ≥ 50.0%，其中 17 套严格净胜**。漏斩免费伤害（MFD）**0.020% vs 0.038%**。
- **轻量实战预算与对 `v6` 直测交叉校验**：同架构中间版本 `B24`（3 网，102.4M）使用轻量搜索 `K80 M24 EV14×20 + 2-Ply K=2 w=8`，对 `v7` 胜率 **58.33%**（204 局，仅比该版本满搜低 0.49 个百分点）。在 Apple M6 MPS 上直测冻结 `v6-3722` 共 108 局，52 套标准牌组池胜率 **76.85%**，14 套重合主流牌组胜率 **70.00%**，即对 `v6` **+147 Elo**，累计 **+274 Elo**。
- **`v7` 盲测与权重**：相对 `v6` 净胜 **+85.7 Elo**，镜像盘 **195W / 47L / 370T（4.15:1）**，**18/18 套牌组全部净胜**，漏斩免费伤害（MFD）**0.01% vs 1.12%**。完整权重已发布在 GitHub Releases（`V7`），校验 SHA-256 并解压至 `checkpoints/v7/` 后可配合 [`exp/v62/`](exp/v62/)、[`exp/v62_value_lab/`](exp/v62_value_lab/) 与 [`exp/v62/v7_baseline.json`](exp/v62/v7_baseline.json) 直接运行。
- **传说天梯实测对照（2026-12-24 – 12-27，37.2.2）**：共记录 118 局，按统一标准剔除 12 局异常/停滞局（含 1 胜）后剩余 **106 局洁净对局**——`v7` 102 局 **56 胜 46 负（54.9%，CI `[45.2%, 64.2%]`）**，`v7.1` 早期预览版（`B6`）4 局 2 胜 2 负。合并最大似然估计对手平均强度为 **+182 Elo（95% CI `[+115, +248]`）**；扣除动画、倒计时与卡组环境差异（约 10–25 Elo）后约 **+155 至 +170 Elo**（高于 `v6`、低于 `v7`）。
- **`B24`（`v7.1` 同架构轻量版）Mac 传说天梯实测（2026-12-30 – 12-31，37.2.2）**：在 Apple Silicon MPS 上以轻量实战搜索预算（`K80 M24 EV14×20 + 2-Ply K=2 w=8`）使用虚空克苏恩瞎连续完成 **80 局标准传说排位**（0 停滞/异常），战绩 **47 胜 33 负（58.8%，95% CI `[47.8%, 68.9%]`）**，先手 **68.3%（28-13）**、后手 **48.7%（19-20）**，期间含一波 10 连胜，传说排名从 **`#105,491`** 最高爬升至 **`#53,574`**（对手中位排名 `#64,371`）。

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

从 GitHub Releases 下载检查点及 `SHA256SUMS.txt`，并在加载前核对 SHA-256：

- **`V7.1` Release（推荐，3 网精简异构架构，102.35M 参数）**：下载 `hearthpilot-v7.1-checkpoints.zip`（343 MB，含 3 个内嵌分词器的 `.pt` 权重）及 `SHA256SUMS.txt`。校验后解压到仓库根目录，生成 `checkpoints/v7.1/...`，运行 `python exp/autostone_advisor_bridge.py --v71 --worker exp/bin/Release/net10.0/Experiment.dll` 启动只读建议服务。
- **`V7` Release（S8 异构双架构集成）**：下载 `hearthpilot-v7-s8-checkpoints.zip`（含全部 8 个冻结 `.pt` 权重与 `tokenizer.json`）和 `SHA256SUMS.txt`，解压到仓库根目录生成 `checkpoints/v7/...`，即可直接运行 `python exp/autostone_advisor_bridge.py --v7 --worker exp/bin/Release/net10.0/Experiment.dll`（详见 [`exp/v62/README.md`](exp/v62/README.md)）。
- **`V6` Release（单模型 AutoStoneNet 与基线）**：将以下检查点放在 `checkpoints/`：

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

### 可选的跨局合批与 Windows 共享内存

默认使用同步 TCP。要在单个进程中跨局合批，给上面的 CUDA 服务加上 `--async-batch --fast-batch 512`，给 `autostone-rollout`、`autostone-duel` 或 `autostone-fair-label` 加上 `async_batch=1 async_games=128 target_batch=256 coalesce_us=1500`。这三个数是默认值。`workers` 限制同时执行模拟的线程数，`async_games` 限制在途对局数（1–2048）。每个模型槽的策略和估值分别排队，达到目标行数（1–1024）、等待超时或所有对局都在等待推理时立即发送。

同机 Windows 可给服务加 `--enable-shm`，给工作进程加 `ipc=shm slim_wire=1 nn_dedup=1`。每个通道有两个 16 MiB 缓冲区。首次使用时，在 x64 VS Developer PowerShell 中用推理环境的 Python 运行 `python exp/autostone_native_validate.py --build`，即可将无历史模型的 slim 帧直接打包到锁页内存。缺少扩展时仍可通过 Python 解析帧。

快速模式对接近并列的策略动作使用 FP32 CUDA Graph 重新评分，首选动作可能与 BF16 不同。要验证不同并发设置的输出一致性，给服务加 `--stable-sampling`，给工作进程加 `deterministic_search=1`，并固定种子和搜索预算。

在 Windows 上使用无历史的 v3 模型时，下面这组参数可将共享内存中的张量列直接写入锁页内存。

| 进程 | 参数 |
| --- | --- |
| CUDA 服务 | `--enable-shm --fast-sampling --async-batch --fast-batch 1024 --shm-slots 4 --padded-coarse --fast-dtype fp16` |
| 离线工作进程 | `ipc=shm slim_wire=1 wire_layout=tensor async_batch=1 async_games=512 target_batch=512 nn_dedup=1` |

默认仍用 `wire_layout=slim`、双缓冲和 BF16 混合精度。张量通道支持 2–4 个槽，每槽 18 MiB。牌组、已打出的牌、实体或动作任一列超过 64 项时，该帧沿用原协议。`--padded-coarse` 将同一模型、同一操作的批内有效行合为一张 CUDA 图，超限行单独运行常规推理。FP16 模式下，实体输入投影和策略末层保留 FP32 精度，出现非有限输出时用 FP32 重算。稳定采样只接受原分桶和 BF16。

## 配对评测

使用推理服务的两个检查点槽位进行先后手互换对局。200 个种子对应 400 局。比较消融组时，固定牌组池、种子范围、搜索预算和先后手设置。写入评测结果前请先建立 `data/` 目录。

~~~sh
dotnet exp/bin/Release/net10.0/Experiment.dll autostone-duel model=gpu:127.0.0.1:8765/0 opp_model=gpu:127.0.0.1:8765/1 decks=exp/standard-decks-v3722.json first=6800000 seeds=200 workers=4 search_mode=beam_ev lethal_ms=0 out=data/paired.jsonl
python exp/eval_autostone.py --analyze-only data/paired.jsonl
~~~

测量有界先验时，两组均在上述对局命令中加入 `ev_rerank_top=4 gumbel_scale=0 eot_eval=neural`。第二组另加 `ev_prior_lambda=.002 opp_ev_prior_lambda=0`，并将输出改为 `out=data/paired-prior.jsonl`。执行 `python exp/eval_autostone.py --analyze-only data/paired-prior.jsonl --baseline data/paired.jsonl` 比较两组。

## 近期更新

- **`v7.1` 搜索与训练**：精简 3 网异构集成结合 Gen-6 回望批评训练与 2-Ply Expectiminimax。[冻结清单](exp/v62/v71_baseline.json)分别记录 612 局评测与实时建议的搜索预算。
- **模拟器与只读建议**：拼装（Assemble）目录已覆盖 241/249 项，修复克苏恩（C'Thun）实战技能选择与疲劳斩杀判定，新增 `GLOBAL_RAFAAM_PROGRESS` 追踪拉法姆进度。[只读影子审计](client/live_shadow_audit.py) 可对照对局记录复核决策，不向游戏发送操作。相关 PR：#12、#14、#15、#17、#18、#21。

- 已合并 `v7`（`S8` 冠军）研究与工程栈：多世界估值实验室（[`exp/v62_value_lab/`](exp/v62_value_lab/)）、异构 `V62 + AutoStoneNet` 策略/EOT/SOT/Turn0 路由推理与去重（`exp/v62/gpu_server.py`、`exp/v62/goal60_eval.py`、`exp/v62/v7_baseline.json`）、安全回合收尾（`CompleteEndTurn`）与对手搜索参数完全隔离、无泄漏本方视角 2-Ply 搜索（`reply_mode=ev_reply_own_sot` / `ev_reply_crn`）、拼装（Assemble，四选一及前后半段角色分离 `comp_role_vocab=9`）/黑暗赐福（`DARK_GIFT_ENTITY`）/巴莎娜树人（`MEND_046`）离线特征与只读实时建议修复，以及 `client/menu_tracker.py` 的 `# Deck ID` 牌组去重。
- 已合并社区 PR：#4 在实时快照中保留原生休眠随从的已唤醒状态；#5 同步实时对局中 Ectoplasm（`CAP_805t`）捕获的随从；#6 支持对称四向对战（`swap_decks=1`）；#7 防止 ForagingSlyvern（`BE_859`）在疲劳时循环抽牌；#9 无损带搜索采样加速栈（跨局异步批处理、NN 去重、slim/tensor SHM 传输、FasterStone 快速路径、二进制分片及可选的 Rust + LibTorch CUDA Graph 服务端）；#11 新入场获得突袭的随从在客户端提供合法敌方随从攻击目标时，不再被过期的 `EXHAUSTED` 标记屏蔽。
- 已修复 #2：过载锁定量不超过刷新后的 `BaseMana`；`ClearWeapons` 跟踪武器而非英雄的实体 ID，并增加快照校验；支持动态覆盖 `Weapon.HasDeathrattle`。回归验证见 `ManaWeaponProof`。
- 已修复 #3：`EndCurrentTaskList` 结算后，已就绪的 Discover、Choose 和 Mulligan 请求可绕过尚未关闭的 `BLOCK_START`。已补充回归测试。
- 已修复 #8：防止 `DebugPrintEntityChoices()` 中回溯前的过期括号内 `cardId` 覆盖已更新的实体卡牌 ID。已补充回归测试。
- #1（起手留牌先验 / Firestone）：`Turn0Samples` 已覆盖 Seat 1（4 张）和 Seat 2（5 张），搜索使用 `mull_draws=16`。B2 与 R1 的固定策略消融结果提示，更新策略时保护 `Turn0` 头可能带来约 +0.74 至 +1.06 个百分点的收益。

## 目录

| 路径 | 内容 |
| --- | --- |
| `fasterstone/` | 离线模拟器、搜索依赖、卡牌事实与引擎验证 |
| `exp/` | .NET 搜索、JSON 决策、推理服务、训练、评测和协议测试 |
| `client/` | 官方日志读取、只读建议浮窗及单元测试 |
| [`exp/v62/`](exp/v62/) | `v6.2.3` / `v7` / `v7.1` Python 研究、异构集成推理、评测与数据采集代码 |
| [`exp/v62_value_lab/`](exp/v62_value_lab/) | Multi-World 价值训练实验室（CardID / AutoStoneNet / Turn0 估值模型与测试） |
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
