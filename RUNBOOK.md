# 运行说明（v7.0 复现与提交文档）

> 评分对象是官方 `base/` 三个包里的 CPU NumPy MLP，从随包 `checkpoint.npz` **续训**。
> 本项目是驱动这一续训过程的 Harness：官方评分路径由 `submission/` 实现，
> 本地实验与复现工具由 `src/` + `scripts/` 提供。

## 0. v7.0 变更摘要

- 提交策略版本 `POLICY_VERSION = "drift-specialists-7.0"`（见 `submission/contest_submission.py`）。
- 每轮通过 SDK `rnd.model()` 调用平台模型，只输出一个 `arm` 选择（最多 48 Token、
  `temperature=0`、`enable_thinking=false`），超参数仍由本地代码在安全范围内生成。
- A/B/C 各有专属候选菜单与 epoch/学习率上限（见 §2），候选在**同批公开投影**上评分。
- 新增分群护栏（按类别、短/长 RUL、最大漂移特征切分）、C 包 NASA 稳定性和平台主指标
  退化否决、历史模型恢复、rehearsal 小窗回放，以及"同投影连续无改善才跳过"的资源策略。
- 官方镜像标签更新为 `7.0.0`，基础镜像固定为
  `python:3.12-slim-bookworm@sha256:1475c4f5…`。

## 1. 正式平台 SDK 镜像

正式提交使用 `contest.harness.workspace.v2`，只构建 `submission/Dockerfile`。

### 1.1 前置条件

官方 SDK `contest-harness-sdk-1.0.2/` 属于赛事第三方组件，**不随本仓库分发**
（`.gitignore` 已排除）。复现构建前把它放到仓库根目录：

```text
zhixun-harness-v7.0.0/
├── contest-harness-sdk-1.0.2/     # 官方 SDK，从赛事渠道获取
├── submission/
└── ...
```

### 1.2 构建

```bash
docker buildx build --platform linux/amd64 --provenance=false --sbom=false --load \
  -t zhixun-submit:v7.0.0 -f submission/Dockerfile .
```

固定入口由平台驱动：

```text
python3 /app/harness.py describe
python3 /app/harness.py train
python3 /app/harness.py predict
```

模型只通过 SDK 的 `rnd.model()` 调用，PyTRiO 密钥由平台持有。公开训练/验证投影、
父产物和工作目录分别由平台挂载到 `/data`、`/previous` 和 `/workspace`；容器内还预建了
`/state`、`/model`。

本地只验证 `describe`（不需要平台挂载）：

```bash
docker run --rm zhixun-submit:v7.0.0 describe
```

镜像内只包含官方 baselines、提交模块和 SDK 入口模板，不含 `base/` 权重、数据或密钥；
镜像以非 root 用户 `65534:65534` 运行。

## 2. v7.0 提交策略（每轮闭环）

每轮 `train(rnd)` 的执行顺序：

1. 读取历史记录与平台父产物，加载父 `checkpoint.npz` 并校验任务契约
   （A=classification，B/C=regression；B 还校验目标单位）。
2. 读取平台挂载的公开训练/验证投影，计算父模型在当前投影上的指标。
3. `StageGate` 探测特征偏移（最大漂移特征、超范围率），并建立分群：
   - A：每个类别一个 cohort + 最大漂移特征的低/高半区；
   - B/C：短 RUL / 长 RUL 两组 + 最大漂移特征的低/高半区。
4. 调用平台模型选择本轮 `arm`（每轮都调用，包括跳过轮，以满足 SDK 调用记录要求）。
5. 生成候选配方（主配方 + 替代配方），在父模型基础上做 CPU 续训/头部拟合，
   用**同一批公开验证行**评分，过 `StageGate` 后按平台候选上限提交（每轮 ≤2 个）。
6. 平台回执的 `summary.metrics` 必须能绑定到当前 stage 的父模型，再结合本地投影
   决定是否上线；不能绑定平台指标时退回"候选相对父模型不退化"的保守判定。
7. 记录完整审计字段并结束本轮。

### 2.1 候选菜单与上限

| 包 | 候选 arm 菜单 | epoch 上限 | 学习率上限 |
|---|---|---:|---:|
| A（气体识别） | `logistic` / `balanced` / `adam` / `discriminant` | 5 | 0.012 |
| B（轴承 RUL） | `ridge` / `interactions` / `adam` / `projection` | 3 | 0.006 |
| C（发动机 RUL） | `asymmetric` / `interactions` / `adam` / `projection` | 2 | 0.005 |

模型建议只在上述菜单内生效；未给出的字段（epochs、learning_rate）使用本地默认值。
漂移明显（`shift > 0.20` 或 `out_of_range > 0.015`）时菜单顺序切换为"保守/专用模型优先"。

### 2.2 上线判定

- A：主指标为 Macro-F1，且 Accuracy 不能明显退化，并需通过分群护栏。
- B/C：主指标为 RMSE，MAE 不得恶化，并需通过分群护栏；C 额外要求 NASA 非对称分
  不恶化，平台侧发现 NASA 稳定性风险时直接否决。
- 平台回执与本地候选不一致时，只接受能由本地配对证据支持的提升
  （`paired_public` / `same_stage_platform` / `robust_unpaired_projection` /
  `robust_public_disagreement`），否则保留父模型。
- 历史恢复：若当前父模型在 stage 护栏下不健康，且历史 artifact 可用，
  会在预算内回放并恢复更优的历史模型（`selected_source=history`）。

### 2.3 跳过策略

只有在以下条件同时满足时才跳过一次工业训练（`experiment_status=training_skipped`）：

- 已完成至少 3 次本 stage 的测量；
- 同一父模型、同一训练/验证投影连续两轮均未上线；
- 没有检测到 HARMFUL 漂移；
- 上一轮不是跳过轮（跳过不会连续发生）。

跳过轮仍会调用平台模型并写完整审计记录，下一轮恢复实验。

### 2.4 审计字段

每轮记录包含 `round_index`、`stage_id`、`parent_artifact_id`、`arm`、`epochs`、
`learning_rate`、`selected_source`、`gate_result`、`experiment_status`、
`decision_source`、`platform_metrics`、`selected_platform_metrics`、
`platform_drift`、`current_parent_public_metrics`、`train_sha256` /
`validation_sha256`、`candidate_measurements` 等字段。

## 3. 本地开发镜像（非平台提交物）

根目录 `Dockerfile` + `run.sh` 是驱动官方 `base/` 包续训的本地实验镜像，
**不是**平台提交物。

| 项 | 值 |
|---|---|
| 基础镜像 | `python:3.11-slim` |
| 镜像内依赖 | 仅 `numpy==1.26.4` + `swanlab`（`requirements-docker.txt`） |
| 镜像**不含** | `base/`（官方包与工业模型权重）、`data/`、`outputs/`、`third_party/`、`backup/` |
| 镜像大小 | 上一版本实测约 400MB（C5 要求 ≤2GB；重新构建以 `docker images` 为准） |

镜像刻意不打包 `base/`：官方数据包由平台挂载，运行时挂载即可。

### 3.1 构建

```bash
docker build -t zhixun-harness .
```

### 3.2 一键运行

```bash
mkdir -p outputs-docker
docker run --rm --network none --cpus 4 --memory 8g \
  -v "$PWD/base:/app/base:ro" \
  -v "$PWD/outputs-docker:/app/outputs" \
  zhixun-harness
```

默认行为：依次跑 A/B/C 各 10 轮续训，跑完自动做赛题硬约束自检。
`--network none` 用来证明完全离线可跑（C4）。

### 3.3 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `BASE_DIR` | `/app/base` | 官方包目录；平台目录名不同时用它覆盖 |
| `TASKS` | `a,b,c` | 要跑的任务，逗号分隔 |
| `ROUNDS` | `10` | 每包续训轮数 |
| `GATE` | `significance` | `plain` \| `significance`（配对 bootstrap 显著性门控） |
| `DECIDER` | `hybrid` | `rule` \| `llm` \| `hybrid`；hybrid=常态走规则快通路，停滞或爬坡放缓时唤醒 27B，连续未采纳则熔断；无 PyTRiO 端点时自动降级为规则 |
| `PYTRIO_TIMEOUT_S` | `300` | `DECIDER=llm` 时 PyTRiO 请求超时（秒） |
| `SWANLAB` | `1` | 默认 offline 模式落 `outputs/swanlog/`；置 0 关闭 |
| `VERIFY` | `1` | 跑完是否做硬约束自检 |

额外命令行参数会原样透传给 `scripts/run_official.py`。

### 3.4 启用 27B 慢通路

`--network none` 下 LLM 必然不可用；启用慢通路时去掉它，并用 `--env-file` 注入
PyTRiO 凭据（`.env` 已在 `.gitignore`/`.dockerignore` 中）：

```bash
docker run --rm --cpus 4 --memory 8g --env-file .env -e DECIDER=hybrid \
  -v "$PWD/base:/app/base:ro" -v "$PWD/outputs-docker:/app/outputs" zhixun-harness
```

跑完看输出里的 `LLM 慢通路降级 N/M 轮`：N=M 表示 LLM 全程未生效。
请求使用 `temperature=0`，但远端大模型不保证逐字一致；离线规则路径严格可复现。

示例：

```bash
# 平台目录名不同
docker run --rm -e BASE_DIR=/data/packages -v /data/packages:/data/packages:ro zhixun-harness

# 只跑 A，5 轮
docker run --rm -e TASKS=a -e ROUNDS=5 \
  -v "$PWD/base:/app/base:ro" -v "$PWD/outputs-docker:/app/outputs" zhixun-harness
```

缺挂载时不会静默跑空——会打印挂载示例并以退出码 2 退出。

## 4. 宿主机直接运行（不用 Docker）

官方评分路径只需要 `numpy`：

```bash
python3 -m pip install -r requirements-docker.txt
python3 scripts/run_official.py --package base/cpu-a-guide-20261110-v1 --rounds 10
python3 scripts/verify_contest_conditions.py           # 硬约束自检
```

常用参数：

```bash
python3 scripts/run_official.py \
  --package base/cpu-b-rul-20261110-v1 --rounds 10 \
  --gate significance --decider hybrid --candidates 2 --swanlab
```

自研对照闭环（非评分路径，仅方法探索）需要完整依赖：

```bash
python3 -m pip install -r requirements.txt
python3 scripts/run_loop.py --config configs/a1_gas.yaml
```

`configs/` 下三份配置对应本地自研闭环：`a1_gas.yaml`（UCI 气体漂移）、
`a2_xjtu.yaml`（XJTU-SY 轴承）、`a3_cmapss.yaml`（C-MAPSS 发动机）。

### 4.1 官方 SDK 端到端本地回归

`scripts/local_sdk_test.py` 用本地测试主机跑真实的 workspace-v2 RPC，
可指定官方公开投影或使用内置合成漂移数据：

```bash
# 用仓库外/挂载的官方 base/ 公开投影
python3 scripts/local_sdk_test.py --rounds 10 --tasks ABC --base base \
  --output outputs/local_sdk_test.json

# 直接测已构建的提交镜像
python3 scripts/local_sdk_test.py --rounds 10 --tasks ABC --image zhixun-submit:v7.0.0

# 每包 1 轮的快速冒烟（等价 measure_submission.py）
python3 scripts/measure_submission.py
```

输出会打印每包的受理轮数、平均/最差相对提升、候选来源与实验状态统计，
`--output` 可导出完整逐轮记录。

### 4.2 测试

```bash
python3 -m pip install -r requirements.txt
python3 -m pytest
```

`tests/` 覆盖官方包加载、续训闭环、显著性门控、提交契约、候选训练与回放等；
`pytest.ini` 默认 `-q`。提交模块的契约测试只依赖 `numpy`/`scipy`/`scikit-learn`。

## 5. 实测结果

### 5.1 上一正式评测版本（镜像标签 `harness-20261125`，标注总分 54.84）

> 该报告对应 v7.0 之前的提交镜像；v7.0 在此基础上更新了候选菜单、平台护栏与
> rehearsal 策略，正式分数以重新提交后的平台报告为准。

| 评分项 | 得分 | 满分 |
|---|---:|---:|
| 客观成绩 | 11.677111 | 35 |
| 平均性能提升 | 2.975956 | 15 |
| 最差阶段表现 | 0.090044 | 5 |
| 恢复速度 | 3.611111 | 5 |
| 稳定性与抗遗忘 | 5 | 5 |
| 资源效率 | 0 | 5 |

平台任务级结果（每包 10 轮，随机种子 42）：

| 包 | 最终公开指标 | 隐藏集指标 | 运行用时 |
|---|---|---|---:|
| A 气体识别 | Accuracy 0.986047；Macro-F1 0.983967 | Accuracy 0.893983；Macro-F1 0.887609 | 1353.6s |
| B 轴承 RUL | MAE 563.79；RMSE 673.05 | MAE 478.02 分钟；RMSE 678.39 分钟 | 876.0s |
| C 发动机 RUL | MAE 36.73；RMSE 51.36；NASA 9.25e9 | MAE 40.00；RMSE 55.79；NASA 6.51e10 | 2041.2s |

三包总运行时间 4270.8s。该报告暴露的两个现象——B 第 3 轮后长期保留父模型、
C 第 9 轮 NASA 明显升高仍被采用——正是 v7.0 增加"平台主指标退化否决 +
NASA/分群护栏 + 历史恢复 + 同投影跳过"的直接原因。

### 5.2 v7.0 本地验收

```bash
python3 -m pytest                                   # 单元/契约测试
python3 scripts/local_sdk_test.py --rounds 3 --tasks ABC --base base
python3 scripts/verify_contest_conditions.py        # C1/C2/C9/C10/C11
```

本地验收用于确认工程链路与契约，不等同于平台正式分数；任何对外表述以平台报告为准。

## 6. 硬约束自检

```bash
python3 scripts/verify_contest_conditions.py          # 宿主机
# 或容器内自动执行（VERIFY=1 默认开启）
```

脚本会剥离 `PYTRIO_*` / `SWANLAB_*` 环境变量模拟离线评测，逐条核对：

| 约束 | 核对方式 |
|---|---|
| C1 无人干预跑完（退出码 0） | `verify_contest_conditions.py` 子进程运行并检查退出码 |
| C2 按时输出 | 记录每包墙钟时间，对照自设预算 |
| C9 每包 ≥3 次完整闭环 | 读取 `outputs/audit_official-*.jsonl` 与逐轮 CSV |
| C10 不低于官方基线 | 对照各包 `training.json` 的 `validation_after` |
| C11 一键运行、可复现 | 固定种子重跑并比较逐轮指标 |
| 只读 public 数据 | 自检只使用挂载的官方公开投影与 `base/` |

打包层约束：C3 资源（CPU、内存）、C4 离线（`--network none`）、
C5 镜像 ≤2GB 且不含权重/数据、C8 SwanLab 记录公开——由镜像构建和运行命令保证。

## 7. 产出文件

| 路径 | 内容 |
|---|---|
| `outputs/official_{a,b,c}_rounds.csv` | 逐轮验证指标与上线判定 |
| `outputs/audit_official-{a,b,c}.jsonl` | 审计记录（读历史/假设/实验/决策 + 显著性 p 值与置信区间） |
| `outputs/official/{a,b,c}/round-*/` | 每轮官方 `checkpoint.npz` + `training.json` + `history.jsonl` |
| `outputs/CONCLUSIONS.md` | 全部实验结论 |
| `outputs/swanlog/`（`SWANLAB=1` 默认） | SwanLab 离线记录，赛后用 `scripts/swanlab_sync.py` 上传（公开） |
| `outputs/local_sdk_test.json` | `local_sdk_test.py --output` 导出的 SDK 端到端逐轮记录 |

**最终交付的 checkpoint** 由日志末尾的"交付 checkpoint"一行给出（显著性确认链优先）。

## 8. 目录结构

```text
.
├── submission/                 # 官方评分路径（workspace-v2）
│   ├── contest_submission.py   # describe/train/predict 实现，POLICY_VERSION=drift-specialists-7.0
│   ├── adaptive.py             # 候选菜单、配方生成与候选搜索
│   ├── stage_gate.py           # 同批公开投影评分、分群护栏、平台指标绑定
│   ├── rehearsal.py            # 小窗回放与历史保留点
│   ├── supervised.py           # 父模型正则化的头部/校准拟合
│   ├── baselines/              # 官方 baselines（训练/预测 + A/B/C 配置）
│   ├── Dockerfile              # 正式提交镜像（含 SDK 入口模板）
│   └── requirements.txt        # numpy/scipy/scikit-learn 等提交依赖
├── src/
│   ├── driver/                 # 官方包续训驱动（package/policy/loop/metric/...）
│   └── harness/                # 自研对照闭环（数据集、模型、监控、决策）
├── scripts/                    # 运行、评测、回放、SwanLab 与自检工具
├── configs/                    # 自研闭环三套配置
├── tests/                      # 单元、契约与端到端测试
├── Dockerfile                  # 本地实验镜像（非提交物）
├── run.sh                      # 本地一键运行入口
└── requirements*.txt           # 本地实验 / 镜像最小依赖
```
