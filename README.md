# 全 Docker 化的 GKD 蒸馏实战：用 ms-swift 把 Qwen3.5-27B 蒸给 Qwen3.5-4B，宿主机零 CUDA 环境

![封面](https://cdn.baofeidyz.com/img/20261217150322849.png)

> 这是一篇"事后复盘"式的教程 + 实战记录。2026 年 11 月，我在一台 A100 服务器上，用 ms-swift 4.6.0 对医疗病历生成任务做了一次**在线（on-policy）白盒蒸馏**：老师是 Qwen3.5-27B-FP8，学生是 Qwen3.5-4B，三容器协作，单卡训练 3 天 13 小时完成 1 个 epoch。
>
> 这篇文章与大多数 GKD 教程最大的不同：**整条流水线——老师服务、学生 rollout、训练循环——全部跑在 Docker 容器里，宿主机只装 NVIDIA 驱动 + NVIDIA Container Toolkit，零 CUDA、零 conda、零 pip**。所有"torch 对不上 CUDA"、"vLLM 对不上 transformers"的版本地狱，都被关进镜像里。

## 目录

1. [为什么要全 Docker：根治 CUDA 版本冲突](#1-为什么要全-docker根治-cuda-版本冲突)
2. [为什么选 GKD（在线蒸馏）](#2-为什么选-gkd在线蒸馏)
3. [任务与数据](#3-任务与数据)
4. [整体架构：三个容器](#4-整体架构三个容器)
5. [关键配置详解](#5-关键配置详解)
6. [踩过的坑](#6-踩过的坑)
7. [训练结果](#7-训练结果)
8. [复现指南](#8-复现指南)

---

## 1. 为什么要全 Docker：根治 CUDA 版本冲突

先看"宿主机装环境"模式的实际困难。在 conda 环境里安装 ms-swift 时，一次普通的 `uv pip install -e .` 就可能触发大规模依赖重装——卸载八十多个包、重装一百多个：torch 被连跳两个大版本，整条 CUDA 运行时（cuBLAS、cuDNN、NCCL 等十几个库）被连带替换，还可能留下安装中断产生的损坏残留目录。

这就是"宿主机环境"模式的宿命：

- ms-swift 拉依赖时，`uv`/`pip` 会**替你决定** torch 和整条 CUDA 运行时的版本——一次安装就能把机器上原有的、其他任务正在依赖的 torch 整个换掉；
- 共享 GPU 的机器上，别的同事的脚本可能还依赖旧版本，你的安装就是他们的故障；
- 装坏了（比如那个 `~orch` 残留）只能花几小时重下几个 GB 的 CUDA 轮子。

而在线 GKD 把这个问题放大了三倍：**老师、学生 rollout、trainer 三个组件对 CUDA/torch/vLLM 的版本要求并不一致**（trainer 要 ms-swift 4.6.0 匹配的 transformers；rollout/teacher 要 vLLM 的 CUDA 运行时；三者还要 NCCL 版本互通）。在宿主机上让三个环境共存，等于同时维护三份互相踩脚的 CUDA 安装。

Docker 给出的答案简单粗暴：

| 层次 | 宿主机模式 | 全 Docker 模式 |
|---|---|---|
| NVIDIA 驱动 | 必须匹配每个环境的 CUDA | 只装一次，任何版本都行 |
| CUDA runtime | 每个环境一份 | 在镜像里，与宿主机无关 |
| torch / vLLM / ms-swift | 共享 site-packages，互相踩 | 每个镜像固定版本，互不可见 |
| 换实验/换机器 | 重新配环境 | `docker run` 换个镜像即可 |

宿主机唯一要做的事是装 **NVIDIA Container Toolkit**（`nvidia-container-toolkit`，配好 Docker 的 `nvidia` runtime）。之后容器里看到的 CUDA 是镜像自带的，nvidia-smi 显示的是宿主机驱动——只要驱动版本 ≥ 镜像内 CUDA 要求的最低版本，一切即插即用。**这正是本方案的核心：宿主机上甚至不需要能跑 `python`。**

## 2. 为什么选 GKD（在线蒸馏）

传统的序列级 KD（SeqKD）是"老师生成、学生照抄"——学生只在老师给的 token 序列上做 SFT。它的根本问题是**分布偏移**：训练时学生看到的永远是老师的输出，推理时学生面对的却是自己生成的上下文，错误会滚雪球。

GKD（Generalized Knowledge Distillation, Agarwal et al. 2024）解决这个问题的思路是**让学生自己生成训练时的序列**（on-policy），然后用老师在这些序列上的 top-k logprob 作为蒸馏信号。学生不只是学"老师说什么"，更学"在我自己会说的话上，老师的概率分布长什么样"。

ms-swift 4.6.0 把这套流程工程化得很好：

- 学生侧接一个**独立的 vLLM rollout 服务**（`--vllm_mode server`），生成与训练解耦——这个"服务化"的形态恰好天然适合 Docker 部署；
- 老师侧接一个 `swift deploy` 起的 OpenAI 兼容服务，通过 `--gkd_logits_topk 64` 拉取 top-64 logprob（所以老师服务必须以 `--max_logprobs >= 64` 启动）；
- 损失函数由 `--lmbda` 和 `--beta` 控制：`lmbda=1.0` 是纯蒸馏，`beta=0.5` 表示蒸馏损失与 LM 损失各占一半。

我的配置是 `--lmbda 1.0 --beta 0.5 --temperature 1.0 --gkd_logits_topk 64`，即 50% 蒸馏损失 + 50% 学生自身的 LM 损失。

**为什么选白盒而不是黑盒？** 我手里有 A100 和老师的权重（Qwen3.5-27B-FP8 放得进单卡），能拿到 logprob 就没必要退化成纯文本模仿——logprob 携带的不确定性信息对医疗文本这种"同一个患者可能有多种合理表述"的场景特别有价值。

## 3. 任务与数据

任务是**病历生成**：给定一段医患对话，生成结构化病历的某个字段。一共 15 个任务：主诉、现病史、初步诊断、注意事项、治疗建议、复诊计划、检查检验建议、既往史、体格检查、个人史、辅助检查、月经史、家族史、过敏史、婚育史。

源数据是 62.8 万条"不带 trace"的样本（约 1.89GB、5.7 万个对话）。但 GKD 比普通 SFT 贵得多（每个 step 都要过老师 + 学生 rollout），所以我按对话粒度做了抽样，思路如下（数据集构建细节不在本文展开）：

- 以「患者性别 + 基准时间 + 对话正文」的 md5 作为对话 ID，**同一对话的所有字段样本整体入选**，不割裂上下文；
- 剔除空值（56,687 条）与完全重复（1,815 条）；
- 固定种子 42：训练集抽 5,000 个对话（50,139 条），验证/测试各抽 500 个对话（4,863 / 4,803 条）。

最终数据集大小：train 148MB、validation/test 各 15MB。15 个任务的分布大致均衡（最多的现病史 5,086 条，最少的婚育史 1,465 条）。

## 4. 整体架构：三个容器

整条流水线在一台多卡 A100 节点上跑，三个组件三个容器、三份完全隔离的 CUDA 环境：

```
宿主机：NVIDIA 驱动 + Docker + nvidia-container-toolkit（仅此而已）
─────────────────────────────────────────────────────────────
┌─────────────────────┐    ┌──────────────────────┐
│  Teacher 容器        │    │  Rollout 容器         │
│  qwen-gkd-teacher   │    │  qwen-gkd-rollout    │
│  GPU 3              │    │  GPU 0               │
│  swift deploy :7100 │    │  swift rollout :7200 │
│  Qwen3.5-27B-FP8    │    │  Qwen3.5-4B + LoRA   │
│  max_logprobs=64    │    │  vLLM, lora_rank=32  │
└─────────┬───────────┘    └──────────┬───────────┘
          │ top-64 logprob            │ 学生采样 + NCCL
          │ (HTTP)                    │ 权重同步
          └───────────┬───────────────┘
                      ▼
          ┌──────────────────────┐
          │  Trainer 容器         │
          │  qwen-gkd-trainer    │
          │  GPU 0（与 rollout   │
          │  共卡）               │
          │  ms-swift rlhf gkd   │
          └──────────────────────┘
```

分工之前，先把三个角色讲清楚——GKD 里的 teacher、student、rollout 是三个不同的概念，很容易混淆：

**Teacher（老师）**：能力更强、被学习的模型，本方案里是 Qwen3.5-27B。它在训练全程是**冻结的**，不参与梯度更新，唯一的职责是"给答案"——对学生生成的文本，输出每个位置 token 的 top-k 概率分布（logprob）。你可以把它理解成一位只在监考时到场、不参加考试的老师：学生写一句，它批一句"这个位置我 64 个候选 token 各有多确定"。

**Student（学生）**：被训练的模型，本方案里是 Qwen3.5-4B。训练目标是它的 LoRA adapter（4B 权重冻结，只更新 65M 的 adapter）。最容易混淆的一点来了：**student 不是 trainer，它的一份权重在训练时同时存在两个副本**——

```
                 ┌──────────────────────────────┐
                 │      Student = Qwen3.5-4B     │
                 │      （唯一被训练的模型）       │
                 └──────────┬───────────────────┘
              训练副本       │        推理副本
              （带梯度）     │       （vLLM 引擎）
                  ▼         │           ▼
        ┌──────────┐        │      ┌──────────┐
        │ Trainer  │        │      │ Rollout  │
        │ 算损失、  │──NCCL──┘      │ 生成文本  │
        │ 更新LoRA │  每4步推送新adapter   │
        └──────────┘ ─────────────►└──────────┘
```

Trainer 容器里跑的是 student 的**训练副本**：前向算损失、反向更新 LoRA，它是"学习者"。Rollout 容器里跑的是 student 的**推理副本**：用 vLLM 高速生成文本，它是"说话者"。两者之间唯一的纽带是 NCCL 权重同步——Trainer 每隔几步把最新的 LoRA adapter 推给 Rollout，保证"学生说话用的版本"和"学生学习的版本"不脱节。所以准确地说：Trainer 是训练 student 的程序（它内部还包含损失计算、优化器、数据加载等逻辑），Rollout 是部署 student 的推理服务（它不是第三个模型）。

**Rollout（采样引擎）**：正如上面所说，rollout 不是第三个模型，而是 student 的推理副本所在的独立 vLLM 服务。之所以把它从 Trainer 里拆出来单独部署，一是 vLLM 的推理吞吐远高于 trainer 内嵌的朴素生成，二是生成与训练解耦后可以共卡部署、互不阻塞。

一句话串起来一个训练步：**rollout 里"4B 学生"生成一段病历 → teacher 对这段输出给出 top-64 logprob → trainer 里"4B 学生"拿这些 logprob 算 GKD 损失并更新 LoRA → 新 LoRA 同步回 rollout**。三个组件各司其职，缺一不可。

对应的容器分工如下：

| 容器 | 镜像 | 职责 |
|---|---|---|
| Teacher | `ms-swift-rollout:4.6.0` | `swift deploy` 起 Qwen3.5-27B-FP8，OpenAI 兼容接口 + `/infer`，`max_logprobs=64` |
| Rollout | `ms-swift-rollout:4.6.0` | `swift rollout` 起学生的 vLLM 推理服务，开启 LoRA（rank 32）以便 trainer 每隔几步把新权重同步进来 |
| Trainer | `ms-swift-gkd-trainer:4.6.0-vllm0.24.0` | 以 `vllm/vllm-openai:v0.24.0` 为基底加装 ms-swift 4.6.0 构建（[`scripts/Dockerfile.gkd`](scripts/Dockerfile.gkd)），只跑训练循环 |

注意 trainer 镜像的构建方式——这就是"版本隔离"思想的落地：

```dockerfile
# Dockerfile.gkd：官方 vLLM 镜像自带配套的 torch/CUDA 运行时，
# 我们只往里加 ms-swift，绝不碰 torch 本身
FROM vllm/vllm-openai:v0.24.0
RUN uv pip install --system "ms-swift==4.6.0" "nixl==1.2.0" "nixl-cu13==1.2.0"
```

以官方 vLLM 镜像为基底而不是自己装 torch，意味着 torch↔CUDA↔vLLM 三者的兼容性由 vLLM 官方 CI 保证，ms-swift 只是"客人"。

几个值得说的设计点：

**Rollout 必须开 LoRA。** 在线蒸馏时学生每隔几步就要用新权重重新采样。`--vllm_enable_lora true --vllm_max_lora_rank 32` 让 rollout 服务持有 LoRA adapter，trainer 通过 NCCL 把更新后的 adapter 权重推过去（`enable_flattened_weight_sync=True`），不用重启服务。

**跨容器 NCCL 权重同步是最大的坑。** Trainer 和 Rollout 是两个容器，NCCL rank 之间要直连。为此必须：

- 两边 IPC 模式兼容（都用 `--ipc host`，或 trainer 用 `--ipc container:<rollout>`）——[`scripts/run_gkd_trainer.sh`](scripts/run_gkd_trainer.sh) 里专门有检查，不兼容直接拒绝启动；
- 关掉一切 P2P/IB 走 socket：`NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_CUMEM_ENABLE=0 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=eth0`。慢一点，但稳。

**老师 `max_logprobs` 必须 ≥ topk。** 这是最隐蔽的一个坑：vLLM 默认 `max_logprobs=20`，如果你按 top-64 请求 logprob 会直接报错。`run_teacher_docker.sh` 里显式传了 `--max_logprobs 64`。

**GPU 布局。** 老师 27B-FP8 独占 GPU 3（`vllm_gpu_memory_utilization 0.5`，enforce_eager 省显存）；rollout 用 GPU 0 的 20%（约 8GB）；trainer 也在 GPU 0，实际训练占用 17.06 GiB，两者共卡刚好塞满一张 40GB A100。三个容器通过 `--gpus device=N` 精确绑定各自的物理卡，互不越界——这同样是容器化带来的：GPU 分配变成 `docker run` 的一个参数，而不是 `CUDA_VISIBLE_DEVICES` 的全员博弈。

## 5. 关键配置详解

核心命令在 [`scripts/train.sh`](scripts/train.sh)（它被 bake 进 trainer 镜像作为 ENTRYPOINT，训练环境与宿主机的 conda/权限完全无关）：

```bash
swift rlhf \
  --rlhf_type gkd \
  --model "$MODEL" \
  --model_type qwen3_5 --template qwen3_5 --enable_thinking false \
  --teacher_model_server "$TEACHER_URL" \
  --gkd_logits_topk 64 \
  --lmbda 1.0 --beta 0.5 --temperature 1.0 \
  --tuner_type lora --lora_rank 32 --lora_alpha 64 \
  --lora_dropout 0.05 --target_modules all-linear \
  --use_vllm true --vllm_mode server \
  --vllm_server_host "$ROLLOUT_HOST" --vllm_server_port "$ROLLOUT_PORT" \
  --torch_dtype bfloat16 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 4 \
  --gradient_checkpointing true \
  --learning_rate 2e-5 \
  --max_length 1280 --max_completion_length 256 \
  --num_train_epochs 1 \
  --save_strategy steps --save_steps 500 --save_total_limit 2 \
  --output_dir "$OUTPUT_DIR"
```

| 参数 | 值 | 说明 |
|---|---|---|
| `tuner_type lora` | r=32, α=64, all-linear | 4.6B 参数里只训 64.9M（1.41%）。all-linear 覆盖注意力 + MLP 全部投影层 |
| `per_device_train_batch_size` | 1 × grad accum 4 | 有效 batch = 4。GKD 每步都要过老师 + rollout，大 batch 单卡塞不下 |
| `learning_rate` | 2e-5 | LoRA 的常规起点 |
| `max_length / max_completion_length` | 1280 / 256 | 病历字段单任务输出不长，256 够用；输入截到 1280 控制老师开销 |
| `attn_impl` | sdpa | 不用 flash-attn 是为了镜像里少一个编译依赖 |

**吞吐实测**：约 19–24 s/it，单 epoch 12,534 步，纯训练约 2 天 21 小时；epoch 末的验证集评估（对 4,863 条逐条走老师+rollout）单次要 **7.7 小时**，加上之后总耗时 **3 天 12 小时 48 分**。教训：**eval_strategy=epoch 在在线蒸馏里代价极高**，如果重跑我会改成稀疏评估（如每 3000 步评一次）或者砍验证集规模。

启动前的防御性检查也值得一说（都在 `train.sh` 和 `run_gkd_trainer.sh` 里）：

- 容器内校验 ms-swift / vLLM 版本精确匹配（4.6.0）——版本固定在镜像里，检查只是防呆；
- 老师 `/v1/models` 和 `/infer` 端点健康检查——用 `/openapi.json` 确认是 `swift deploy` 而不是普通 vLLM 服务（两者接口不同）；
- rollout `/health` 必须 `{"status":"ok"}`；
- 用 `nvidia-smi` 查询**物理 GPU UUID** 并对比容器 PID 占用，防止误选一张正被 rollout 使用的卡；
- 显存低于 18GB 时默认拒绝启动，除非显式 `ACK_LOW_VRAM=1`（防止踩到别人的任务）；
- teacher 容器启动失败时自动恢复旧容器（改名备份 → 启新容器 → 失败则回滚），保证线上老师服务不被搞挂。

## 6. 踩过的坑

按时间顺序：

1. **宿主机 conda 环境容易被依赖解析破坏**（见 §1）：一次 `uv pip install` 就可能连升 torch 两个大版本并留下损坏残留。这也是采用全 Docker 方案的直接动因。容器里同样的安装即使失败，`docker rm` 重来即可，宿主机毫发无损。
2. **镜像基底的选择**：ms-swift 4.6.0 对 vLLM / transformers 版本敏感。自己 `FROM cuda:xx` 再装 torch 的路走不通（组合爆炸），最终以 `vllm/vllm-openai:v0.24.0` 为基底用 uv 加装 `ms-swift==4.6.0`（固定 `nixl==1.2.0` 避免依赖冲突），兼容性由 vLLM 官方镜像背书。PyPI 走清华源，国内构建镜像必备。
3. **`swift rlhf --help` 会骗人**：4.6.0 的 `--help` 只打印部分继承参数，不能用它判断某个 flag 是否存在。所以脚本里只用 `swift rlhf --help >/dev/null` 做入口探活，参数正确性靠实际解析。
4. **跨容器 NCCL**：两容器必须 IPC 兼容 + 禁 P2P/IB 走 socket。日志里大段 `Failed to initialize NET plugin IB` 是预期噪声，忽略即可。
5. **超长样本自动重采样**：训练日志里反复出现 `Encoding failed for one sample; will resample`，这是 ms-swift 的预期行为（跳过并补采），不是 bug；但说明数据集里仍有少量超长样本，这也是后来把 `max_length` 从 1024 提到 1280 的原因。
6. **tokenizer 对齐**：transformers 会警告 PAD/EOS 与 model config 不一致并自动对齐（`eos_token_id: 248046, pad_token_id: 248044`），Qwen3.5 系列的正常现象，不用管。
7. **显存挤兑**：trainer 与 rollout 共卡时，rollout `gpu_memory_utilization 0.2` + enforce_eager 是能塞下的前提。若换成更大 batch，就得把 rollout 挪到独立卡——在 Docker 方案里这只是改一个 `--gpus` 参数。

## 7. 训练结果

最终 1 epoch（12,534 步）的成绩：

| 指标 | 值 |
|---|---|
| train_loss（全程平均） | **0.0313** |
| eval_loss | **0.0308** |
| 峰值显存 | 17.06 GiB |
| 总耗时 | 3 天 12 小时 48 分 |
| 平均速度 | 0.164 samples/s（24.4 s/it 含评估后段） |

训练损失曲线（前 500 步从 ~0.075 快速下降，之后在 0.029–0.031 区间平稳收敛）：

![train_loss](assets/train_loss.png)

学习率调度（2e-5 线性 warmup + decay）：

![lr](assets/train_learning_rate.png)

eval_loss 与 train_loss 基本贴合（0.0308 vs 0.0313），没有明显的过拟合迹象，训练过程本身是健康、收敛的。

## 8. 复现指南

[`scripts/`](scripts/) 目录下是完整的可运行脚本链：

| 文件 | 作用 |
|---|---|
| [`Dockerfile.gkd`](scripts/Dockerfile.gkd) | 构建 trainer 镜像（vLLM 0.24.0 + ms-swift 4.6.0） |
| [`build_gkd_image.sh`](scripts/build_gkd_image.sh) | 一键构建并自检（打印 torch/vLLM/ms-swift 版本） |
| [`run_teacher_docker.sh`](scripts/run_teacher_docker.sh) | 启动 27B 老师服务（带健康检查与旧容器自动回滚） |
| [`run_rollout.sh`](scripts/run_rollout.sh) | 启动学生 rollout 服务（vLLM + LoRA） |
| [`run_gkd_trainer.sh`](scripts/run_gkd_trainer.sh) | 全量预检（IPC/GPU/显存/服务健康）后启动 trainer 容器 |
| [`train.sh`](scripts/train.sh) | 容器内的实际训练入口（baked into image） |

前置条件只有一条：宿主机装好 NVIDIA 驱动、Docker 和 nvidia-container-toolkit，`docker run --rm --gpus all nvidia/cuda:xx nvidia-smi` 能输出显卡信息。之后：

```bash
# 1. 构建镜像（宿主机，需已存在 ms-swift-rollout:4.6.0 基础镜像）
bash scripts/build_gkd_image.sh

# 2. 起老师（GPU 3, :7100）——先于其他一切
bash scripts/run_teacher_docker.sh

# 3. 起学生 rollout（GPU 0, :7200）
bash scripts/run_rollout.sh

# 4. 预检 + 起 trainer（默认 GPU 0 与 rollout 共卡）
bash scripts/run_gkd_trainer.sh

# 5. 观察训练
docker logs -f qwen-gkd-trainer
```

数据集用标准 `{"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}` 格式的 JSONL 文件，通过 `--volume ...:ro` 只读挂载进容器。只要你的数据符合这个格式（医疗领域任务或任意指令数据均可），换掉 train.sh 里的 `--dataset` / `--val_dataset` 路径即可套用整套方案。

---

## 附录：环境信息

| 项 | 值 |
|---|---|
| 宿主机 | 仅 NVIDIA 驱动 + Docker + nvidia-container-toolkit，无 conda / 无手工安装的 CUDA |
| 硬件 | NVIDIA A100 节点（40GB 卡 × 多卡，训练/rollout 共用 GPU 0，老师独占 GPU 3） |
| 训练框架 | ms-swift 4.6.0（`swift rlhf --rlhf_type gkd`），装于 trainer 镜像内 |
| 推理引擎 | vLLM 0.24.0（rollout 与 teacher 均为 vLLM 后端） |
| 老师 | Qwen3.5-27B-FP8，`swift deploy`，max_logprobs=64 |
| 学生 | Qwen3.5-4B（bf16）+ LoRA r=32 α=64 all-linear（可训练 64.9M / 4604M = 1.41%） |
| GKD 超参 | topk=64，λ=1.0，β=0.5，T=1.0 |
| 数据 | 病历生成 15 任务，按对话抽样：train 50,139 / val 4,863 / test 4,803 条 |
| 训练规模 | 1 epoch = 12,534 步，有效 batch 4，lr 2e-5，bf16，sdpa |
| 耗时 | 3 天 12 小时 48 分（含 2 次 epoch 级评估） |

*本文基于 2026-11-07 ~ 2026-11-11 的真实训练记录（日志、args.json、tensorboard 曲线）整理。脚本经过当时实际运行的验证，但环境（服务器、驱动、容器镜像）已不存在，复现时请以脚本内注释为准。*
