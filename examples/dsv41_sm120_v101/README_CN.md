# DS V4.1 Flash V101：SGLang 0.5.22 独立构建源码补丁

本目录随一个汇总 commit 交付，可用 `git am` 应用。内容来自已交付 V101 镜像的冻结源码与运行时；保留原文件名、源文件字节与 SHA256，便于客户逐项核验。补丁整理日期：2026-10-27。客户不需要此前交付的自定义镜像。

## 1. 基线与范围

| 项目 | 固定值 |
|---|---|
| 官方仓库 | https://github.com/sgl-project/sglang.git |
| 官方 tag | `v0.5.22` |
| 基线 commit | `baa9befa381511cd4d56f83980951e5a45fffc6d` |
| 官方镜像 digest | `lmsysorg/sglang@sha256:5fc09edb6a0bb1d5b6992b543723c66d08f86d7a507e951e87e0d05db4ac766e` |
| 独立构建镜像 tag | `dsv41-flash-sm120:v101-standalone-20261027` |
| 并行方式 | 单实例 PP1 / TP8 / CP8 / EP8，CP interleave |
| 运行时 | SGLang 0.5.22、FlashInfer 0.7.1、Triton 3.7.1、PyTorch 2.14.1+cu130、CUDA 13.0 |

源码分三部分：直接修改的 6 个 SGLang 文件；106 个原始冻结运行时/诊断文件；36 个 FlashInfer 覆盖文件（两个 Cake 目录共 35 个文件，以及 staged `mega_layer.py`）。`SGLANG_SOURCE_DIFF.json` 列出 6 个文件修改前后的 SHA256；其余源文件清单用于校验，不能将清单中的 28 个关键 SGLang 文件都理解为被修改。

官方 0.5.22 已包含 Engram host table、decoder SWA bounded replay 框架及 SM120 算子基础。本补丁增加兼容性接线、CP8 bounded tail token-ID 对齐和冻结的优化路径，并固定实验中采用的配置。

## 2. 应用 commit

在干净的官方源码中执行：

```bash
git clone --branch v0.5.22 --single-branch https://github.com/sgl-project/sglang.git sglang-v101
cd sglang-v101
git switch -c dsv41-v101 baa9befa381511cd4d56f83980951e5a45fffc6d
git am --whitespace=nowarn /absolute/path/to/0001-dsv41-sm120-v101-standalone.patch
git log -1 --format=fuller
python3 examples/dsv41_sm120_v101/verify_sources.py
```

`git am` 保留补丁中的作者、日期、标题和提交说明；接收方的 committer/提交时间可能使最终 commit hash 改变，源码 tree 应一致。请在应用前处理本地修改；需要撤销正在进行且失败的应用时，可执行 `git am --abort`。

## 3. 直接修改的 SGLang 文件

| 文件（均相对 `python/sglang/`） | 修改内容 | V101 中的状态 |
|---|---|---|
| `srt/models/deepseek_v4.py` | CP8 纯文本启动接线；CP bounded replay 尾部 token IDs 按原生 CP gather 的带 padding rank 顺序收集；保留 opt-in PP2 pre-mix 状态传递 | PP1/CP8 路径启用；PP2 分支关闭 |
| `srt/arg_groups/deepseek_v4_hook.py` | 对 opt-in PP2/CP4 增加模型/并行/执行模式约束及 PP 特性校验放行 | PP2 分支关闭 |
| `srt/model_executor/runner/base_runner.py` | opt-in PP2 standalone autotune 的 FP32 `hc_prev_pre` 占位 | PP2 分支关闭 |
| `srt/model_executor/runner/eager_runner.py` | opt-in PP2 后段消费 predecessor hidden/pre-mix，避免再次嵌入输入 | PP2 分支关闭 |
| `srt/layers/attention/deepseek_v4_backend.py` | Torch CP indexer 的 rank-local request rows 接线，并阻止不支持的 tail 组合 | V101 Torch prefill indexer 为 0 |
| `srt/layers/attention/dsv4/v41_indexer/__init__.py` | 尊重 Torch indexer 开关；SM120/121 避免调用 SM100-only sparse-table API，保留 dense-block scheme | SM120 兼容分支生效；没有减少所选 TopK |

这些可选兼容分支保留在原交付镜像内，因此一并交付。V101 不使用 PP2 部署。

## 4. 冻结的性能优化与入口

| 优化 | 文件 / 固定配置 | 作用与边界 |
|---|---|---|
| Engram CPU 权重驻留 | 官方 host table；`SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`，layout `per_rank` | 整机权重约 202,758,032,400 bytes（188.83 GiB）；MoE 权重仍在 GPU |
| CP8 bounded replay | `model_bounded_cp8_v88.py`、`reduce_mhc_bounded_cp8_v88.py`；tail 128 | L0–L20 完整前段，L21–L39 尾部路径，层号从 0 开始；保留完整输入和 source KV |
| MegaMoE / Cake | `megamoe_model_runtime_v99.py`、`megamoe_weight_adapter_v98.py`；staged `mega_layer.py` | 40 层共享 workspace；转换并保留原 packed routed FP4 与 shared FP8 权重，释放重复布局；全部 Top6；Eager 执行 |
| Attention 快速路径 | `cached_flashinfer_bounded_c32_v92.py`、`flashinfer_hot_mla_bounded_c32_v92.py` | 形状限定的 FlashInfer BF16 QK / FP8 PV；TopK512 分为两个 256，保留集合；每次转换 touched pages；fallback 保留 |
| 索引与 epilogue | `index_order_runtime_0522_v23.py`、`attention_epilogue_runtime_0522_cp8_v39.py` | 对所选 KV 排序；attention merge/scaling/sink 融合 |
| Dense 调度 | `dense_schedule_0522_c32_v34.py`、`dense_choices_0522_v29.json` | 原生 W8A8 block FP8 / K32 数学基础上的 tile/shape 调优与已知形状扩展 |
| 配置调优 | `payload/original_configuration.json` | chunk 32768、KV 上限 131072、max-running 16；客户端 chunk 参数维持原测试方法 |

8 个 hook 按原始顺序加载，配置见 `payload/original_configuration.json`。`payload/runtime/` 中包含执行依赖与历史诊断辅助文件，并非 106 个文件都会在每个请求中执行。请使用启动入口，避免漏载 hook。

### MegaMoE 的具体 kernel

- 上游来源 commit：`fd7b6cc931096e458a958843abc6c993a0a49f10`，交付的是其中冻结的两个 Cake 覆盖目录，以及本地 staged layer 改动；并非升级整个 FlashInfer 仓库。
- 注册名：`sm120_mxfp4_mxfp8_bf16_cake`。
- 后端类：`Sm120Mxfp4Mxfp8CakeMegaKernelBackend`。
- GPU 入口：`flashinfer/moe_ep/kernel_src/sm120/cake_mxfp4_megamoe/src/cake_sm120_megamoe_kernel.cuh`。
- V101 真实八卡 profile 确认调用：`cake_megamoe_m128_copier` 与 `cake_megamoe_m64_copier`。
- routed MoE：MXFP4 权重 × MXFP8 激活，BF16 输出；384 experts、每 rank 48、Top6、hidden 5120、intermediate 2304、SwiGLU limit 10；shared expert 使用原 FP8 权重。
- Kernel 内融合 dispatch、expert compute、shared expert、combine/return；router/TopK 和 input quantization/staging 在主 kernel 外。通信使用 `lsa_where_reachable`，其余 rank pair 经 GIN/RDMA；`NCCL_GIN_ENABLE=1`、`NCCL_CUMEM_ENABLE=1`。
- 生成的 CUDA/CUH 源码保留上游校验封印；`verify_sources.py` 会检查，勿对其自动格式化。

## 5. 仅使用官方镜像、补丁和独立依赖包构建

构建输入共三项：指定 digest 的官方 SGLang 0.5.22 CUDA 13 镜像；本次 format-patch；本交付中的 `dsv41_v101_triton371_cp312_linux_x86_64.tar.gz` 编译器依赖包。无需导入、拉取或访问此前自定义 V101 镜像。编译器包是独立二进制依赖，非 Docker 镜像，安装到隔离的 `/opt/dsv41-triton371`，不会覆盖全局 Triton 包。

V101 的 Triton 自报版本为 3.7.1，但其多个编译库与 PyPI 同版本 wheel 的字节不同。为保持冻结 kernel 的编译路径，必须使用这里提供并固定 SHA256 的编译器；`pip install triton==3.7.1` 不能替代此依赖。`compiler_dependency_lock.json` 固定压缩包身份，`compiler_runtime_sha256.json` 固定每个源文件/动态库身份；包内保留原许可文件。

```bash
# 在已应用补丁的官方源码根目录执行
docker pull lmsysorg/sglang@sha256:5fc09edb6a0bb1d5b6992b543723c66d08f86d7a507e951e87e0d05db4ac766e
python3 examples/dsv41_sm120_v101/prepare_build.py \
  --compiler-archive /absolute/path/to/dsv41_v101_triton371_cp312_linux_x86_64.tar.gz
docker build --network=none --pull=false \
  -f examples/dsv41_sm120_v101/Dockerfile \
  -t dsv41-flash-sm120:v101-standalone-20261027 .
python3 examples/dsv41_sm120_v101/reproduce.py \
  --image dsv41-flash-sm120:v101-standalone-20261027 --check-image
```

`prepare_build.py` 校验归档身份并放入 Git 忽略的 `vendor_compiler/`；这份二进制归档不嵌进 format-patch，随交付另外下载。官方镜像和依赖包已下载到本地后，Docker build 的 RUN 步骤可完全断网。Dockerfile 的两个 FROM 都是上述官方 digest；所有模型、hook 和 FlashInfer 覆盖源码来自 patched checkout。

源码校验包括 28 个关键 SGLang 文件、106 个冻结文件、36 个 FlashInfer 覆盖文件、434 个 FlashInfer moe_ep 原生依赖文件、attention 原生源码、完整编译器文件清单与系统 PTXAS。检查均不占用 GPU。

这里验证的是指定的官方 0.5.22 CUDA 13 环境，不能只凭 `sglang==0.5.22` 的包版本推断任意 CUDA/PyTorch/FlashInfer 组合都可运行。`official_environment_packages.json` 记录官方基线的包版本，构建以固定官方镜像为推荐入口。更换系统/CUDA/PyTorch/FlashInfer 或从裸 OS 重新配环境，需要重新通过相同的依赖与 GPU 验证。

## 6. 启动与 benchmark

要求 Linux x86_64、Python >=3.10、Docker/NVIDIA Container Toolkit、8 张独占空闲 SM120、可用 RDMA、足够 CPU 内存与磁盘；驱动应兼容 CUDA 13.0。先准备 `MODEL.json` 中固定 revision 的完整 checkpoint。

```bash
TASK_DIR=examples/dsv41_sm120_v101
bash "$TASK_DIR/launch_server.sh"   --model-path /home/scratch/checkpoints/DeepSeek-V4.1-Flash   --scratch /home/scratch/dsv41_v101 --run-id customer_service_01   --image dsv41-flash-sm120:v101-standalone-20261027

# 停止本次服务并释放 GPU
python3 "$TASK_DIR/stop_server.py" /home/scratch/dsv41_v101/customer_service_01

# 完整性能复现须使用另一个唯一 run-id
bash "$TASK_DIR/benchmark.sh"   --model-path /home/scratch/checkpoints/DeepSeek-V4.1-Flash   --scratch /home/scratch/dsv41_v101 --run-id customer_bench_01   --image dsv41-flash-sm120:v101-standalone-20261027
```

仅预览命令可加 `--dry-run`。启动器拒绝覆盖结果目录、拒绝使用已有 GPU compute 进程的节点；只停止本次创建的容器。

工作负载：ISL 51200/61440/71680/81920/92160/102400，prefix ratio 0.92，seed 20260924，输出 1 token；正式吞吐请求数 85/70/60/55/45/45，共 360 个。吞吐只统计名义未缓存 suffix tokens / 原始 wall time；另有每档 5 次串行 TTFT。原始 V101 参考为 35,935–38,169 tokens/s，详见 `RESULTS.json`。

## 7. 验证和精度边界

补丁整理的验证记录放在外层 `VALIDATION.json`，区分本次源码/构建检查与原镜像性能复现。原交付镜像 2026-10-26 的 GPU 验证记录为 `DELIVERY_VALIDATION_REFERENCE.json`，不可将其写成新镜像本次重测。

V101 使用 bounded replay 和快速算子。全部 Top6、原 packed 权重及原 source KV 的保留不等于整模型精度一致；本版本未完成整模型任务精度验收。

## 8. 文件导航

- 直接 SGLang 改动：根目录 `python/sglang/` 下的 6 个文件。
- 原始配置和冻结代码：`payload/`。
- FlashInfer/Cake 覆盖源码：`third_party/flashinfer_overlay/`；版权与许可头保持原样。
- SHA 与依赖基线：`BASELINE.json`、`SGLANG_SOURCE_DIFF.json`、`image_source_expected.json`、`runtime_manifest.json`、`FILES.sha256`。
- Dockerfile、overlay 安装器、源码校验器和可移植启动/benchmark 脚本：本目录。

编译器归档 SHA256：`2d1a94c226c279c2725165fa49ee1c9563dd49d20461b2cdbdd2b8f58e7a3ad9`。依赖包不包含 checkpoint，也不包含编译缓存。
