# PRO5000 上 DeepSeek-V4.1-Flash 的 DeepEP V1 low-latency 修复报告

## 1. 结论与阅读范围

2026-10-22，在 `maas_pro5000_141` 的 `dsv4.1f_decode_ep32_yl` 容器内，DeepSeek-V4.1-Flash-1017 已完成单机 8 卡、关闭 DSPARK 的 DeepEP V1 low-latency 启动与生成验证。修复包含 DeepEP 的 SM120 构建和 combine 资源适配，以及 SGLang 的 transport、scale 布局、量化粒度和量化格式集成。容器全局 DeepEP 安装保留原样，实验脚本通过 `PYTHONPATH` 加载隔离 wheel。

这次问题有两条需要分别解释的故障链：服务初始化多次以 `Capture cuda graph failed` 退出，内层异常先后指向缺少可执行 kernel、scale 布局错误和 GEMM scale 形状不匹配；在独立通信探针中还定位到 combine 的单 block 共享内存超限。这些阻断消除后，服务能够返回 HTTP 响应，却仍因 FP8 payload 与 scale 的数值语义不一致产生错误答案。后者通过真实生成才暴露，基础通信探针通过无法覆盖它。

下文先说明一批 token 正常怎样经过专家通信和计算，再沿实际暴露顺序解释各层约束。所有运行结论来自当次已保存的日志与工具记录；本次写报告只读取既有材料，没有启动服务、重跑测试、压测或修改运行配置。文中的历史监听地址不表示报告阅读时服务仍在线。

### 1.1 环境、源码与实验目录

| 项目 | 当次现场记录 |
|---|---|
| 主机与容器 | `maas_pro5000_141` / `dsv4.1f_decode_ep32_yl` |
| GPU | 8 张 RTX PRO 5000，SM120；当次查询每卡 110 个 SM，单 block opt-in 共享内存上限 101376 bytes |
| 软件 | CUDA 13.0；PyTorch `2.14.1+cu130`；Python 3.12 |
| SGLang 基础版本 | 分支 `deepseek_v4.1_flash_pro5000_hier_dp_comm_4level`，基础 HEAD `28f64178b0c`；实际工作树包含本次修复 |
| DeepEP 修复起点 | `sgl-project/DeepEP` 的 `sgl-deepep` 分支，固定 commit `fde9a813271be9b4e66251a8dbf8f26fd274b4f4` |
| 原始安装包 | `sgl-deep-ep==0.1.2.post1`；该版本号不能证明原始二进制的精确构建 commit |
| 模型 | `/data/models/DeepSeek-V4.1-Flash-1017`；官方 FP8 dense + MXFP4 routed experts |
| 并行与后端 | TP8 / attention-DP8 / EP8；`deep_gemm` runner；`deepep` A2A；`low_latency` 模式 |
| 范围约束 | 纯文本，DSPARK 关闭；prefill CUDA Graph 关闭，decode CUDA Graph 开启 |
| 历史监听地址 | `http://10.101.0.141:30141`；脚本默认端口仍为 30000，当次显式设置 `PORT=30141` |

DeepEP 的公开基础源码见[固定 commit](https://github.com/sgl-project/DeepEP/tree/fde9a813271be9b4e66251a8dbf8f26fd274b4f4)。本报告引用的修复后代码还包含实验补丁，不能把这个基础 commit 当作最终 wheel 的完整身份。

源码选择以复用现场 `sgl-deep-ep` 的打包路径和 `deep_ep.Buffer` 的 V1 接口为约束，修复副本固定到上述 commit，随后逐项补齐已暴露的问题。实验没有比较多个 DeepEP 版本的性能，也没有把“分支内同时提供 V2”理解为本次启用了 V2。

为避免重复长路径，以下使用三个路径前缀；它们是文档中的路径简称，不是程序变量：

- `S`：`/cfs/yuliangylli/projects/sglang-internal`，现场 SGLang 工作树。
- `E`：`/cfs/yuliangylli/projects/pro5000_ds_v4.1f/1022_try_deepep_v1_no_dspark`，实验目录。
- `D`：`E/repair/DeepEP`，包含本次修改的 DeepEP 源码副本。

SGLang 引用的文件路径相对于 `S`；DeepEP 引用的文件路径相对于 `D`。行号对应本次核对的修复后快照。旧实现通过保存的补丁和失败日志核对，后文会明确区分。

## 2. 正常情况下，一批 token 怎样经过 DeepEP

模型收到请求后，prefill 处理输入 token，decode 逐步产生新 token。每个 token 在某层进入 routed MoE 时，会按路由结果选择 6 个专家；专家参数分布在 8 个 EP rank 上，因此一个 rank 的 token 可能需要发给其他 rank 持有的专家。DeepEP 的 dispatch 负责把输入行送到专家所在的 rank，DeepGEMM 负责专家矩阵计算，combine 再把专家结果按路由权重汇总回 token 的来源 rank。关闭 DSPARK 后，这条路径只服务目标模型，无需处理 target/draft 两套模型的通信资源契约。

这里的 rank 是进程在并行组内的编号；本次每卡一个 rank。DeepEP 的 `Buffer` 是持有 NVSHMEM 通信资源、接收存储、运行时状态和 hook 的通信对象。它与 CUDA kernel 的共享内存属于不同层次：前者在显存中为通信提供持久容量，后者由每个 thread block 在 kernel 启动时申请，用于局部流水线。整卡还有空闲显存，无法保证某个 block 的共享内存申请合法。

专家端一次计算分为 gate/up projection、带限制的 SwiGLU 激活与再量化、down projection。gate/up 把输入 hidden state 变成两部分中间结果，激活将它们合成 down projection 的输入。矩阵计算同时消费低精度 payload 和对应的 scale；二者共同定义近似数值。FP8 表示输入或中间 activation，MXFP4 表示专家权重，不能把这两者的 scale 分组粒度混为一谈。

### 2.1 数量、容量与 scale 的单位

下表先区分真实数据量和预留容量，后续错误中的形状均可由这些量推得。

| 对象 | 本次值或形状 | 含义 |
|---|---|---|
| 模型 hidden 宽度 | 5120 元素 / token 行 | dispatch 输入和 combine 输出的行宽 |
| routed experts | 全局 384 个，每 rank 48 个 | 专家参数的分布，不是请求数 |
| top-k | 6 个专家 / token | 同一 token 的多个专家计算结果最终加权汇总 |
| dispatch capacity | 每来源 rank 最多 256 个 token 行 | `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256` |
| 单专家接收容量 | `8 × 256 = 2048` 行 | 预留给所有来源 rank 的接收槽；实际有效行数由 `masked_m` 描述 |
| rank 内接收 payload | `[48, 2048, 5120]` | masked GEMM 的容量形状，不能把所有行都当作有效输入 |
| LL 输入 activation scale | 每 128 元素一组，共 40 组 / 行 | FP32 scale 时为 `[48, 2048, 40]` |
| packed UE8M0 scale | 4 个 8-bit exponent 装入一个 int32，共 10 个 int32 / 行 | 逻辑分组仍为每 128 元素一组，打包只改变存储格式 |
| 专家中间宽度 | 2304 元素 / 行 | gate/up 合计输出宽度为 4608；激活后的 down 输入宽度为 2304 |
| 本次 down activation 分组 | 每 32 元素一组，共 72 组 / 行 | packed scale 的最后一维为 18 个 int32 |

`masked_m` 给出每个本地专家真正收到的有效行数。masked GEMM 和激活 kernel 只应计算相应的有效前缀；其余槽位用于容量预留和 CUDA Graph 的静态形状。一次只有一个用户请求，也仍然可能触发 EP 组内所有 rank 的协作。

UE8M0 是只存指数的 8-bit scale 格式，普通正数对应 2 的整数次幂。所谓 scale recipe 描述矩阵的哪些维度共享一个 scale；本报告主要关注 recipe 的第二个数，即沿输入通道 K 每多少元素共用 scale。packed int32 则是把四个这样的 exponent 放在一起，与 recipe 属于不同维度的约束。

SGLang 的 LL 适配器明确把 dispatch 输入的 activation 分组写为 128。以下是 `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:1345-1352` 的连续局部片段，展示传给 GEMM 的元数据；它不是独立可执行程序。

```python
    return DeepGemmRunnerInput(
        hidden_states=hidden_states,
        hidden_states_scale=hidden_states_scale,
        use_masked_gemm=True,
        masked_m=masked_m,
        expected_m=expected_m,
        activation_scale_block_size=128,
    )
```

这解释了为什么第一次 gate/up GEMM 应使用 activation group 128。down activation 在激活之后重新量化，其粒度来自另一处配置；它无需沿用 dispatch 的粒度。后面出现的 recipe 错误正发生在这个边界。

### 2.2 为什么尚未接收请求，启动也会走到这里

服务启动会先加载权重、分配 KV cache，再用 warmup forward 捕获 decode CUDA Graph。warmup 同样执行 MoE dispatch、专家计算和 combine，因此底层错误可以在 HTTP 服务 ready 前暴露。初始化入口会把内部的 `RuntimeError` 包装成 `Capture cuda graph failed`；这一外部现象需要与原始异常一起阅读，下一节给出对应关系。

本报告修复收尾的历史日志 `E/logs/141_deepep_v1_ll_sm120_ue8m0_fixed_20261022T150840Z.log:396-403` 记录实际 decode graph batch 档位为 `[1, 2, 4, 8, 12, 16, 24, 32]`，而 CLI 配置中的 `--cuda-graph-max-bs-decode` 为 128；报告采用日志中的实际捕获档位。随后为 BS5/20/40 增加精确图档并提高请求上限的性能实验属于后续轮次，不替换这里的故障现场配置。attention-DP8 下 CLI prefill chunk 也会被调整为 rank-local chunk，二者都不能直接按命令行数字解释物理执行量。

### 2.3 日志里的 `Capture cuda graph failed` 怎样对应内部故障

捕获初始化流程包括模型 warmup、首次执行时的编译准备和 GPU 工作捕获。同一个初始化入口可以转报不同的内部异常，因此最后一行中的 “capture failed” 只能先定位到失败阶段，尚未指出哪条计算约束失效，也不能单凭这行认定错误发生于 CUDA stream 正在录制的时刻。

以下连续局部片段来自未经本次修复改动的 `S/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:513-519`。它回答外层错误如何产生：捕获入口接住原始异常，把消息保存在 `e` 中，再追加统一诊断提示；这段摘录不是独立可执行程序。

```python
        try:
            with model_capture_mode():
                self.capture()
        except RuntimeError as e:
            raise Exception(
                f"Capture cuda graph failed: {e}\n{CUDA_GRAPH_CAPTURE_FAILED_MSG}"
            )
```

`except` 没有按 out-of-memory、通信 kernel 或 tensor 布局对异常分类。因此，三次完整模型启动可以呈现相同的外层标题，而真正需要修改的对象不同。下表按暴露顺序列出原始日志的对应位置，表中错误文字为各次外层异常的实际前缀。

| 启动尝试 | 外层 Capture 报错与原始日志位置 | 对应内部故障及修复章节 |
|---|---|---|
| 原始已安装 wheel | `Capture cuda graph failed: CUDA runtime exception`；`E/logs/141_deepep_v1_ll_no_dspark_20261022T133923Z.log:431-466` | `cudaErrorSymbolNotFound`，补齐可执行的 SM120 code image；见第 3 节 |
| SM120 构建和 combine 资源修复后 | `Capture cuda graph failed: RuntimeError when making fake tensor call`；`E/logs/141_deepep_v1_ll_sm120_repaired_20261022T140257Z.log:625-644` | FakeTensor 检查发现 uint8 scale 的最后一维 stride 为 2048，无法直接 view 成 int32；见第 5.1 节 |
| scale 布局修复后 | `Capture cuda graph failed: Assertion error`；`E/logs/141_deepep_v1_ll_sm120_scale_fixed_20261022T141552Z.log:453-488` | down GEMM 的 scale 宽度与声明的 activation recipe 不一致；见第 5.2 节 |

第一份日志的 `462-465` 行还包含下面的统一建议；另外两份失败日志也附加了同样的建议。

```text
Possible solutions:
1. set --mem-fraction-static to a smaller value (e.g., 0.8 or 0.7)
2. set --cuda-graph-max-bs-decode to a smaller value (e.g., 16)
3. disable decode CUDA graph by --cuda-graph-backend-decode=disabled. (Not recommended. Huge performance loss)
```

这些建议来自上述无条件追加的 `CUDA_GRAPH_CAPTURE_FAILED_MSG`，不能用作已确认显存不足的证据。这里已定位的三个内部约束分别是架构代码可执行性、dtype-view 的字节连续性和 GEMM 的 scale 分组声明；本次逐项恢复这些约束，最终仍然开启 decode CUDA Graph，并完成第 7 节记录的八 rank 捕获与生成验证。

表中第一项修复后，独立通信探针还先暴露了第 4 节的 combine 共享内存错误；探针通过后，完整模型才继续走到第二项。该共享内存异常的证据来自独立 probe，本文不把它另列成一条已观测的完整服务 Capture 外层报错。这样可以保留故障的真实暴露顺序，也能区分通信探针与模型启动分别证明了什么。

## 3. 第一层：先让正确架构的通信 kernel 能够启动

正常调用链已经表明，即使关闭 DSPARK，V1 通信 kernel 仍是完整模型启动的必经路径。进入这条路径前，第一次脚本尝试还碰到了一个参数前提：日志 `E/logs/141_deepep_v1_ll_no_dspark_20261022T133711Z.log:7-28` 记录 CLI chunk 1024 在 DP8 下变为 128，而 DSV4 的 KV page size 为 256，触发 `chunked_prefill_size must be divisible by page_size`。脚本随后使用 CLI chunk 2048，对应 rank-local 256，并把 dispatch capacity 保持为 256。这是启动参数的对齐修正，尚未验证 DeepEP 通信能力。

对齐问题消除后，权重和 KV cache 初始化完成，执行进入 decode graph warmup。日志 `E/logs/141_deepep_v1_ll_no_dspark_20261022T133923Z.log:430-431` 在 `low_latency_dispatch` 内报告：

```text
RuntimeError: CUDA runtime exception (/tmp/sgl-deep-ep-build.PZCVCC/csrc/kernels/legacy/internode_ll.cu:769): 500 (cudaErrorSymbolNotFound, named symbol not found)
```

当次对原始已安装扩展执行 `cuobjdump` 的工具记录只列出 SM90、SM100、SM103 code image，没有 SM120 code image，也未发现可用 PTX。打包源码还提供了独立的解释：原脚本会覆盖调用者设置的架构列表。下面是保存于 `E/repair/deepep_sm120.patch:139-144` 的实际差异，对应 `D/sgl_deep_ep/build_sgl_deep_ep.sh:137`。

```diff
-export TORCH_CUDA_ARCH_LIST="9.0;10.0;10.3"
+export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0;10.0;10.3}"
```

旧实现使外层设置的 `12.0` 失效，构建产物仍缺少目标架构。修复后保留调用者的显式值，实验构建 wrapper 设置 `TORCH_CUDA_ARCH_LIST=12.0` 和 `DISABLE_AGGRESSIVE_PTX_INSTRS=1`，用 CUDA 13.0 构建隔离 wheel。后续探针已经越过 dispatch 并在 combine 报出另一个错误，证明原来的首个 kernel 启动阻断已被跨过；仅凭 symbol-not-found 本身不能推出后面的通信、计算和模型数值都正确。

### 3.1 PCIe-only transport 的选择属于另一项前提

架构代码可执行以后，通信仍需使用符合现场拓扑的 transport。PRO5000 现场没有 NVLink，而 V1 `Buffer` 的 `allow_nvlink_for_low_latency_mode` 默认值为 `True`。库在 `D/deep_ep/buffers/legacy.py:55-58` 明确警告 PCIe 连接可能与 hook 模式产生内存顺序问题；`108` 行还会按构造参数重写环境变量：

```python
            os.environ['NVSHMEM_DISABLE_P2P'] = '0' if allow_nvlink_for_low_latency_mode else '1'
```

因此，在外层单独设置 `NVSHMEM_DISABLE_P2P=1` 无法保证其值进入 NVSHMEM 初始化。SGLang 修复后在 `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:290-292` 显式传入库已经提供的参数：

```python
        if not _is_npu and get_platform().is_sm120:
            # SM120 has no NVLink; PCIe P2P does not satisfy the LL hook ordering.
            buffer_kwargs["allow_nvlink_for_low_latency_mode"] = False
```

后续数值探针和完整服务均使用该选择。这里恢复的是库声明的 transport 前提；实验没有专门打开 NVLink 选项做故障对照，也没有把之前的 symbol-not-found 归因于 PCIe 内存顺序。到这里，下一项仍待解释的是：dispatch 已经执行，为什么 combine 仍无法启动。

## 4. 第二层：整卡显存够用，combine 的单 block 共享内存仍超限

补入 SM120 code image 后，8-rank 通信探针的 dispatch 得以执行，随后在 ordinary LL combine 的启动准备阶段失败。`E/repair/probe_v1_ll_sm120.log:18` 保存的失败点为：

```text
cudaFuncSetAttribute(combine_func, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size) == cudaSuccess
```

这条调用设置 kernel 单个 block 可使用的动态共享内存。`D/csrc/kernels/legacy/launch.cuh:45-47` 随后把同一个 `smem_size` 交给 `cfg.dynamicSmemBytes`；失败发生在资源配置阶段。该堆栈与后面的数值异常属于不同失效条件。

### 4.1 原来的 warp 数怎样放大局部资源需求

普通 combine 的发送侧给每个 warp 准备独立的分阶段 TMA 缓冲。TMA 用于异步搬运局部数据；其 buffer 和同步元数据占用 block 共享内存。原实现按固定 32 个 warp 的预算划分 expert group，未根据目标设备的单 block 上限限制发送 buffer 总量。

修复先在 `D/csrc/legacy/buffer.hpp:125-128` 读取并缓存设备属性 `sharedMemPerBlockOptin`，通过 `csrc/kernels/legacy/api.cuh` 和 combine 调用传入该上限。以下连续片段来自修复后的 `D/csrc/kernels/legacy/internode_ll.cu:1884-1897`，展示预算如何实际影响 launch geometry。

```cpp
    constexpr int kNumStages = 3;
    constexpr int kNumMaxUnrolls = 4;
    constexpr int kMaxNumGroups = 2;
    const int num_meta_bytes = hidden / 128 * 4;
    const int num_send_tma_bytes = 32 * sizeof(int4) * kNumMaxUnrolls + 16;
    const int smem_per_send_warp = kNumStages * num_send_tma_bytes + num_meta_bytes;
    // Keep the original 32-warp layout when it fits; SM120 needs fewer send warps.
    const int max_num_warps = min(32, max_shared_memory_per_block / smem_per_send_warp);
    const int num_warp_groups = ceil_div(num_experts, num_device_sms);
    const int num_warps_per_group = max_num_warps / num_warp_groups;
    const int num_recv_per_sm = ceil_div(num_combined_tokens, num_device_sms);
    EP_HOST_ASSERT(num_warp_groups > 0 and num_warps_per_group > 1 and num_recv_per_sm >= 0);

    const auto num_warps = num_warp_groups * num_warps_per_group;
```

代入 hidden 5120 和 `sizeof(int4)=16 bytes`，每个发送 warp 需要 `3 × (32 × 16 × 4 + 16) + 160 = 6352 bytes`。设备上限最多容纳 15 个这样的 warp；384 个专家和 110 个 SM 形成 4 个 warp group，向下整除后每组 3 个 warp，实际共 12 个。这里的 group 是一个 block 内的工作划分，与跨 GPU 的 EP 通信组不同。

设备端按 `warp_id / num_warps_per_group` 和取模确定 group 与组内编号，再以 `num_warps_per_group` 为步长遍历待发送行（`internode_ll.cu:1447-1449,1537`）。这组索引使用整数分组，不要求每组 warp 数为 2 的幂；本次每组 3 个仍满足 `>1` 的约束。流水线 stage 数、消息格式和专家归属保持不变。

### 4.2 接收侧还需与设备端的两个 header 对齐

发送预算缩小以后，接收侧可能成为共享内存的主导项。设备端 `internode_ll.cu:1690-1695` 定义每阶段接收 buffer 的大小包含 `16 * 2` 字节 header；旧 host 计算只包含一个 16-byte header。补丁把 host 侧改为 `32 + hidden * 2`，使申请大小与设备端寻址一致。这项修正解决独立的布局一致性缺口；本次日志没有提供接收越界已实际发生的证据。

修复后的 host 计算见 `internode_ll.cu:1910-1918`，以下为连续局部片段：

```cpp
    // Send buffer size
    const int smem_send_size = num_warps * (kNumStages * num_send_tma_bytes + num_meta_bytes);

    // Receive buffer size
    const int num_recv_tma_bytes = 32 + hidden * 2;
    const int smem_recv_size = kMaxNumGroups * (kNumStages * num_recv_tma_bytes + hidden * 2 + kNumStages * num_meta_bytes * 3);

    // Total requirement
    const int smem_size = max(smem_send_size, smem_recv_size);
```

发送与接收阶段复用同一段 block 共享内存，因此最终取两者最大值。下表是按源码公式和当次设备属性计算的资源需求，属于源码推导，未把它当作 allocator 测量值。

| 项目 | 原始 SM120 重编版本 | 修复后版本 |
|---|---:|---:|
| 实际发送 warp 数 | 32 | 12 |
| 发送侧共享内存 | 203264 bytes | 76224 bytes |
| 接收侧共享内存 | 84896 bytes | 84992 bytes |
| 最终动态共享内存申请 | 203264 bytes | 84992 bytes |
| 设备单 block opt-in 上限 | 101376 bytes | 101376 bytes |

旧发送需求已足以解释资源设置失败。修复后两侧需求均处于上限以内；减少的是局部并行发送资源，没有新增持久通信 buffer，也没有扩大设备上限。历史附录曾把修复后总量写成 85024 bytes，本次按完整公式核对后的正确值为 84992 bytes。

这项算法保留在资源够用设备上的原有 32-warp 几何，但它没有保证任意 hidden size、专家数或 overlap 变体都可运行：接收侧仍须满足设备上限，每组 warp 数仍须大于 1，原有 `cudaFuncSetAttribute` 检查继续保留。修复后的 BF16/FP8 identity-expert 探针通过，接下来才把这条通信路径接回完整专家计算。

## 5. 第三层：通信通过以后，专家计算仍有两处集成阻断

identity-expert 探针把接收数据还原为 BF16，再直接作为专家输出进行 combine，用于验证路由、接收数量和加权汇总。它没有执行真实 gate/up GEMM、SwiGLU 和 down GEMM。完整模型因而能够继续暴露通信探针未覆盖的消费端契约。

### 5.1 列主序 scale 无法直接按连续字节重解释

第一次接回完整模型时，日志 `E/logs/141_deepep_v1_ll_sm120_repaired_20261022T140257Z.log:418-420,582-591,625-636` 把失败定位在 BS32 的捕获初始化流程，外层完整标题为 `Capture cuda graph failed: RuntimeError when making fake tensor call`，并指向 `_cast_to_e8m0_with_rounding_up`：

```text
self.stride(-1) must be 1 to view Byte as Int (different element sizes), but got 2048
```

现场 scale 的逻辑形状为 `[48, 2048, 40]`。DeepEP 为 GEMM 返回列主序 scale，最后一维 stride 为 2048；它表示相邻 scale 组在底层存储中相隔 2048 个元素。原来的 `exp.to(torch.uint8)` 保留了这种布局，随后 `.view(torch.int)` 需要把最后一维相邻的四个字节合成一个 int32，连续性前提不成立。TorchDynamo 在为 `torch.compile` 跟踪算子时，用 FakeTensor 检查形状、dtype 和 stride；它在这一步就发现非法 view，随后该异常被第 2.3 节的捕获入口再次包装。这里涉及两种不同层次的图：TorchDynamo 的 FX 算子图与 CUDA Graph 的 GPU 工作捕获；日志支持布局约束失效，未进一步证明某个特定编译器优化 pass 或 CUDA 录图原语有问题。

`python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:104-106` 的修复在已有类型转换时直接指定目标存储格式，实际差异如下：

```diff
-    new_x = exp.to(torch.uint8).view(torch.int)
+    new_x = exp.to(torch.uint8, memory_format=torch.contiguous_format).view(torch.int)
     return new_x.transpose(1, 2).contiguous().transpose(1, 2)
```

uint8 转换的输出先满足 dtype-view 所需的连续字节关系，既有的 transpose/contiguous/transpose 再生成下游需要的列主序结果。这里仍有类型转换和原有布局物化；不能把整体称为零复制。修复避免的是在转换之后再额外插入一次独立 `.contiguous()`。

当次 `(48, 2048, 40)` 行主序和列主序 scale 检查均通过，包括更换输入后的 CUDA Graph replay。该局部检查证明字节打包和布局恢复，却没有证明 payload 与打包后 scale 的数值语义匹配；第 6 节会解释这个缺口如何形成静默错误。

### 5.2 down activation 的 group 32 被错误声明成 group 128

布局阻断消除后，执行已经越过 gate/up GEMM 和激活，随后在 down GEMM 的 scale 形状检查中失败。日志 `E/logs/141_deepep_v1_ll_sm120_scale_fixed_20261022T141552Z.log:443-453` 指向 `_run_masked_gemm` 的第二次 GEMM；`481-488` 行又将它包装成 `Capture cuda graph failed: Assertion error`。这次与前一次共享外层捕获入口，但执行已推进到新的消费端检查，其原始条件为：

```text
sf.size(-1) == ceil_div(k, gran_k * (sf_dtype == torch::kFloat ? 1 : 4))
```

此时 down 输入宽度 K 为 2304。checkpoint 的 `quantization_config.weight_block_size` 为 `[32, 32]`，当前 masked 路径把第二项作为激活后再量化的 group size。`deep_gemm.py:830-841` 将这个 `scale_block_size` 传入 `_varlen_deep_gemm_silu_mul_quant`；在 `867-871` 行又用它请求 down GEMM 的 recipe：

```python
        recipe_a_down, _ = quant_info.scale_recipes(
            activation_block_size=scale_block_size,
            hidden_size=down_input.shape[-1],
            activation_scale_width=down_input_scale.shape[-1],
        )
```

这个调用传入了正确的 32，但旧 `scale_recipes` 的 FP4 分支忽略该参数，固定返回 activation group 128。真实数据按 group 32 生成 72 个 exponent，打包后宽度为 18；GEMM 根据声明的 group 128 期待 `ceil(2304 / (128 × 4)) = 5` 个 int32。检查因此在消费端失败，问题起点是 recipe 与生产出来的 scale 粒度不一致。

修复保留 FP4 weight recipe `(1, 32)`，使 activation recipe 跟随明确传入的元数据。实际差异保存于 `E/repair/sglang_sm120_ue8m0_layout.patch:21-27`，对应 `deep_gemm.py:336-338`：

```diff
         if self.is_fp4_experts:
-            return (1, 128), (1, 32)
+            return (1, activation_block_size or 128), (1, 32)
         return None, None
```

dispatch 输入仍声明为 group 128，down 输入则声明为 group 32；权重和其 scale 没有转换。实际 mixed FP8 × packed-FP4 masked GEMM 已验证这两种 activation 粒度，包含逐组变化的 A/B scale 和与独立反量化 FP32 matmul 的数值对照。执行到这里，完整服务已经能启动，但正确的 shape 还不足以保证正确的数值。

## 6. 最后一层：payload 与 scale 不匹配使服务启动后答错

前面两个集成阻断修复后，服务进入 ready，单请求 `17 + 25` 返回 `42`。随后 8 个简单算术输入只通过 4 个答案检查，`8 + 19` 返回 `8.2`，`13 + 71` 返回 `90`。把同一组输入改成串行执行，仍得到相同的错误结果；`E/repair/serving_diagnostic_tmp.py.log:1-17` 保存了完整响应。这个对照削弱了“仅由并发竞争造成”的假设，但它本身尚未指出哪个数值边界出了问题。

### 6.1 生产者和消费者对 SM120 使用了不同条件

要解释这些响应，需要回到 dispatch 如何产生 FP8 payload 和 scale。SGLang 的 `python/sglang/srt/layers/deep_gemm_wrapper/configurer.py:55-60` 已经把“SM100 的特定架构判断”和“DeepGEMM 使用 UE8M0 的能力判断”分开：

```python
ENABLE_JIT_DEEPGEMM = _compute_enable_deep_gemm()

DEEPGEMM_BLACKWELL = ENABLE_JIT_DEEPGEMM and get_platform().is_sm100
DEEPGEMM_SCALE_UE8M0 = ENABLE_JIT_DEEPGEMM and (
    get_platform().is_sm100 or get_device_sm() in (120, 121)
)
```

本次 JIT DeepGEMM 启用，SM120 对应 `DEEPGEMM_BLACKWELL=False`、`DEEPGEMM_SCALE_UE8M0=True`。消费者 `_run_masked_gemm` 在 `deep_gemm.py:758-766` 根据后者决定需要 packed UE8M0，遇到 FP32 scale 时调用向上取整转换。旧 dispatch 却根据前者设置 `round_scale` 和 `use_ue8m0`，于是两个选项都为 False，输出采用普通 FP32 scale 的 FP8 payload。

消费端对 scale 的处理可以直接核对以下连续片段（`deep_gemm.py:758-766`）：

```python
        if deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
            if hidden_states_scale.dtype != torch.int:
                b, s_mn, s_k = hidden_states_scale.shape
                assert s_mn % 4 == 0 and s_k % 4 == 0, (
                    f"scales must be aligned to 4, but got ({b}, {s_mn}, {s_k})"
                )
                hidden_states_scale = _cast_to_e8m0_with_rounding_up(
                    hidden_states_scale
                )
```

这个分支只更新 `hidden_states_scale`，没有对 `hidden_states` 的 FP8 payload 重新量化。现场 FP32 scale 满足形状对齐条件，所以布局阻断修复以后，scale 会经过转换后继续进入 GEMM。

这两个选择各自能够生成形状合法的数据，合在一起却破坏了生产者与消费者的数值约定。第 5.1 节修复后，消费者可以合法地打包 scale，数值偏差便不再被布局异常遮住。

### 6.2 单独把 scale 向上取整为什么会改变 activation

下面是未经本次修改的 DeepEP 量化逻辑，位于 `D/csrc/kernels/legacy/utils.cuh:494-503`。`amax` 是一个量化组内的最大绝对值；`scale` 用来把输入放大后转成 FP8，`scale_inv` 是接收端反量化需要乘回的系数。

```cpp
__forceinline__ __device__ void calculate_fp8_scales(float amax, float& scale, float& scale_inv, bool round_scale) {
    if (round_scale) {
        auto exp_scale_inv = fast_log2_ceil(amax * kFinfoAmaxInvE4M3);
        scale = fast_pow2(-exp_scale_inv);
        scale_inv = fast_pow2(exp_scale_inv);
    } else {
        scale_inv = amax * kFinfoAmaxInvE4M3;
        scale = kFinfoAmaxE4M3 / amax;
    }
}
```

E4M3 的最大有限值在这里为 448。用反量化系数 `s` 表示 `scale_inv`，普通模式相当于 `s = amax / 448`、`q = FP8(x / s)`，消费端重建 `q × s`。如果消费端只把系数改为 `s' = 2^ceil(log2(s))`，仍使用原来的 q，则实际得到 `q × s'`。对正常正数 scale，放大比例 `s'/s` 落在 `[1, 2)`；这项比例来自代码推导，不是对真实 activation 的逐层测量。

下面是说明机制的条件算例，假设一个组的普通反量化系数为 0.3、其中一个元素为 0.75，并忽略其他误差；它不冒充现场 tensor 快照。

| 量 | 错误路径：量化后只修改 scale | 修复路径：量化时就使用最终 scale |
|---|---:|---:|
| 生成 FP8 payload 时使用的反量化系数 | 0.3 | 0.5 |
| FP8 payload q | 2.5 | 1.5 |
| GEMM 消费的反量化系数 | 0.5 | 0.5 |
| 重建值 | 1.25 | 0.75 |

真实模型中不同组的放大比例可以不同，之后还会进入矩阵投影、激活和路由相关计算。源码足以证明输入语义被改变；报告不进一步编造某一层、某个通道如何恰好产生文本 `8.2` 的轨迹。

### 6.3 修复必须在 dispatch 量化时恢复约定

最终修复让 dispatch 根据 consumer 同样使用的 `DEEPGEMM_SCALE_UE8M0` 选择选项，见 `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:827-838`。下面是 `E/repair/sglang_sm120_rdma_only.patch:30-40` 保留的连续局部差异，两个参数的条件一起改变，外围的 FP8 分支保持不变：

```diff
             dict(
                 round_scale=deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
-                and deep_gemm_wrapper.DEEPGEMM_BLACKWELL,
+                and deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                 use_ue8m0=deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
-                and deep_gemm_wrapper.DEEPGEMM_BLACKWELL,
+                and deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
             )
             if self.use_fp8
             else dict()
```

同一函数在 `843-865` 行将整个 `fp8_deepgemm_scale_opts` 传给 `buffer.low_latency_dispatch`；库绑定在 `D/deep_ep/buffers/legacy.py:618-626` 把这两个参数继续传入 runtime。SM120 现在同时选择 rounded scale 和 packed UE8M0，前述底层函数在生成 payload 之前就成对改变 `scale` 与 `scale_inv`。GEMM 得到的 q 和 scale 因而表示同一组数值。

这次切换不改变专家权重、dispatch 容量或通信消息的路由含义。对现场修复前后相同的算术输入，最终并发请求全部通过，长 decode 也生成了可严格校验的 JSON 序列；第 7 节给出验证边界。形状修复、recipe 修复和 scale 语义修复分别恢复了不同约束，最后一项才切断已发现的静默数值失真路径。

## 7. 验证分别证明了什么

前文已经解释了每个条件怎样失效，验证需要沿同样的边界逐层覆盖。通信探针先确认低层可以完成路由和汇总，独立 GEMM 检查 scale 粒度，再用原始模型路径确认这些组件组合后的用户可见行为。它们的负载、容量和误差口径不同，结果不能互相替代。

| 检查 | 已执行负载与判定 | 已观测结果 | 仍未覆盖 |
|---|---|---|---|
| BF16 / 普通 FP32-scale FP8 通信 | 8 rank，hidden 5120，experts 384，top-k 6，capacity 256；每 rank 2 个不同 token；检查接收计数、weighted identity combine，eager 与两次更换输入的 graph replay | 48 个 rank/case 检查通过；BF16 最大绝对误差 0；FP8 按量化容差检查 | 真实专家计算、满 capacity 负载 |
| 最终 packed-UE8M0 FP8 通信 | 相同拓扑与形状，增加 `--fp8-only --ue8m0`，量化与反量化使用同一 rounded scale | 24 个 rank/case 检查通过；最大绝对误差 0.125，最大 RMSE 0.041395；probe 的 atol=0.012、rtol=0.07 | 全模型精度、吞吐 |
| scale 布局局部检查 | `[48,2048,40]` 的行主序与列主序；检查取整、打包字节、输出布局和更换输入的 graph replay | 当次工具输出 success | 单独证明不了 payload/scale 语义；临时程序已清理，未单独归档该 stdout 文件 |
| mixed GEMM 数值诊断 | FP8 × packed-FP4；E=2、M=16、N=5120、K=2304，两个 expert 的有效行分别为 16 和 7；A/B scale 逐组变化，与独立反量化 FP32 matmul 转 BF16 对照 | activation group 128 / 32 均通过 rtol=0.02、atol=0.5 的检查 | 完整 MoE 的所有输入分布 |
| 原模型单请求与并发 | temperature=0、reasoning_effort=none、max_tokens=64；单请求加 8 个并发算术请求 | 单请求 `17+25=42`；并发 8 个答案全部正确，均正常 stop | 正式 benchmark、长上下文、持续负载 |
| 原模型连续 decode | 31 个 prompt tokens；要求 JSON 数组严格包含 1 至 32；max_tokens=256 | 输出逐项与预期相等，68 个 completion tokens，正常 stop | 其他复杂任务的模型质量 |

FP8 通信的最大绝对误差大于 atol，并不与通过检查冲突：判定使用组合的相对/绝对容差，且 probe 输入不是单位幅值。masked GEMM 的 group-128 诊断最大绝对误差为 8，但相应 BF16 大数值输出满足该检查的相对误差要求；日志没有支持“逐元素无误差”的结论。

修复前的 8 个问题在串行和并发下各有 4 个通过；判定方式为答案包含预期整数，不要求文本完全一致，其中 `2+3` 的回答达到长度上限但包含正确结果。最终同组 8 个问题以并发方式重新验证，全部直接返回正确数字并正常 stop。最终没有额外重跑同组 8 问的串行版本，因此报告只对实际执行的路径作结论。

两轮服务的接口参数相同，最终轮在新进程中启用了 payload/scale 匹配修复；请求集、temperature、reasoning_effort 和 token 上限保持一致。没有设计严格的缓存命中率、调度 batch 或请求时延对照，也没有把串行/并发诊断当成性能实验。prefill CLI chunk 上限对应 local 256，而这些短 prompt 不会把容量用满。

最终服务日志 `E/logs/141_deepep_v1_ll_sm120_ue8m0_fixed_20261022T150840Z.log:396-403,430-433` 保存 8 个 rank 的 decode graph 捕获完成和 application startup complete。生成日志还核对了 `moe_a2a_backend=deepep`、`moe_runner_backend=deep_gemm`、`deepep_mode=low_latency`、`speculative_algorithm=null`、`disable_decode_cuda_graph=false`。当次后续 HTTP health 检查为 200；本次成文没有重新查询在线状态。

本报告的结论限于单机 8 卡、无 DSPARK、纯文本的上述启动与生成 smoke。跨机 EP、DSPARK target/draft Buffer 共存、视觉、独立 fine-grained `overlap=True` combine、满 capacity、长期稳定性、完整精度和性能收益均未验证。LL 返回接收 hook 的机制与该独立 overlap combine 变体需要区分。

## 8. 修改边界、复现入口与证据索引

前面的恢复链路依赖两组修改共同存在。DeepEP 侧使目标架构 kernel 和单 block 资源配置可用；SGLang 侧使拓扑选择、数据布局、粒度和量化语义一致。只复制 wheel 或只修改 Python 选项，均不能完整复现本次修复状态。

### 8.1 实际修改范围

| 范围 | 文件 | 修改职责 |
|---|---|---|
| DeepEP 构建 | `D/sgl_deep_ep/build_sgl_deep_ep.sh` | 尊重显式 CUDA 架构列表 |
| DeepEP runtime 接口 | `D/csrc/legacy/buffer.hpp`、`D/csrc/kernels/legacy/api.cuh` | 缓存并传递单 block 共享内存上限 |
| DeepEP ordinary LL combine | `D/csrc/kernels/legacy/internode_ll.cu` | 限制发送 warp 资源，补齐接收 header 大小 |
| DeepEP 说明 | `D/docs/legacy.md` | 记录实验性 SM120 条件和验证范围 |
| SGLang dispatcher | `S/python/sglang/srt/layers/moe/token_dispatcher/deepep.py` | SM120 RDMA-only；按 UE8M0 consumer 能力选择量化格式 |
| SGLang MoE runner | `S/python/sglang/srt/layers/moe/moe_runner/deep_gemm.py` | 合法打包列主序 scale；尊重实际 activation group |
| 实验启动与构建 | `E/start_decode_ep8_agg.sh`、`E/repair/build_sm120.sh` | 隔离加载修复 wheel，保留构建配置 |

未重写 DeepEP dispatch/combine 协议、消息格式、NVSHMEM 生命周期或专家权重。设备属性仅在 Buffer 构造时缓存，没有增加每次 combine 的设备查询。接收 hook 和通信顺序仍按库原有接口使用。SGLang 源码在共享工作树中修改；DeepEP wheel 通过实验脚本的 `PYTHONPATH` 优先级隔离使用，容器全局 package 保持原样。

### 8.2 保留的构建与探针入口

`E/repair/build_sm120.sh:3-14` 标注源码起点，设置 CUDA/Python 路径、SM120 架构和构建并发，再调用源树内的打包脚本。目录内已保存修复后的完整源树、基础源码归档和补丁；`DeepEP-source.tar.gz` 是初始传输的基础源树，不能直接当作修复后源码。`deepep_sm120.patch` 以该基础版本为起点，已经打补丁的 `DeepEP/` 无需重复应用。

`E/repair/wheels/sgl_deep_ep-0.1.2.post1+cu130-cp312-cp312-linux_x86_64.whl` 是本次重建 wheel；`E/repair/python` 为隔离安装位置。SGLang 的两个补丁分别保存为 `sglang_sm120_rdma_only.patch` 和 `sglang_sm120_ue8m0_layout.patch`。前者的名称沿用早期命名，最终内容同时包含 RDMA-only 与 dispatch UE8M0 选项修复；后者同时包含连续字节布局与 activation recipe 修复。

以下命令用于将来复现最终格式的通信检查，本次写报告没有执行。它需要在 141 宿主机执行、目标容器正常运行、8 张 GPU 可独占使用，并预留 NVSHMEM/RDMA 资源；现有模型服务占卡时不要直接运行。命令会分配 GPU 显存和通信资源，错误由外部 timeout 限时处理。

```bash
RUN=/cfs/yuliangylli/projects/pro5000_ds_v4.1f/1022_try_deepep_v1_no_dspark
docker exec \
  -e PYTHONPATH="$RUN/repair/python" \
  -e GLOO_SOCKET_IFNAME=eth0 \
  -e NCCL_SOCKET_IFNAME=eth0 \
  dsv4.1f_decode_ep32_yl \
  timeout --signal=TERM --kill-after=15s 300s \
  /opt/sglang/bin/python -m torch.distributed.run \
  --standalone --nnodes=1 --nproc-per-node=8 \
  "$RUN/repair/probe_v1_ll.py" --fp8-only --ue8m0
```

完整模型入口仍是 `E/start_decode_ep8_agg.sh`。复现者需要先确认旧进程、端口和 GPU 资源，显式设置期望的 `PORT`；报告不提供自动终止进程或自动覆盖全局安装的操作。生成检查临时脚本已清理，响应和判定日志保留。

### 8.3 日志索引

下表中的文件全部相对于实验目录 `E`。文件名中的时间戳用于辨认实验轮次，不能把它们当作现在的运行状态。

| 证据 | 相对路径与关键位置 | 证明范围 |
|---|---|---|
| 初次参数失败 | `logs/141_deepep_v1_ll_no_dspark_20261022T133711Z.log:7-28` | local prefill chunk 与 KV page 未对齐 |
| 原始 kernel 启动与 Capture 失败 | `logs/141_deepep_v1_ll_no_dspark_20261022T133923Z.log:430-431,459-466` | dispatch 内 CUDA symbol-not-found，以及外层 Capture 包装和统一提示 |
| SM120 初次探针失败 | `repair/probe_v1_ll_sm120.log:18` | combine 动态共享内存属性设置失败 |
| 通信修复通过 | `repair/probe_v1_ll_sm120_smem.log` | BF16 / FP32-scale FP8 eager 与 graph 数值检查 |
| 完整模型 scale-view 与 Capture 失败 | `logs/141_deepep_v1_ll_sm120_repaired_20261022T140257Z.log:418-420,582-591,623-644` | BS32 初始化中的 FakeTensor dtype-view stride 错误，以及外层 Capture 包装 |
| 完整模型 recipe 与 Capture 失败 | `logs/141_deepep_v1_ll_sm120_scale_fixed_20261022T141552Z.log:443-453,481-488` | down GEMM scale 宽度不匹配，以及外层 Capture 包装 |
| 中间服务启动 | `logs/141_deepep_v1_ll_sm120_recipe_fixed_20261022T143013Z.log` | recipe 修复后曾能启动，不代表数值正确 |
| 首次真实生成检查 | `repair/serving_smoke_20261022T144107Z.log` | 单请求成功后，并发检查因错误答案失败 |
| 串行与并发隔离 | `repair/serving_diagnostic_tmp.py.log:1-17` | 同一组输入两种调度方式均为 4/8 通过 |
| mixed GEMM 诊断 | `repair/varied_gemm_diagnostic_tmp.py.log:1` | 两种 activation recipe 与独立反量化参考的数值对照 |
| 最终格式通信探针 | `repair/probe_v1_ll_sm120_ue8m0.log` | rounded packed-UE8M0 数值与 graph 检查 |
| 最终服务启动 | `logs/141_deepep_v1_ll_sm120_ue8m0_fixed_20261022T150840Z.log:396-403,430-433` | 8 rank decode graph 完成与 HTTP application startup |
| 最终单请求与并发 | `repair/serving_smoke_ue8m0_fixed_20261022T151804Z.log:1-11` | 后端配置核对、单请求和 8 并发答案通过 |
| 最终连续 decode | `repair/long_decode_smoke_ue8m0_fixed_20261022T151919Z.log:1` | 68-token JSON 输出严格通过内容检查 |

原始扩展 code image 查询、设备属性查询、scale 布局局部检查和最终 health 检查来自当次会话的工具记录，未全部形成独立归档日志。相应结论在本文中与文件证据分开说明；若只转移日志目录，应同时保留本报告、源码和补丁，避免把不同阶段的成功结果拼成一次并未执行过的验证。
