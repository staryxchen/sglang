# D：encoder SWA 串行 folding 实现方案

## 1. 结论与范围

复核日期：2026-12-02。

- D 的 SGLang：`/cfs/leolingli/glm53/sglang-internal.bk.12021545`，核查版本 `cac209d26d`。
- D 的 FlexKV：`/cfs/leolingli/glm53/FlexKV.bk.12021545`，核查版本 `fb3d4f1`。
- 对照此前核查的 SGLang 版本 `5a892802bb`，定向检查了 replay、模型、Cake、worker、KV plan 和相关 runner 的更新。

**方案仍有受控实现基础：保留 Cake MegaMoE 和现有 weight offload，关闭 TBO，新增默认关闭的串行 folding 准入，复用已有折叠输入与缓存隔离链。**这不是已经通过 GPU 数值验证的兼容性保证。

这里的“剥离冲突配置”是解除 folding 对 TBO、无 `_cake_weight_stager` 的依赖，不是卸掉 Cake/offload，也不是删除 stager 的 ownership、stream 或 event 检查。

第一版仅支持已知的 SM120 CUDA、DeepSeek V4.1、PP1/TP8/CP8/EP8、DP1/DCP1、interleave CP、Cake、模型级 eager 路径。部署模式保留现有 bounded-replay 校验，先覆盖 standalone 或已允许的 Mooncake prefill。不要顺带扩大硬件、拓扑、graphs 或 PD 支持矩阵。

本次只新增此设计文档，不实现业务代码，不修改已有 `docs/pending-token-migration-plan.zh.md`。

## 2. 更新后的复核结果

### 2.1 更新没有改掉 folding 的两项阻塞条件

```70:78:python/sglang/srt/model_executor/encoder_swa_replay.py
        if (
            not staged_draft_rows
            and get_exec().overlap.enable_two_batch_overlap
            and envs.SGLANG_DSV41_CUDA_FOLD_ENCODER_SWA_REPLAY.get()
            and getattr(runner, "canary_manager", None) is None
            and getattr(model, "_cake_weight_stager", None) is None
            and not get_exec().features.enable_return_routed_experts
            and not get_exec().features.enable_return_indexer_topk
            and _can_fold_cp_tbo(
```

所以当前“TBO 关闭 + Cake/offload”仍会执行独立辅助 replay，而不是 folding。

### 2.2 补回的 tail 处理必须保留

更新涉及 `deepseek_v41_cp_tbo.py` 的 compact replay handoff、`deepseek_v4.py` 的 `CPTBOReplayResult` 接线，以及 `eager_runner.py` 的 CP tail 输出选择。

串行分支不会执行 TBO compaction，但普通逐层路径现在会设置 CP tail 输出标志：

```4598:4603:python/sglang/srt/models/deepseek_v4.py
                else:
                    saved_full = attn_backend.enter_late_layer_tail(forward_batch)
                if tbo_compact_tail is None:
                    state = state.take_rows(tail.rows)
                forward_batch.dsv41_cp_tail_output = tail.cp_metadata is not None
                input_ids = tail.rows(input_ids)
```

`eager_runner.py` 已根据 `dsv41_cp_tail_output` 或 aux capture 选择 `prepare_dspark_cp_tail_output()`。实现串行 folding 时，不得删掉这条路径，或把所有输出都当成完整 extend rows。无 DSpark 的 LAST/NULL 输出也要回归测试。

### 2.3 可复用的实现仍完整

| 现有部分 | 复核结果 | 实施要求 |
|---|---|---|
| `_build_folded_extend()` | 旧尾部插入各请求的新输入前，调整 prefix/extend，最终序列终点不变 | 复用，不重写拼接算法 |
| Main 写 sink | 旧 rows 的 `out_cache_loc=0`，新 rows 保留真实地址 | 保留；不能恢复成共享前缀写槽 |
| `KVLocPlan` | 基于 folded batch 建计划；虚拟零槽仍映射为物理零槽 | 执行计划必须属于 folded rows |
| 原始 KV 返回计划 | `tp_worker.py` 已在需要返回时保存原始 batch 的计划 | 执行计划与返回计划不得混用 |
| SWA floor | worker 注入 `encoder_swa_row_floor`，公共 backend 消费 | 复用，验证 CP 重排/padding 后仍按行对齐 |
| 串行 Cake 调用 | 普通 loop 进入 `cake_megamoe_ffn()` | 不绕过，不改成 TBO 的外部 gather/scatter |
| stager | 仍是单 pack、每层一次消费，保留整层 parity hooks | 不引入双 child，不修改权重生命周期 |
| replay 预算 | 调度器已扣减最多 128 replay rows 的 input/chunk 预算 | 不额外重复扣费 |
| FlexKV | folding 不要求改传输协议或缓存注册方式 | 保留恢复完成、ownership 和共享前缀保护；补联测 |

零槽保护并不意味着所有 kernel 完全不写：部分 CP 路径会写保留 dummy slot 0。验证目标是有效 Main/index-K/scale 和共享前缀不被污染，不以 dummy slot 内容不变作为条件。

### 2.4 Cake 的真实限制

- 每 rank 最大 4096 rows；需要检查 CP padding 后的物理行数。
- 所有 Cake 调用使用一个串行 stream，共享 workspace。
- 模型 prefill/decode graphs 必须关闭；Cake 内部图可以保留，两者不同。
- Cake 内部是固定预建形状表；行数未命中时走 eager Cake，不是动态扩充图缓存。
- offload 只选择前 20 层内的合法 layer IDs；rank-specific/parity 映射已有跨 rank 校验。
- stager 没有通用异常后恢复接口；不能捕获任意执行异常、清空 owner 后继续推理。

## 3. 需要实现的部分

### 3.1 新增串行 folding 开关

在 `python/sglang/srt/environ.py` 新增拟议变量 `SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY`，默认 `False`。该名称是待实现设计，不是当前已存在的配置。

保留现有 `SGLANG_DSV41_CUDA_FOLD_ENCODER_SWA_REPLAY` 为总开关，原 TBO 分支的行为不变。新串行分支要求两个开关同时开启。

| 总 fold 开关 | 新 serial 开关 | TBO | 期望 |
|---|---|---|---|
| 0 | 任意 | 任意 | 不 fold，保留独立 replay |
| 1 | 0 | 0 | 原行为：独立 replay |
| 1 | 0 | 1 | 原 CP-TBO folding 准入 |
| 1 | 1 | 0 | 新串行 Cake folding 准入 |
| 任意 | 1 | 1 | 明确配置错误，不暗中改 TBO 参数 |

关闭新开关即可回退。文档中的组合只能在功能实现后使用，不应现在直接修改生产启动配置。

### 3.2 拆分公共正确性检查与执行策略

在 `python/sglang/srt/model_executor/encoder_swa_replay.py`：

1. 保留 `run_encoder_swa_replay()` 收集 rows、reset request window、无 replay 时直接返回的逻辑。
2. 提取公共 fold eligibility，避免复制两份 capture/logprob/tail 检查。
3. 原 TBO 策略保留 TBO 开启、无 stager、1024 下限及现有兼容要求。
4. 新串行策略要求新开关、TBO 关闭、已知 Cake 串行配置；允许存在已初始化的合法 Cake stager。
5. 公共条件和策略均通过后，仍调用 `_build_folded_extend()`，返回原有二元组，不改变 worker 接口。
6. 条件不满足，在调用任何模型 forward 之前选择已有 auxiliary replay 路径。

第一版保留合并总量 1024 下限，作为独立的保守性能策略。它不是串行 folding 的数学正确性要求；后续单独验证小 batch，再考虑降低。不要在第一次解耦时同时放宽所有大小范围。

公共检查至少保留：

- 有 request window，且为非 speculative extend；有实际待重建的前缀。
- `hc_pre_from_prev_sublayer` 路径，`compress_ratios` 只包含 `0/1/2`。
- 合并总量不超过 prefill buffer；prefix 偶数边界仍按现有逻辑处理。
- 有 late-layer boundary 时，每个需要 replay 的请求，其原始新输入不少于 128。
- 无 `staged_draft_rows`；该状态仍需要辅助 replay 补 draft SWA。
- 无 canary、routed-expert 输出、indexer-topk 输出等未适配消费者。
- 普通 FULL hidden capture 和实际 input-logprob 继续按当前限制回退。
- DSpark 的既有例外只在当前允许的模式放行，并使用已有行空间恢复。

第一版对未完成 embedding/位置映射联测的多模态请求采取明确的安全回退。文本路径上线不应被解读为图像/视频路径已验证；多模态放行需另加测试。

### 3.3 启动检查与跨 rank 一致性

在 `python/sglang/srt/arg_groups/deepseek_v4_hook.py` 新增 serial 模式检查，复用现有 bounded-replay 配置视图，不新增另一套参数解析。

要求 bounded replay 已开启、TBO 已关闭、SM120、已知 Cake 配置、PP1/TP8/CP8/EP8、DP1/DCP1、interleave CP、模型级 eager，以及原有 PD/LoRA/mixed/unified 等约束。

配置错误必须明确失败，不自动关闭 TBO、不关闭 offload、不把原生专家作为转换后的 fallback。

所有 rank 必须作出相同的 fold/auxiliary 决策：

- 模式与容量基于一致配置和公共 batch 元数据，不以本 rank 是否恰有 offload 层决定是否 fold。
- 不依据本地 `owner`、显存余额或本地异常做单 rank 回退。
- 复用初始化时的 rank 映射一致性检查；补测试非对称 offload 映射。
- 若新增检查必须依赖 rank-local 状态，应在初始化统一校验；确需逐批协商时，在任何分歧 forward 前进行，不在热路径随意新增 collective。

### 3.4 容量检查：复用真实 CP 形状规划

不要只检查 `folded.extend_num_tokens <= 4096 * 8`，也不要仅用新输入长度估算。

实施顺序：

1. 用 CPU 元数据计算各请求 replay 长度和合并总量。
2. 使用当前 CP padding/metadata 规划规则，计入 runner 已要求的全局对齐，再计算各 rank 物理 rows。
3. 取公共最大物理 rows，要求不超过 Cake 的 4096 上限；同时检查 prefill buffer。
4. 超限时在模型执行前统一回退辅助 replay。
5. 在真实 Cake FFN 入口保留防御性容量校验，使用明确异常，而不是仅依赖可能被优化关闭的 `assert`。

形状规则来自 `layers/cp/interleave.py` 和 `layers/cp/padding.py`：先按 interleave 分片，再将 rank 的最大逻辑长度按 CP 对齐为物理长度。应提取/复用纯 CPU 规划帮助函数，避免在 eligibility 与 runner 各写一份不一致公式。

辅助 replay 只解决“合并导致超限”，不能修复原始正常 batch 本来就超过 Cake 容量。后者仍应在 admission/启动容量约束中拒绝或缩小 chunk，不假装可由 folding 回退解决。

### 3.5 保留执行/输出接线，补回归而非重写

`tp_worker.py` 现有接线原则上不需要改：

- folded batch 自建执行 KV plan，保持旧零槽。
- `return_kv_loc_plan` 使用原始 live batch 计划。
- SWA floor 进入公共 backend。
- DSpark 使用 `drop_folded_dspark_rows()` 去除旧 rows 或恢复 tail indices。
- 不改变正常采样和 PD handoff 的 token 数、KV 所有权。

更新后的 `dsv41_cp_tail_output` 与 eager runner tail 输出逻辑必须保留并覆盖测试。不能对串行分支套用 TBO compact replay 的局部行索引。

### 3.6 诊断与失败策略

在准入处增加轻量、限频的路径诊断，区分 `serial_fold`、`tbo_fold`、`auxiliary`、`no_replay`，记录 replay rows、新 rows、合并 rows、物理 local rows 和回退原因。

使用已有日志/统计机制；不打印 prompt、token 内容，不在热路径读取 GPU tensor `.item()`。可增加 profiler scope，不必扩展完整对外 metrics 协议。

预期的准入失败可以回退 auxiliary；已经进入模型计算后的 ownership、地址、协议或通信错误不能当作正常 fallback。沿用失败退出语义，不在本项目中实现 stager 异常恢复。

## 4. 明确不做的修改

- 不改 `deepseek_v41_cp_tbo.py` 的双 child 调度或新 compact replay handoff。
- 不删除模型 TBO 入口的 `stager is None` 保护。
- 不删除 parity+TBO 禁令；不支持 Cake+TBO。
- 不把 Cake 融合 gather/combine 拆成 TBO dispatch/combine。
- 不改 stager 的单 pack、owner/reader、ready/consumed 和 parity hooks。
- 不改 FlexKV 协议，不额外扣一次 replay 预算，不重写 Main/SWA 缓存布局。
- 不宣称 bounded replay 与完整冷 prefill 完全数值等价；本项目比较的是 folded 与现有 auxiliary replay。

建议额外加一处 Cake+TBO 的 fail-fast 检查，放在现有初始化入口、释放原生专家权重之前，覆盖无 offload 的 Cake。不要靠后续原生 MLP 缺权重或 shared-stream 错误才发现不兼容。

## 5. 测试与验收

### 5.1 CPU/mock 测试

优先扩展现有测试文件，不复制整套模型：

- `test/registered/unit/model_executor/test_dsv41_cuda_encoder_replay.py`：开关组合、serial/TBO 分支隔离、无 stager/普通/parity stager、默认回退。
- `test/registered/unit/model_executor/test_dsv41_cuda_cp_tbo.py`：复用 sink/floor/DSpark 构造测试，增加原 TBO 路径不变及串行输出回归。
- `test/registered/unit/models/test_dsv41_cake_parity.py`：folded forward 一层一次消费、auxiliary 后正常 forward、连续请求和非对称 rank 映射。
- 相应 CP/KV plan 测试：padding 边界、虚拟零槽到物理零槽、原返回 plan 与 folded 执行 plan 隔离；不能只测裸 `out_cache_loc`。

边界至少覆盖总 rows 1023/1024、物理 local rows 4095/4096/超过4096、新输入127/128、短/长 prefix、混合命中请求、无 replay、input-logprob、FULL capture 和 staged draft 回退。

检查跨 rank 路径一致性；运行期协议/ownership 错误仍抛出，不被包装成成功回退。

### 5.2 GPU 联测

在同硬件、模型、并行配置和恢复状态下比较：

- TBO 关闭 + 原 auxiliary replay。
- TBO 关闭 + 新 serial folding。
- 分别使用 Cake 权重驻留、普通 offload、parity offload。

比较末 token logits、LAST/DSpark hidden 与 token indices、有效 Main/index-K/scale、SWA 有效窗口与位置 tags、共享前缀不变性、输出 token 数和 PD KV 返回计划。固定输入与随机种子，用明确数值容差，不只比较生成文本。

覆盖连续 forward、请求撤回/恢复、L1共享前缀与FlexKV恢复、容量回退、Cake图命中/未命中。多模态需单独验证 embedding、token/位置和VL routing；验证前保持回退。

性能记录辅助 forward 次数、H2D 字节/层数、event 等待、Cake形状命中、TTFT和吞吐。收益可能来自少一次相关卸载层权重循环，但必须实测；固定图形状未命中可能抵消收益。

### 5.3 已执行与尚未执行

本次直接用标准库运行 `test_dsv41_cake_parity.py`：13 项通过，覆盖 parity/legacy、连续 forward、owner/address、整层 hooks 和同步 Engram。

系统 `python3` 为 3.8.17，未安装 `pytest`，因此 replay/CP-TBO 的 pytest 测试未运行；未安装依赖、未启动 GPU 服务、未验证真实串行 folded 数值。13 项通过只证明既有串行基础，没有证明尚未实现的新路径。

## 6. 预计改动行数与工作量

以下是新增/修改的逻辑行估算，不是文件总行数或净增加行数；代码风格、帮助函数复用和故障发现会影响结果。表中测试包括正常/回退边界，不包括通用 TBO适配。

| 部分 | 预计文件 | 新增/修改行数 |
|---|---|---:|
| 新开关 | `python/sglang/srt/environ.py` | 4–8 |
| 公共准入拆分、serial分支、回退诊断 | `python/sglang/srt/model_executor/encoder_swa_replay.py` | 70–110 |
| 配置白名单及开关冲突检查 | `python/sglang/srt/arg_groups/deepseek_v4_hook.py` | 25–40 |
| 纯CPU容量规划/检查及Cake防御校验 | CP帮助函数、`deepseek_v4_cake_megamoe.py`等 | 25–45 |
| Cake+TBO转换前拒绝 | `model_runner_components/cuda_graph_setup.py`或现有Cake转换入口，择一 | 8–15 |
| worker/输出接线 | `python/sglang/srt/managers/tp_worker.py`及runner | 0–10，优先不改 |
| CPU/mock gate、plan/floor/输出测试 | 现有replay、CP/KV计划测试 | 180–260 |
| offload/parity、容量和配置回归 | 现有Cake/CP测试 | 100–160 |
| GPU A/B 验证入口，若需新增自动化 | 现有测试基础上扩展 | 80–140 |

- 生产代码约 **130–230 行**，约4–6个文件；部分帮助函数可以合并到已有模块。
- CPU/mock测试约 **280–420 行**；含这些测试的首版约 **410–650 行**。
- 如增加自动化GPU A/B入口，总计约 **490–790 行**；此设计文档不计入实现行数。
- 基础实现与CPU测试约1–2人日；具备同配置GPU后，数值/缓存/offload联测与性能评估再约1–3人日。
- 多模态完整支持、异常后恢复、放宽1024下限不包含在首版；遇到真实数据路径问题需另估。

## 7. 实施顺序与发布条件

1. 提交开关和纯CPU准入/容量测试，默认不改变现有行为。
2. 接入串行Cake分支，保持1024下限、输出限制与auxiliary回退。
3. 先验证文本、Cake驻留，再验证普通offload和parity；保持TBO关闭。
4. 回归更新后的普通CP tail输出与原TBO非Cake路径，确认未误改compact handoff。
5. 同配置GPU确认数值、KV所有权、连续生命周期及容量后，才做性能试验。
6. 新开关默认关闭，仅显式启用通过验证的配置；不自动改动用户启动脚本。

验收前不得把“构造函数/CPU测试通过”提升为端到端正确性声明。若fold/auxiliary的有效缓存、输出或生命周期出现差异，先修具体原因，不通过删除检查强行放行。
