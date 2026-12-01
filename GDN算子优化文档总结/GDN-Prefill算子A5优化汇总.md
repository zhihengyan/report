# GDN-Prefill 算子 A5 优化汇总

> 对比基线：`release_26.10.0`  
> 优化分支：`chunk-fwd-h-dual-aiv-prefetch`  
> 本文只讨论优化机制、理论约束和复用边界，不包含性能实测数据或加速比。

## 一、结论概览

本文的适用条件指优化思路成立所需的**理论条件**，不是当前代码仓中的模板或分支命中条件。A2/A3 可复用表示机制可迁移，不代表 A5 实现可以直接复制。

| 序号 | 优化点 | 核心机制 | 主要理论约束 | 复用约束 |
|---|---|---|---|---|
| 1 | `g/beta` 布局与类型转换并入 Prepare | 删除独立 Cast/Transpose 及中间 GM 流量 | 确实存在布局/dtype 转换，且目标 kernel 本来就需要消费这些参数 | 不依赖 A5，可用于其它标量参数预处理 |
| 2 | K 直接 GM→L1 | 删除 UB 中转及 AIV 同步 | K 无需先做 Vector 变换；尾块需 padding、mask 或清零 | 通用 Cube 输入搬运优化 |
| 3 | Solve 结构零裁剪 | 减少无效 MMAD 和中间结果搬运 | 后续消费范围必须由矩阵结构确定，不能按数值经验裁剪 | chunk 尺寸或尾块变化时需重新推导有效范围 |
| 4 | Stage1 按 token 行切到双 AIV | 并行化行独立的 `U-P` 和逐行门控 | token 行相互独立，两个 AIV 能获得相同 `g_last`，且增加并行确有收益 | A2/A3 需评估 P 经 GM scratch 分发的额外成本 |
| 5 | Stage3 按 K 行切到双 AIV | 并行化 state 更新 | 不同 K 行更新独立，state/D 按相同边界分发，且当前 chunk 确实需要产生新状态 | A2/A3 需评估 D 的 GM 中转和 UB 常驻容量 |
| 6 | 预取下一 Chunk 的 W | 将 W 的 GM→L1 延迟移出下一 Stage0 | 必须有下一 chunk，W 不依赖当前递推状态，缓冲和 credit 生命周期闭环 | 单 Chunk 不适用；head 数只影响槽位和调度 |
| 7 | right 提前发布 | 让下游只等待真正所需结果 | 下游只依赖 right，right/vNew 能分别确认写回完成 | 不依赖双 AIV 或特定芯片 |
| 8 | 首块 initial-state 复用 | 删除初始化与首轮更新之间的重复加载 | initial state 已加载，首轮消费前布局、dtype 和存储生命周期保持有效 | 只影响首块，适用于其它带初态的递推算子 |
| 9 | `MulAddDst` 融合乘加 | 减少向量指令和寄存器中转 | 更新可写成 Axpy，硬件有等价指令，并允许舍入差异 | 迁移到其它架构前需确认指令和精度行为 |

---

## 二、优化点详细分析

### 1. 将 `g/beta` 的布局转换和类型转换并入 Prepare

**基线：** Host 先将 BF16 `beta` 转为 FP32，再将 `g/beta` 从 BTH 转为 BHT。独立 Cast/Transpose 会产生额外 kernel 和完整中间 tensor 的 GM 往返。

**优化：** Prepare 直接读取原始 BTH `g/beta`，通过步长搬运和 Gather 收集标量，在核内完成 beta 宽化、cumsum 和所需布局输出。

**适用约束与复用：**

- 只有存在布局或 dtype 转换时才有收益；目标 kernel 必须本来就消费这些参数。
- 定长、变长、单 Chunk 和多 Chunk 均可，`Hk/Hv` 不构成数学限制，但 `HV` 会影响跨 head 步长和收集成本。
- 该思路不依赖 A5，A2/A3 及其它标量 gate、scale、bias 预处理均可复用；需要权衡核内 Gather 与独立转换算子的成本。

---

### 2. K 直接 GM→L1，删除 UB 中转

**基线：** K 先由 AIV 搬入 UB，再转到 L1，增加片上搬运、AIV 指令和同步。

**优化：** K 无需 Vector 预处理时，由 AIC 直接从 GM 搬到 L1 NZ。

**适用约束与复用：**

- 当前 Cube 必须消费原始 K 或已物化的变换结果；若仍需 L2Norm、量化或门控，不能跳过这些变换。
- 单、多 Chunk 均可；尾块需要 padding、有效长度 mask 或安全清零。GVA 不影响正确性，只影响共享 K 的复用机会。
- 这是通用 Cube 输入数据流优化，A2/A3 及其它 Matmul 算子均可复用。它减少的是片上中转，不必然减少 GM 读取字节数。

---

### 3. 利用结构零裁剪 Solve Stage4

**基线：** Stage4 完整计算并中转 Y，其中包含后续不消费的区域。

**优化：** `LeafRight` 只有前 32 行非零，Stage5 只消费 Y 的前 32 列，因此将 Stage4 的 K、N 维缩至 32，只生成和中转 `Y[:,0:32]`。

**适用约束与复用：**

- 有效非零范围必须由矩阵结构和后续消费关系确定，不能为了性能裁剪有效结果。
- 完整 chunk64 下 Stage4 MMAD 理论上降为约四分之一，Y 中转量约减半；该比例不能外推为整个算子的加速比。
- 单、多 Chunk 均可。换成 chunk32/128 或尾块时，必须按有效维度重新推导范围。
- 该思路可用于 A2/A3 及其它三角求解、稀疏 RHS 和分块线性代数算子，但缩小后的 tile 效率需要重新评估。

---

### 4. FwdH Stage1：按 token 行切到双 AIV

**基线：** 单 head 时 Stage1 主要由 AIV0 完成，计算 `V_new=U-P` 和逐行门控，AIV1 利用不足。

**优化：** 保持 `P=W@H` 不变，将 P、U、right/vNew 按 token 行分给两个 AIV，各处理一半行和完整 V 列。

**适用约束与复用：**

- token 行必须相互独立；scalar-g 下两个 AIV 需要使用相同的 `g_last`，可以共享或广播，重复计算不是数学必要条件。
- 单 Chunk 即可生效，多 Chunk 每轮均可应用；尾块也可按有效行数切分，不是只能用于完整 64-token 块。
- FP32 state、`state_v_first=false`、存在 initial/final state 不是 Stage1 行切分的数学前提，只是当前整体路径的实现限制。
- A2/A3 可复用行并行思路，但若 P 需要 L0C→GM scratch→AIV UB，可能增加中转和同步；也适用于其它 Cube 后的行独立 epilogue。

---

### 5. FwdH Stage3：按 K 行切到双 AIV

**基线：** 完整 state 更新由一个 AIV 完成，位于 `H_c → P_c → right_c → D_c → H_{c+1}` 的递推关键路径。

**优化：** 两个 AIV 各更新一半 K 行和完整 V 列，state 半块分别常驻，下一块等待两个 H 半块均 ready。

**适用约束与复用：**

- state 更新必须对不同 K 行独立，且 D、state、H 使用一致的切分边界。gk-only 下衰减系数按 K 行变化，也不破坏行独立性。
- 单 Chunk 只有在需要 final state 或 H 时才有 Stage3 可优化；多 Chunk 每轮均可应用。
- `[V,K]` 布局可改为按物理首维切分；BF16 state 也可行，但需额外确认精度。`state_v_first=false`、FP32 和 initial/final state 不是数学必要条件。
- A2/A3 及 KDA、线性递推等状态算子可复用；迁移时需评估 D 的 GM 中转、UB 容量和双 AIV 同步成本。chunk 间递推依赖本身不会消失。

---

### 6. 预取下一 Chunk 的 W

**基线：** 下一块 W 到下一 Stage0 才开始搬，GM→L1 延迟可能暴露。

**优化：** 当前 chunk 计算期间提前搬运下一块 W，下一 Stage0 直接使用，通过 ping/pong slot 和 ready/free 防止覆盖。

**适用约束与复用：**

- 必须存在下一 chunk，因此单 Chunk 不适用；多 Chunk 可逐块预取，包括向尾块预取。
- W 必须已生成且不依赖当前递推状态；旧 W 完成最后一次消费后才能复用缓冲，末块需处理多余 credit。
- head 数、GVA 和是否共享 KG 不构成理论限制，只影响槽位数量和调度复杂度；跨 head/work unit 预取也可通过地址和生命周期管理实现。
- 属于通用预取/双缓冲优化，A2/A3 可复用。其它算子可预取 Q、K、U、mask 等状态无关输入，但不能提前生成依赖当前状态的 H、P、D 或 right。

---

### 7. right 提前发布

**基线：** 通用路径按“写 vNew → 写 right → right-ready”执行，但 Stage2 只依赖 right。

**优化：** 改为“写 right → right-ready → 写 vNew”，使 Stage2 与 vNew 写回重叠。

**适用约束与复用：**

- 下游只能依赖 right；若同时需要 vNew，就不能提前放行。
- right 和 vNew 必须能分别确认写回完成，不能破坏缓冲生命周期。
- 单、多 Chunk 均可，也不要求双 AIV，单 AIV 同样可以按依赖重排输出。
- 该思路与芯片架构无关，可用于其它多输出 epilogue：优先发布下游最早需要的结果。

---

### 8. 首块 initial-state 复用

**基线：** 初始化阶段已经加载 initial state，首块 Stage3 又重复加载。

**优化：** 保留首轮所需 state，双 AIV 时各自保留或加载负责的半块，首轮更新直接复用。

**适用约束与复用：**

- 必须存在 initial state；从初始化到首次消费之间，布局、dtype 和存储区域都需要保持有效。
- 单 Chunk 即可受益，多 Chunk 只优化首块，收益不随 chunk 数累计。
- A2/A3 及其它带初态的递推算子均可复用；若后续 state 也常驻，应统一设计生命周期，避免只消除首块重复加载。

---

### 9. 使用 `MulAddDst` 融合乘加

**基线：** state 更新通过独立 `Mul + Add` 完成，增加向量指令和寄存器中转。

**优化：** 使用 `MulAddDst` 或等价 Axpy 形式，将乘加直接累积到目标寄存器。

**适用约束与复用：**

- 更新必须能表示为系数乘向量再加法；存在非线性归一化或跨行归约时不能直接融合。
- 单、多 Chunk 均可，`Hk/Hv` 不构成限制。
- 目标硬件需要提供等价指令；融合与独立乘加可能产生不同舍入，当前实现已明确存在 FP32 舍入差异。
- A2/A3 及其它衰减累加、线性递推算子可复用，但需确认指令能力和数值行为。

---

## 三、共同的迁移约束

- **A5 与 A2/A3 的数据通路不同。** A5 可将 P/D 直接分到配对 AIV UB；A2/A3 若经 Fixpipe→GM scratch→AIV UB，双 AIV 切分可能增加 GM 流量和事件，必须重新评估收益。
- **并行资源必须可用。** 多 head 已占满两个 AIV 时，继续切分每个 head 未必更快。Hk/Hv 通常不改变数学正确性，但影响 AIV 利用率和共享输入复用。
- **缓冲和同步必须闭环。** 双 AIV 的 right/H 需要收齐两个半块，P/D/state 的 slot 复用需要成对的 ready/free；尾块还需独立处理有效长度和 credit。
- **常量不能直接复制。** 32/64 行、两个 W slot、一个 chunk 的预取距离，都应根据目标 tile、K/V 维度和片上容量重新推导。
