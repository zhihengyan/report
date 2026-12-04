# 昇腾 Profiling 打点工具 op-timer-ascendc 的优化重构实践

## 1. 背景与定位

在昇腾 NPU 上优化复杂融合算子时，官方 `msprof` 聚焦**算子级** Profiling，能给出整体耗时，却难以透视单个大核内部各计算阶段的耗时分布、AIC/AIV 流水掩盖以及同步等待气泡。

`op-timer-ascendc` 正是面向这一痛点构建的 Agent Skill：它为已有 CANN 算子（AscendC kernel + aclnn host + PyTorch 适配层）非侵入式接入 `AscendTimerV2` 细粒度计时，自动完成源码流程拆解、打点编译、原用例采集与转换，最终交付**打点语义说明（`timer_annotations.md`）**与**可直接导入 MindStudio 的逐核流水图（`mindstudio_trace.json`）**。

然而，初版 Skill 在“纸面上流程完整”，一投入真实复杂算子就会频频卡顿：定位易踩空、首编报错多、脚本存在隐蔽边界 Bug、上手门槛也偏高。本文复盘我们如何通过**三阶段“实战批判驱动”重构法**，将其从“勉强能跑”打磨为“开箱顺手、防坑闭环”的工程化工具。

---

## 2. 核心优化思路：三阶段“实战批判驱动”重构

面对一个已经成型的 Agent Skill，最容易走入的误区是“静态审阅文档 + 凭经验修修补补”。但 Skill 的本质是**给 Agent 在真实工程环境中执行的 SOP 与工具链**——很多致命摩擦（如运行期动态路由误判、编译器头文件依赖、跨平台换行符、多核槽位踩踏）只看文档根本发现不了。

因此，本次重构采用了最具价值的**“以真刀真枪的实战跑通来反向批判 Skill”**的三阶段闭环思路：

```mermaid
flowchart LR
    A["阶段一：真实算子 Dogfooding<br/>（边跑边批判，原样记账）"] --> B["阶段二：根因归类与机制重构<br/>（从零散补丁升级为护栏与单点真源）"]
    B --> C["阶段三：回归验证与开源闭环<br/>（单测防退化 + 社区 Review + 端到端示例）"]
    C -.->|"新场景持续反哺"| A
```

1. **阶段一：真实复杂算子端到端 Dogfooding（边跑边记账）**
   选定真实业务中的复杂融合算子 `chunk_gated_delta_rule_fwd`（GDN Prefill 六步计算，Ascend 910B / A2 平台），严格按原 Skill 指引走完从环境预检到 MindStudio 出图的全链路。过程中**不绕坑、不粉饰**，把每一次路由判断失误、编译失败、脚本崩溃和多余步骤全部记入问题账本。
2. **阶段二：根因归类与系统性重构（从补丁升级为机制）**
   将账本中的踩坑归类为「流程设计」「模板与脚本 Bug」「平台知识缺口」「文档可用性」四大根因。重构原则不是往文档里堆更多警告，而是**把隐性经验转化为前置探测动作、确定性脚本与精简护栏**。
3. **阶段三：回归验证、社区协同与示例闭环**
   把每个修复过的边界条件沉淀进离线回归脚本 `validate_assets.py`（20/20 全绿），结合开源社区 PR Review 意见补全纯 AIV/AIC 核型与跳号枚举支持，并将本次 Dogfooding 成果脱敏沉淀为 Skill 自带的端到端 `examples/`，形成“文档 → 实测 → 案例”的闭环。

---

## 3. 原 Skill 实战痛点发现

在 `chunk_gated_delta_rule_fwd` 的真实打点过程中，原 Skill 暴露出五类极具代表性的痛点：

| 痛点维度 | 实战中暴露的具体问题 | 直接后果 |
|---|---|---|
| **静态读码盲打盲编** | 原流程长达 9~10 步，仅靠静态阅读源码猜测执行路径。实测中 L2 动态分发实际走了 `UseA2PreparePath`（3 个顺序子 kernel），而非看似主路径的 `RunPhase6`；随后 `ChunkFwdH` 的模板分支又实际落入 `GDNFwdHKernelPreload`。 | 两次改动未命中真实 kernel，白白消耗两轮编辑与全量编译时间，采集结果全为 `-1`。 |
| **模板首编即挂与隐蔽 Bug** | ① `AscendTimerV2_device.hpp` 未自包含 `kernel_operator.h` 保护，首编报 `GM_ADDR` 未定义；② `-1` 未写哨兵与 `accumulate_time()` 及解析脚本冲突；③ 纯 AIV/AIC 核下 `GetTaskRation() <= 1` 导致 `core_id` 槽位踩踏；④ Windows 检出导致 `assets/*.sh` 含 CRLF。 | 首编几乎必败，纯 AIV/AIC 算子数据错乱，跨平台脚本在 Linux/容器内直接报语法错误。 |
| **多处手工同步极易漂移** | 阶段枚举与迭代上限需在 `AscendTimerV2.hpp` 和 Python 解析脚本间手工双写；导出的 JSON 默认带缩进导致体积膨胀，且轨道 `tid` 未补零。 | 多子 kernel 场景极易配错槽位，MindStudio 中轨道按字符串字典序乱序（`1, 10, 2`）。 |
| **A2（910B）平台实践空白** | 原文档主要覆盖 A3/A5，缺少 910B 实测时钟频率、DCCI GM 刷新、`IgnoreContiguous()` 及多子 kernel 共享 `timer` 缓冲的落地方案。 | 910B 上容易遇到时间换算偏差、多子核切换间隙丢失或非连续 Tensor 校验失败。 |
| **入口文档门槛与噪音高** | 安装命令直接 clone 整仓；使用提示词混杂大量非必填项且未区分 Agent 部署形态；内部执行细节挤占篇幅，却缺少直观的端到端效果图。 | 新用户上手成本高，难以快速判断工具价值与正确触发方式。 |

---

## 4. 系统性重构落地

针对上述五类痛点，我们围绕**“少返工、零漂移、防踩坑、易上手”**四个目标，完成了五项核心重构：

### 4.1 流程收敛（9 步 → 5 步）+ 前置「5 秒运行期路由探测」
将冗长的 9~10 步流程精简为清晰的 **5 步闭环**（预检探测 → 拆解定案 → 分支接入 → 采集导出 → 校验交付），并在 **Step 1 强制前置 5 秒运行期路由探测**：先用 `ASCEND_GLOBAL_LOG_LEVEL=1` 跑一遍原用例，直接从运行日志锁定真实下发的 L0 kernel 列表、TilingKey 与核型，彻底终结“靠猜读码、白打白编”。

### 4.2 首编防坑自检 + 编译加速策略
- 在 `AscendTimerV2_device.hpp` 中加入 `#if defined(__has_include) && __has_include("kernel_operator.h")` 自包含保护，消除因包含顺序引发的编译错误。
- 在 `SKILL.md` Step 3 固化**「5 项首编防坑自检」**（头文件自包含、Host 侧结构体避免裸用 `GM_ADDR`、避免误放 `#ifdef TORCH_MODE` 宏内等）。
- 引入**单算子过滤编译 + `build/` 缓存复用与清缓存红线**策略，显著压缩迭代验证耗时。

### 4.3 工具链健壮性与「单点真源」
- **修复核心缺陷**：统一 `-1` 哨兵的未写判定与首次累加语义；按 `GetTaskRation() >= 2` 区分 MIX(1:2) 与纯 AIV/AIC 核的 `core_id` 映射；新增 `.gitattributes` 强制脚本、源码与案例快照使用 LF 行尾。
- **单点真源解析**：`parse_timer_csv.py` 与 `trace_parser.py` 新增 `--header AscendTimerV2.hpp` 参数，通过安全的 AST 整数表达式求值自动解析跳号枚举与常量，消除双处维护；同时支持 `--core-layout {mix,aiv,aic}`。
- **MindStudio 体验优化**：默认导出紧凑 JSON 大幅减小体积，轨道 `tid` 统一零填充（如 `group_00_AIC_0`），确保在 MindStudio 中严格按物理核组有序排列。

### 4.4 知识库与实战案例补齐
- 新增 `references/platform-quirks-a2.md`，完整沉淀 Ascend 910B（A2）50 MHz 系统计数器校准、DCCI GM 发布、`IgnoreContiguous()` 以及**多子 kernel 共享单块 `timer` 缓冲**（天然捕获子 kernel 间 launch gap）的工程实践。
- 强化结构化案例库（如 `references/cases/mega_moe`）在 Step 2 阶段拆解与编码中的映射指引，并新增 `examples/chunk_gated_delta_rule_fwd_a2/` 端到端实战示例。

### 4.5 面向用户的 README 重塑
- 开篇直击定位，明确对比官方 `msprof` 与本工具的粒度差异和互补价值；
- 安装命令改为 `git clone --filter=blob:none --sparse` 稀疏检出，仅拉取 `op-timer-ascendc` 目录；
- 使用模板区分**「Agent 运行在服务器/容器内」**与**「本地 Agent + 远端 SSH/容器」**两种真实形态，显式标注必选/可选字段并脱敏，做到复制即用。

---

## 5. 重构成果与 MindStudio 实战效果

### 5.1 重构前后关键能力对比

| 维度 | 重构前 | 重构后 |
|---|---|---|
| 核心工作流 | 9~10 步，静态读码易误判路径 | **5 步精简闭环**，Step 1 前置 5 秒运行期路由探测 |
| 枚举与解析同步 | 头文件与脚本手工双写 | `--header` **单点真源**自动解析（支持表达式与跳号） |
| 核型与平台覆盖 | 偏重 A3/A5，纯 AIV/AIC 易槽位冲突 | 补齐 **A2 (910B)** 文档与 `--core-layout {mix,aiv,aic}` |
| 编译与跨平台稳定性 | 易触发首编报错、CRLF 与 `-1` 崩溃 | 自包含头文件 + 5 项首编自检 + 单算子增量复用 + LF 约束 |
| 自动化防退化 | 基础模板检查 | `validate_assets.py` **20/20 回归全绿** |
| 上手与直观展示 | 无端到端示例，整仓 clone | 稀疏检出 + 双场景即用模板 + 脱敏实战 `examples/` |

### 5.2 Dogfooding 实测与 MindStudio 流水图

在 Ascend 910B4（20 AIC / 40 AIV，CANN 9.1.0，PyTorch 2.10）上对 `chunk_gated_delta_rule_fwd`（Case 0：`B=1, Hk=16, Hv=32, T=11274, K=128, V=128, BT=64, bf16`）完成三子核共享缓冲打点，关键验证指标如下：
- **精度零损**：`max_abs_diff = 0.0`；
- **低扰动**：Baseline 中位数 `3344.36 us` vs Profiled `3445.86 us`（开销仅 `+3.03%`）；
- **高保真**：实测时钟校准为 `50.0 cycles/us`（50 MHz），零截断导出 **90,096 条**细粒度事件。

| Kernel 阶段 | 总跨度 | 瓶颈特征 | AIC 活跃子阶段之和 | AIV 活跃子阶段之和 |
|---|---:|---|---:|---:|
| **1. `PREPARE_KERNEL`**（Steps 1–4） | `1258.88 us` | **AIV 瓶颈** | `576 us`（20/20 核） | `1027 us`（40/40 核） |
| *inter-kernel gap* | `12.92 us` | — | — | — |
| **2. `FWD_H_KERNEL`**（Step 5） | `1007.46 us` | **核数未打满 + 均衡** | `912 us`（16/20 核） | `907 us`（32/40 核） |
| *inter-kernel gap* | `28.14 us` | — | — | — |
| **3. `FWD_O_KERNEL`**（Step 6） | `973.32 us` | **AIC 瓶颈** | `677 us`（20/20 核） | `247 us`（40/40 核） |

将 `mindstudio_trace.json` 拖入 MindStudio 后，每个物理核组按 `group_XX_AIC_0`、`group_XX_AIV_0`、`group_XX_AIV_1` 紧邻呈现，上层为 Kernel 总窗口、下层为细粒度子阶段：

**全局视图**：三个顺序子 kernel 的耗时占比、核间负载均衡与切换间隙（`12.92 us` / `28.14 us`）一目了然。

![MindStudio 全局视图：Prepare、FwdH、FwdO 三 Kernel 与内部子阶段](assets/昇腾Profiling打点工具op-timer-ascendc的优化重构/mindstudio_overview.jpg)

**局部放大视图（`PREPARE_KERNEL`）**：直观暴露 `AIV_0`/`AIV_1` 被 `PREP_AIV_KKT_LEAVES`（绿）与 `PREP_AIV_RHS_FINAL`（橙）几乎占满，而同组 `AIC_0` 存在大段深色空窗在等待 AIV，直接指明后续优化抓手。

![MindStudio 局部放大视图：PREPARE_KERNEL 内 AIC 等待 AIV 气泡](assets/昇腾Profiling打点工具op-timer-ascendc的优化重构/mindstudio_zoom_in.jpg)

---

## 6. 总结与可复用经验

回顾本次 `op-timer-ascendc` 的重构，有三条经验同样适用于其他工程类 Agent Skill 的演进：

1. **用真实复杂任务“拷打”Skill，而不是靠静态审阅写长文档**：只有跑通真实的复杂算子，才能暴露出动态路由误判、编译器依赖、哨兵冲突和平台细节等真正的瓶颈；把排错账本转化为前置机制，远比追加冗长的 Prompt 约束有效。
2. **用 5 秒运行时事实替代静态猜测**：在涉及动态分发、模板特化和多架构后端的算子仓库里，前置极低成本的运行期探测，是降低 Agent 返工率性价比最高的杠杆。
3. **坚持“单点真源 + 自动化回归”**：让解析脚本直接读取 C++ 头文件作为唯一配置源，并用轻量离线测试守住每一次踩坑的修复成果，才能让 Skill 在持续迭代中越用越稳。
