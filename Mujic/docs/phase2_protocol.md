# Phase 2 实验协议（可执行草稿，不自动执行）

> 状态：`DRAFT_NOT_EXECUTED`  
> Canonical 路径：`mujic/phase2_protocol.md`  
> SHA-256 sidecar：同目录 `phase2_protocol.sha256`（由检查代码生成/校验）  
> 禁止：自动启动训练；启用 H2–H6；在配置与分析代码冻结前访问 **untouched test**。  
> 禁止：存在第二份内容不同的 `phase2_protocol.md`。旧路径若存在，只能是指向本文件的 redirect。

## 0. Hypothesis / Claim

- **工程容忍（非统计学声明）**：在相同数据与共享优化配置下，P2-H1 相对 P2-B0 的 patient Macro-F1 点估计差 `Δ = H1 − B0` 满足 `Δ >= −0.02`（`engineering_tolerance_gate`）。**不得**把该点估计称为统计学非劣效。
- **统计非劣效（预注册）**：患者配对 bootstrap 95% CI **下界 > −0.02**（`statistical_noninferiority`）。
- **统计优效（预注册）**：患者配对 bootstrap 95% CI **下界 > 0**（`statistical_superiority`）。
- 未通过 `statistical_superiority` 时，禁止「显著提升性能」或等价措辞。

## 1. Primary / Secondary Endpoints（预注册）

| 角色 | 指标 |
|------|------|
| **Primary** | patient Macro-F1（固定 `labels=[0,1,2,3,4]`） |
| Secondary | Macro-AUC、balanced accuracy、NLL、Brier、ECE |
| 诊断一并报告 | root 指标、positive-joint Macro-F1、五类召回率、混淆矩阵 |

**稀有类**：`EGFR21_TP53` 在 94 人开发验证集上仅 **n=5**。必须同时报告原始人数与置信区间。

## 2. 数据集角色（写死）

| 角色 ID | 名称 | 用途 | 禁止 |
|---------|------|------|------|
| `training_internal_development_split` | 训练集内部开发划分 | 调参、选 epoch、选学习率 | 用 94 集或 test 调参 |
| `development_validation_set_94` | **development validation set**（开发验证集，94 人） | 开发期模型比较与误差分析 | 当作未接触独立验证集 |
| `untouched_test` | 未触碰测试集 | 配置与分析代码全部冻结后，在同一只读作业中一次性评估全部冻结 B0/H1 checkpoint | 用 test 结果回调改模型 |

94 人集合**已参与**诊断、工程门禁与 Phase 2 设计，**不再属于未接触的独立验证集**。配置冻结前不得对该集启动新一轮评估。

### 2.1 `training_internal_development_split` 规格（写死）

从 **seed_42 训练患者** 再划分，规则：

| 项 | 值 |
|----|-----|
| 单位 | **patient-level**（同一患者全部切片只能属于 train_fit 或 internal_val 之一） |
| 分层依据 | 五分类标签（每患者一个标签；多切片冲突则拒绝划分） |
| split seed | **42** |
| 比例 | train_fit : internal_val = **4 : 1**（`INTERNAL_TRAIN_RATIO=0.8`） |
| 产物 | `patient_id` 清单 + `split_hash`（SHA-256 of sorted `pid\\trole\\tlabel`） |

分层患者划分实现：`phase2_protocol_checks.make_internal_development_split`。

## 3. 实验矩阵与共享 LR 选择

| 因子 | 水平 |
|------|------|
| 模型 | P2-B0 × P2-H1 |
| head_lr | {1e-4, 3e-4} |
| feature_lr | 固定 3e-5 |
| fusion_lr | 固定 0 |

其余一致：禁用 PCGrad、类别权重、Focal、KL、MSE、confidence；AMP 关。

**共享 LR 选择（写死）**，仅用 internal_val：

```
score(lr) = mean(B0_internal_patient_macro_f1, H1_internal_patient_macro_f1)
```

选 **score 最大** 的共同 `head_lr`；打平时选 **较小 LR**。禁止分别为 B0/H1 选择不同 LR。

## 4. Seeds（配置冻结后）

预留且必须全部运行：**42、3407、2025**。

- **不允许挑选最佳 seed**。
- **选模**：六次正式训练（B0/H1 × 3 seed）的 **best checkpoint 必须只由 `internal_val` 上的 patient Macro-F1 选择**；禁止用 94 人 `development_validation_set_94` 或 test 选 epoch / 选 ckpt。
- **稳定性报告**：单 seed 指标以三 seed **mean ± SD** 报告（仅稳定性，不是主要推断对象）。
- **主要推断对象**：若 bootstrap / 门禁基于三 seed **平均患者概率**，则论文的主要推断对象是 **「三 seed 概率集成模型」**（同一 `patient_id` 上对 B0、H1 分别对 3 个 seed 的 5 维概率取算术平均后再算 Macro-F1 / Δ），**不是**某一个单独 seed。
- 配置冻结前不得跑三 seed 正式训练，也不得新评 94 人集。

## 5. 病理输入（训练前必须完成）

B0/H1 相同：逐张编码 → 特征 mean-pool；缺失 zero feature + `has_pathology`；禁止 `sorted[0]` 与 `torch.randn`。

## 6. 门禁（三类，不得混称）

| 名称 | 定义 | 用途 | 不是什么 |
|------|------|------|----------|
| `engineering_tolerance_gate` | 点估计 `ΔMacro-F1 >= −0.02` | 工程停止：未过则不启动 H2–H6 | **不是**统计学非劣效 |
| `statistical_noninferiority` | 配对 bootstrap 95% CI **下界 > −0.02** | 统计非劣效声明 | 不是点估计门禁 |
| `statistical_superiority` | 配对 bootstrap 95% CI **下界 > 0** | 优效声明 | 未通过则禁「显著提升」 |

点估计单独报告，但不得用点估计宣称统计非劣效或优效。

## 7. 预注册 bootstrap

| 项 | 值 |
|----|-----|
| 重采样单位 | **patient-level paired** |
| 配对 | B0/H1 **同一患者索引** |
| 次数 | **10000** |
| seed | **20250922**（固定） |
| CI | **percentile** 2.5/97.5（**不使用 BCa**） |
| Macro-F1 | 始终 `labels=[0,1,2,3,4]` |
| 缺类 | 某次重采样缺类 **不得改变类别集合**（缺类 F1=0，分母仍为 5） |
| 输入概率 | 三 seed **平均患者概率**（概率集成） |
| 推断对象 | **三 seed 概率集成模型**（论文主要推断）；单 seed mean±SD 仅稳定性 |
| 输出 | `ΔMacro-F1` 点估计 + 95% CI |

实现：`phase2_protocol_checks.paired_bootstrap_delta_macro_f1`。

## 8. 停止规则

1. 病理接线/单测未过 → 禁止训练。  
2. 内部 split 未写出清单与 hash → 禁止 LR 矩阵。  
3. 共享 LR 未按 `score(lr)` 选出 → 禁止冻结。  
4. 配置未冻结 → 禁止 94 再评估与三 seed。  
5. `engineering_tolerance_gate` 未过 → 不启动 H2–H6。  
6. `statistical_superiority` 未过 → 不得写优效表述。  
7. Test：冻结后同一只读作业评估全部 B0/H1 checkpoint；禁止回调。

## 9. 测试集「一次评估」

指：配置 hash + 分析代码冻结后，将**全部**冻结的 P2-B0/P2-H1 checkpoint（三 seed × 两模型）放入**同一只读评估作业**输出指标；不根据结果改模型、改配置或重跑子集。

## 10. 运行数量、资源、checkpoint 保留

**作业口径（写死）**：**10 次训练 + 2 次只读评估 = 12 个作业**。  
不得写成「12 次训练 + 2 次评估」。

| 阶段 | 作业类型 | 准确运行数 | expected outcome | GPU·h（估计） | 新增 ckpt |
|------|----------|------------|------------------|---------------|-----------|
| 内部 LR 矩阵 | **训练** | **4**（B0/H1 × 2 lr） | 选出 1 个共享 lr；不在 94 集上看结果 | 4 × 8 = **32** | 4 best（可只留选出的 2） |
| 冻结后三 seed | **训练** | **6**（B0/H1 × 3 seed） | best **仅由 internal_val 选**；主表单 seed mean±SD（稳定性）；集成概率供推断 | 6 × 16 = **96** | 6 best + 6 final |
| 94 开发验证 | **只读评估** | **1**（覆盖 6 best ckpt） | 三类门禁；主要推断=三 seed 概率集成 | **2** | 0 |
| untouched test | **只读评估** | **1**（覆盖 6 best ckpt） | 仅归档；禁止回调 | **2** | 0 |
| **合计** | — | **10 训练 + 2 只读 = 12 作业** | — | **≈132** | 见下 |

**选模硬约束**：正式 6 次训练的 best checkpoint **只能**由 `internal_val` patient Macro-F1 决定；94 开发验证集与 test **不得**参与选 epoch。

**Checkpoint 保留策略（写死）**

- **不删除**已冻结 smoke / reconcile checkpoint（`gate_runs/frozen_checkpoints/`）。
- Phase 2 best 全部保留至论文锁定。
- final 可在论文锁定后归档压缩，但仍不得覆盖冻结本体。
- 单 ckpt ~28 GB 量级：6 best + 6 final ≈ 0.34 TB；加冻结拷贝约 **0.4–0.5 TB**。禁止用「腾空间」删除冻结文件。

> 本协议不自动执行训练。GPU 小时在启动前可用一次 dry-run 重估，但运行**数量**以上表为准。

## 11. 执行清单（当前均未执行训练）

- [x] 协议/静态/单测（本修订）
- [ ] 写出 internal split 清单与 hash（不自动跑）
- [ ] 内部 LR 矩阵 4 跑
- [ ] 冻结共享配置
- [ ] 三 seed 6 跑
- [ ] 94 开发验证只读评估
- [ ] untouched test 一次性只读评估

## 12. 明确不自动执行

- 不启动训练  
- 不跑 H2–H6  
- 不打开测试集  
- 不把开发验证显著性写入论文主结果  
- 不挑选最佳 seed / 不分别为 B0/H1 选 LR
