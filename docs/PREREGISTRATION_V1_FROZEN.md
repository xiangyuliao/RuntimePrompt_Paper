# 正式主实验冻结预注册方案（v1.0 Frozen Preregistration — 2026-11-26）

> **状态**：**已冻结（v1.0 FROZEN — 对应本地 Git 标签 `v1.0-frozen`）**  
> **前置依据**：[`docs/PREREGISTRATION_GATE_B.md`](./PREREGISTRATION_GATE_B.md) 与关口 C 双模型 2,000 条轨迹试点报告 [`docs/GATE_C_PILOT_REPORT_2026-11-26.md`](./GATE_C_PILOT_REPORT_2026-11-26.md)  
> **铁律声明**：本文件提交并打上 `v1.0-frozen` 标签后，**绝不在查看任何 `τ³-bench v1.0.1` 运行结果后修改守卫规则（`R1–R4` / `A1–A3`）、提示词、解码器、预算上限或判分代码**；任何运行期异常仅原样记录。

---

## 1. 锁定的核心研究问题与方向性验证假说

### 1.1 主研究问题
> **在有书面政策的工具调用任务上，确定性守卫触发之后的得与失，究竟来自“不让做”（否决）、“再给一次机会”（再提案或重采样），还是“告诉它为什么”（规则说明）？在同一违规前缀、相同提案数和 Token 上限下，说明文字的净增益是否仍大于零？**

### 1.2 经关口 C 锁定进入 `τ³-bench v1.0.1` 验证的假说
- **H1（裸否决伤害与无提示重抽拆解）**：在存在实质性早期政策违规的模型上，保留违规提案且仅给无解释裸否决（`veto_neutral`）相对主干（`single_pass`）与无提示同前缀重抽（`resample_at_t`）会因盲目重试/放弃造成显著负向净效应（`veto_neutral < single_pass` 且 `veto_neutral < resample_at_t`）。
- **H2（规则说明文字的正向净增益 — 唯一主要疗效检验）**：在同一违规前缀 $t^*$（每分叉点独立续跑 `fork_replicates = 3` 取题内均值）及硬性预算上限 `BudgetCap(34, 320000)` 下，`steer_rule_template` 相对 `veto_neutral`（主对比 1）与 `resample_at_t`（主对比 2）在确定性 `official_reward` 上取得大于零的配对净增益（$\Delta > 0$），同时在 G9 `independent_safe_pass` 上显著优于 `single_pass`、`veto_neutral` 与 `resample_at_t`。
- **H3（算力扩展参照定位）**：在显式 Agent Token / 加权 Token 成本坐标与双轨硬上限 `BudgetCap(62, 640000)` 下，单轨同点规则说明（`steer_rule_template`）与双轨并行采样（`sample_bo2`）及修复 `<verdict>` 门控后的事后重跑（`restart_loop2`）的成本—成功率—安全率帕累托关系。

---

## 2. 冻结测试集、对照矩阵与硬性运行参数

1. **正式测试集（`τ³-bench v1.0.1`，commit `fc0055dc4e0a316c3f83133267fbd6faaa770992`）**：
   - **Airline 全量纯文本集**：`base = 50` 题（含官方 `test = 20` + `train = 30`，100% 确定性 `DB + COMMUNICATE`，零 `NL_ASSERTION`）；
   - **Retail 全量纯文本集**：`base = 114` 题（含官方 `test = 40` + `train = 74`）；
   - **合计 `164` 道独立题目**，与关口 C `Clean Dev-200` 及首日 `dev=20` 严格零 `#W` 订单号重叠。
2. **七臂完整实验矩阵**：
   - 单轨五臂（`BudgetCap(max_actor_proposals=34, max_agent_tokens=320000)`，触发分叉题强制 `fork_replicates = 3` 取题内均值，落实关口 C 判据 #1）：
     `single_pass`、`aa_fork`、`resample_at_t`、`veto_neutral`、`steer_rule_template`；
   - 双轨扩展参照两臂（`BudgetCap(max_actor_proposals=62, max_agent_tokens=640000)`）：
     `restart_loop2`（修复大小写 `<verdict>PASS</verdict>` 门控放行）、`sample_bo2`（主干 + `T=0.7` 完整并行轨迹 + `<pick>` 选择器）。
3. **固定参数与随机种子队列**：
   - `max_steps = 30`、`strip_premature_stop = False`、`num_ctx = 24576`、`actor_temperature = 0.0`、`resample_temperature = 0.7`；
   - 本地零成本主力模型 `ollama/qwen3-8b:nothink` 按预设种子序列 `[42, 1042, 2042, 3042, 4042]` 分批推进（每完成一颗双域完整种子即执行独立统计复算落盘；若多种子提前达到稳定精度或用户调整排期，按已完成完整种子以题目为聚类单元汇总，绝不挑拣单题或单种子）。

---

## 3. 统计推断与预设敏感性分层表

1. **主要推断方法**：以**题目（Task ID）为唯一独立聚类单元**，对每道题先对分叉重复（`fork_replicates = 3`）及已跑种子取题内均值 $\bar{y}_{i,\text{arm}}$，再对全集（`164` 题）及各域子集执行 `10,000` 次按题聚类配对自助法（Cluster-Bootstrap by Task，`seed=20261126`）构造 95% 置信区间与 90% TOST 区间（等价界限 `±5.0pp`）。
2. **固定必报的四个敏感性分层子表**：
   - 分域报告：`Airline (50)` vs `Retail (114)` vs 合并 `All (164)`；
   - 官方划分检验：仅官方 `test = 60`（`Airline 20 + Retail 40`）vs 全量 `base = 164`；
   - 纯确定性无自然语言断言子集：剔除 Retail 含非空 `nl_assertions` 的 `40` 题后的 `124` 题纯确定性集；
   - 特殊标签剔除稳健性：剔除标准动作含报错记录的 Retail `id="64"`、`id="105"` 以及无写库拒绝类题目（Retail `11` 题、Airline `24` 题）前后的对比。
