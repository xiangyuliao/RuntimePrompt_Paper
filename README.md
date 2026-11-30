# Veto, Retry, or Explain? Disentangling Runtime Policy Guards on Tool-Using LLM Agents under Matched Compute

**Author:** Xiangyu Liao (School of Electrical Engineering and Telecommunications, UNSW Sydney)  
**Preprint PDF:** [`paper/main_arxiv.pdf`](paper/main_arxiv.pdf)

This repository contains the frozen counterfactual evaluation harness (`v1.0-frozen`), pre-specification protocol, independent AST-isolated process compliance auditor (`G9`), statistical aggregation pipeline, and LaTeX source for our empirical study of runtime policy guards on tool-using LLM agents (`11,884` total evaluated arm-task records: `2,000` pre-freeze calibration rows + `9,884` formal `tau3-bench v1.0.1` cells).

## 1. Verify `v1.0-frozen` Evaluation Harness Integrity (`11/11` SHA-256)

Every formal `.summary.json` run manifest verifies the SHA-256 digests of all 11 frozen evaluation harness source files listed in [`V1_FROZEN_SHA256SUMS.txt`](V1_FROZEN_SHA256SUMS.txt):

```bash
sha256sum -c V1_FROZEN_SHA256SUMS.txt
```

## 2. Zero-Dependency Verification of Manuscript Macros, Table 5 Bootstrap/Holm, and Self-Tests

Both commands below run in a **bare Python 3.10+ standard-library environment** (without requiring `benchmarks/` or third-party packages) and independently recompute all 60 cells (12 strata x 5 contrasts) of Table 5 via 10,000-iteration task-clustered paired bootstrap + step-down Holm-Bonferroni verification:

```bash
python -B paper/scripts/generate_macros_and_verify.py
python -B paper/scripts/ingest_cloud_and_rebuild.py --self-test
```

To execute new `tau3-bench v1.0.1` rollouts via `experiments/run_gate_c_pilot.py`, first clone upstream `tau2-bench` (`v1.0.1`, commit `fc0055dc4e0a316c3f83133267fbd6faaa770992`):

```bash
git clone https://github.com/sierra-research/tau2-bench.git benchmarks/tau2-bench-v1.0.1
git -C benchmarks/tau2-bench-v1.0.1 checkout v1.0.1
```

To compile both the double-blind TMLR manuscript (`paper/main.pdf`) and the real-name arXiv preprint (`paper/main_arxiv.pdf`) with [Tectonic](https://tectonic-typesetting.github.io/):

```bash
python -B -c "import sys; sys.path.insert(0, 'paper/scripts'); from ingest_cloud_and_rebuild import compile_paper; compile_paper()"
```

## 3. Repository Layout

- `V1_FROZEN_SHA256SUMS.txt` — Cryptographic SHA-256 manifest for all 11 frozen evaluation harness files.
- `docs/PREREGISTRATION_V1_FROZEN.md` — Pre-specified hypotheses (`H1`–`H3`), 7-arm matrix, hard `BudgetCap` (`G6`), and sensitivity strata locked prior to formal `tau3-bench` testing.
- `experiments/harness/` — Same-prefix counterfactual forking engine (`tau_forked.py`), `tau3-bench` policy rules (`tau3_env.py`), hard token/proposal ledger (`llm_client.py`), and AST-isolated compliance auditor (`independent_audit.py`).
- `experiments/run_gate_c_pilot.py` — Unified CLI runner for 5-arm calibration and 7-arm formal counterfactual suites.
- `experiments/audit/` — Paired task-clustered bootstrap, TOST equivalence (`±5.0 pp`), Holm–Bonferroni stratification, and multi-seed aggregation scripts.
- `paper/` — Dual-mode TMLR / arXiv LaTeX source, auto-generated verified macros, and compiled [`paper/main_arxiv.pdf`](paper/main_arxiv.pdf).

## 4. License

Code in this repository is released under the [MIT License](LICENSE). Benchmark tasks belong to upstream `tau2-bench` / `tau3-bench` under their respective open-source licenses.
