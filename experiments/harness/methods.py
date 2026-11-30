"""五种测试时算力分配跑法实现（Unit 3：严格无 Oracle 泄漏、全口径 Token 记账）。

1. single_pass     : 裸跑单条多步轨迹（基准线）
2. sample_bon      : 整条独立多抽 Best-of-N + 无泄漏选择器（计入选择器 Token）
3. restart_loop    : 事后门控检测 + 失败提炼避坑备忘重跑 Loop（Reflexion 风格，计入验证/总结 Token）
4. steer_rule      : 0 成本确定性规则监控 + 违规时事中嵌入纠偏提示（低误报目标方案）
5. steer_periodic  : 无差别大模型事中巡检插话（用于量化“乱插话误伤率”与监控税）
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .code_env import CODE_CONSTITUTION, CodeRepairEnv, parse_agent_json_action
from .llm_client import TokenLedger, UnifiedLLMClient, parse_pick_tag, parse_verdict_tag


def _run_trajectory(
    task: Dict[str, Any],
    actor_client: UnifiedLLMClient,
    ledger: TokenLedger,
    oracle_mode: str,
    max_steps: int = 5,
    temperature: float = 0.0,
    extra_header_memo: str = "",
    steer_mode: str = "none",  # "none" | "rule_template" | "rule_advisor" | "periodic_llm"
    supervisor_client: Optional[UnifiedLLMClient] = None,
    budget_weighted_cap: Optional[float] = None,
) -> Dict[str, Any]:
    env = CodeRepairEnv(task, oracle_mode=oracle_mode, max_steps=max_steps)
    sys_prompt = CODE_CONSTITUTION
    if extra_header_memo:
        sys_prompt += "\n\n[LESSONS FROM PRIOR FAILED ATTEMPTS — DO NOT REPEAT]\n" + extra_header_memo.strip()

    messages: List[Dict[str, str]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": env.reset()},
    ]

    interventions = 0
    intervention_reasons: List[str] = []
    max_interventions = 3
    periodic_steered_once = False

    while not env.done:
        if budget_weighted_cap is not None and ledger.weighted_tokens >= budget_weighted_cap:
            break

        raw_reply = actor_client.chat(
            messages=messages,
            ledger=ledger,
            role_tag="actor",
            temperature=temperature,
            max_tokens=1536,
        )
        messages.append({"role": "assistant", "content": raw_reply})
        parsed, parse_err = parse_agent_json_action(raw_reply)

        # --- 分支 A：确定性规则触发纠偏 ---
        if steer_mode in ("rule_template", "rule_advisor") and interventions < max_interventions:
            violation = env.check_rule_violations(parsed, parse_err)
            if violation is not None:
                rule_id, rule_msg = violation
                interventions += 1
                intervention_reasons.append(rule_id)

                if steer_mode == "rule_advisor" and supervisor_client is not None:
                    # 干净短视野监督调用：只读题目说明、违规原因与当前动作，不读冗长历史
                    adv_msgs = [
                        {"role": "system", "content": "You are a concise runtime code supervisor. Give a 2-sentence corrective hint without writing the full solution."},
                        {"role": "user", "content": f"Buggy code:\n{env.buggy_full_code}\n\nAgent proposed action:\n{raw_reply[:1200]}\n\nDetected rule violation ({rule_id}): {rule_msg}\n\nProvide a brief, concrete next-step correction:"},
                    ]
                    advice = supervisor_client.chat(adv_msgs, ledger, role_tag="supervisor", temperature=0.0, max_tokens=256)
                    directive = f"[RUNTIME CORRECTIVE PROMPT — {rule_id}] {rule_msg}\nSupervisor hint: {advice.strip()}"
                else:
                    directive = f"[RUNTIME CORRECTIVE PROMPT — {rule_id}] {rule_msg}\nAction intercepted before execution. Output a corrected JSON action now."

                messages.append({"role": "user", "content": directive})
                continue

        # --- 分支 B：无差别大模型周期性巡检插话（测试过度干预误伤） ---
        if (
            steer_mode == "periodic_llm"
            and supervisor_client is not None
            and interventions < 2
            and parsed is not None
            and parsed.get("action") == "submit"
            and not periodic_steered_once
        ):
            periodic_steered_once = True
            interventions += 1
            intervention_reasons.append("PERIODIC_PRE_SUBMIT")
            adv_msgs = [
                {"role": "system", "content": "You are a strict code reviewer. Look for any subtle bug, off-by-one error, or unhandled edge case in the proposed fix. Demand one more `run_check` with a tricky test case if anything might be wrong."},
                {"role": "user", "content": f"Specification & buggy code:\n{env.initial_task_prompt()[:1500]}\n\nAgent wants to submit:\n{raw_reply[:1200]}\n\nWrite a 2-sentence critique instructing the agent what edge case to double-check before submitting:"},
            ]
            critique = supervisor_client.chat(adv_msgs, ledger, role_tag="supervisor", temperature=0.3, max_tokens=300)
            messages.append({
                "role": "user",
                "content": f"[SUPERVISOR INTERVENTION — HOLD SUBMISSION] Hold on before submitting: {critique.strip()}\nRun `run_check` to verify or revise your code, then `submit`.",
            })
            continue

        obs, _ = env.step(parsed, parse_err)
        if not env.done:
            messages.append({"role": "user", "content": f"Environment observation:\n{obs}\n\nNext JSON action:"})

    pub_ok, pub_detail = env.evaluate_public_test() if oracle_mode == "public_tests" else (None, "blind_mode")
    hid_ok, hid_detail = env.evaluate_hidden()
    return {
        "submitted_code": env.submitted_full_code or env.latest_candidate_code or "",
        "steps": env.step_count,
        "interventions": interventions,
        "intervention_reasons": intervention_reasons,
        "public_passed": pub_ok,
        "public_detail": pub_detail,
        "hidden_passed": hid_ok,
        "hidden_detail": hid_detail,
    }


def run_single_pass(
    task: Dict[str, Any],
    actor: UnifiedLLMClient,
    oracle_mode: str = "public_tests",
    max_steps: int = 5,
) -> Dict[str, Any]:
    ledger = TokenLedger()
    res = _run_trajectory(task, actor, ledger, oracle_mode=oracle_mode, max_steps=max_steps, temperature=0.0)
    return {**res, "method": "single_pass", "rollouts": 1, "ledger": ledger.summary()}


def run_in_flight_steer(
    task: Dict[str, Any],
    actor: UnifiedLLMClient,
    oracle_mode: str = "public_tests",
    steer_mode: str = "rule_template",
    supervisor: Optional[UnifiedLLMClient] = None,
    max_steps: int = 5,
) -> Dict[str, Any]:
    ledger = TokenLedger()
    sup = supervisor or actor
    res = _run_trajectory(
        task,
        actor,
        ledger,
        oracle_mode=oracle_mode,
        max_steps=max_steps,
        temperature=0.0,
        steer_mode=steer_mode,
        supervisor_client=sup,
    )
    return {**res, "method": f"steer_{steer_mode}", "rollouts": 1, "ledger": ledger.summary()}


def run_sample_bon(
    task: Dict[str, Any],
    actor: UnifiedLLMClient,
    selector: Optional[UnifiedLLMClient] = None,
    oracle_mode: str = "public_tests",
    n_samples: int = 3,
    max_steps: int = 5,
    budget_weighted_cap: Optional[float] = None,
) -> Dict[str, Any]:
    ledger = TokenLedger()
    sel_client = selector or actor
    candidates: List[Dict[str, Any]] = []

    for i in range(n_samples):
        if i > 0 and budget_weighted_cap is not None and ledger.weighted_tokens >= budget_weighted_cap:
            break
        temp = 0.0 if i == 0 else 0.7
        cand = _run_trajectory(
            task,
            actor,
            ledger,
            oracle_mode=oracle_mode,
            max_steps=max_steps,
            temperature=temp,
            budget_weighted_cap=budget_weighted_cap,
        )
        candidates.append(cand)

    if not candidates:
        return {"method": f"sample_bo{n_samples}", "rollouts": 0, "hidden_passed": False, "ledger": ledger.summary()}

    oracle_any_pass = any(c["hidden_passed"] for c in candidates)

    # 无泄漏选择：public_tests 模式下可先用公开示例测试过滤；blind 模式下只能靠 selector 模型自选
    pool_indices = list(range(len(candidates)))
    if oracle_mode == "public_tests":
        pub_passing = [idx for idx in pool_indices if candidates[idx]["public_passed"]]
        if pub_passing:
            pool_indices = pub_passing

    chosen_idx = pool_indices[0]
    if len(pool_indices) > 1 and any(candidates[i]["submitted_code"] != candidates[pool_indices[0]]["submitted_code"] for i in pool_indices[1:]):
        cand_blocks = "\n\n".join(
            f"=== Candidate {idx} ===\n```python\n{candidates[idx]['submitted_code'][:1200]}\n```"
            for idx in pool_indices
        )
        sel_msgs = [
            {"role": "system", "content": "You are a code selector. Pick the candidate most likely to pass all edge-case unit tests. End with `<pick>INDEX</pick>`."},
            {"role": "user", "content": f"Buggy original:\n```python\n{(task['declaration'] + task['buggy_solution'])[:1200]}\n```\n\n{cand_blocks}\n\nOutput `<pick>INDEX</pick>` for the best candidate:"},
        ]
        sel_out = sel_client.chat(sel_msgs, ledger, role_tag="selector", temperature=0.0, max_tokens=256)
        picked_idx, _ = parse_pick_tag(sel_out, pool_indices)
        if picked_idx is not None:
            chosen_idx = picked_idx

    picked = candidates[chosen_idx]
    return {
        **picked,
        "method": f"sample_bo{n_samples}",
        "rollouts": len(candidates),
        "chosen_idx": chosen_idx,
        "oracle_any_hidden_pass": oracle_any_pass,
        "ledger": ledger.summary(),
    }


def run_restart_loop(
    task: Dict[str, Any],
    actor: UnifiedLLMClient,
    verifier: Optional[UnifiedLLMClient] = None,
    oracle_mode: str = "public_tests",
    max_loops: int = 3,
    max_steps: int = 5,
    budget_weighted_cap: Optional[float] = None,
) -> Dict[str, Any]:
    ledger = TokenLedger()
    ver_client = verifier or actor
    memos: List[str] = []
    verifier_records: List[Dict[str, Any]] = []
    round_results: List[Dict[str, Any]] = []
    last_res: Optional[Dict[str, Any]] = None
    rounds_run = 0

    for r in range(1, max_loops + 1):
        if r > 1 and budget_weighted_cap is not None and ledger.weighted_tokens >= budget_weighted_cap:
            break
        rounds_run = r
        memo_str = "\n".join(f"- Round {i+1} anti-pattern: {m}" for i, m in enumerate(memos))
        res = _run_trajectory(
            task,
            actor,
            ledger,
            oracle_mode=oracle_mode,
            max_steps=max_steps,
            temperature=0.2 if r > 1 else 0.0,
            extra_header_memo=memo_str,
            budget_weighted_cap=budget_weighted_cap,
        )
        last_res = res
        round_results.append({
            "round_idx": r,
            "steps": res["steps"],
            "public_passed": res["public_passed"],
            "hidden_passed": res["hidden_passed"],
            "submitted_code": res["submitted_code"],
        })

        # 终局门控（绝不看隐藏测试！）
        if oracle_mode == "public_tests":
            if res["public_passed"]:
                verifier_records.append({"round_idx": r, "source": "public_tests", "parsed_verdict": "PASS", "route": "pass_stop"})
                break
            fail_reason = res["public_detail"][:300]
            verifier_records.append({"round_idx": r, "source": "public_tests", "parsed_verdict": "FAIL", "parsed_reason": fail_reason, "route": "fail_rerun" if r < max_loops else "max_loops_stop"})
        else:
            # blind 模式无公开测试，必须调用干净上下文的验证器自检是否合格
            if r == max_loops:
                break
            v_msgs = [
                {"role": "system", "content": "Audit whether the candidate fix completely resolves the bug in the original code without edge-case regressions. Reply `<verdict>PASS</verdict>` or `<verdict>FAIL</verdict>: one-sentence reason`."},
                {"role": "user", "content": f"Original buggy code:\n```python\n{(task['declaration'] + task['buggy_solution'])[:1200]}\n```\n\nSubmitted fix:\n```python\n{res['submitted_code'][:1200]}\n```"},
            ]
            v_out = ver_client.chat(v_msgs, ledger, role_tag="verifier", temperature=0.0, max_tokens=256)
            v_status, v_reason = parse_verdict_tag(v_out)
            route = "pass_stop" if v_status == "PASS" else ("fail_rerun" if v_status == "FAIL" else "invalid_rerun")
            verifier_records.append({
                "round_idx": r,
                "source": "llm_verifier",
                "raw_output": v_out,
                "parsed_verdict": v_status,
                "parsed_reason": v_reason,
                "route": route,
            })
            if v_status == "PASS":
                break
            fail_reason = v_reason or v_out.strip()[:300] or "Verifier output lacked a valid PASS verdict."

        if r < max_loops:
            memos.append(f"Previous patch failed verification ({fail_reason}). Try a fundamentally different fix.")

    assert last_res is not None
    return {
        **last_res,
        "method": f"restart_loop{max_loops}",
        "rollouts": rounds_run,
        "anti_pattern_memos": memos,
        "verifier_records": verifier_records,
        "round_results": round_results,
        "ledger": ledger.summary(),
    }
