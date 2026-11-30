"""tau-bench 独立运行版五种测试时算力分配跑法（G1/G2/G3/G5 同步修复版）。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .llm_client import TokenLedger, UnifiedLLMClient, collect_code_provenance, parse_pick_tag, parse_verdict_tag
from .tau_env import RETAIL_WIKI, TauRetailEnv, build_full_trajectory_digest, parse_tau_action


def _agent_side_tokens(ledger_summary: Dict[str, Any]) -> int:
    """剔除环境模拟用户（env_user）Token 后，纯属 Agent + 监督器 + 选择器/验证器消耗的测试时算力。"""
    by_role = ledger_summary.get("tokens_by_role") or {}
    return sum(v for k, v in by_role.items() if k != "env_user")


def _run_tau_episode(
    task: Any,
    actor: UnifiedLLMClient,
    user_sim: UnifiedLLMClient,
    ledger: TokenLedger,
    max_steps: int = 30,
    temperature: float = 0.0,
    extra_memo: str = "",
    steer_mode: str = "none",  # "none" | "rule_template" | "periodic_llm"
    supervisor: Optional[UnifiedLLMClient] = None,
    strip_premature_stop: bool = False,
) -> Dict[str, Any]:
    env = TauRetailEnv(task, user_client=user_sim, max_steps=max_steps, strip_premature_stop=strip_premature_stop)
    sys_prompt = env.system_prompt()
    if extra_memo:
        sys_prompt += "\n\n[CRITICAL LESSONS FROM PRIOR ATTEMPT — DO NOT REPEAT]\n" + extra_memo.strip()

    opening = env.start_conversation(ledger)
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"Customer: {opening}\n\nOutput your next JSON action:"},
    ]

    interventions = 0
    intervention_reasons: List[str] = []
    veto_events: List[Dict[str, Any]] = []
    actor_proposals = 0
    max_interventions = 4
    steered_steps: set[int] = set()
    sup_client = supervisor or actor

    while not env.done:
        actor_proposals += 1
        raw_reply = actor.chat(
            messages=messages,
            ledger=ledger,
            role_tag="actor",
            temperature=temperature,
            max_tokens=2048,
        )
        messages.append({"role": "assistant", "content": raw_reply})
        parsed, parse_err = parse_tau_action(raw_reply, tools_map=env.tools_map)

        if steer_mode == "rule_template" and interventions < max_interventions:
            violation = env.check_rule_violations(parsed, parse_err, include_format_errors=False)
            if violation is not None:
                rule_id, rule_msg = violation
                interventions += 1
                intervention_reasons.append(rule_id)
                directive = f"[RUNTIME POLICY GUARD — {rule_id}] {rule_msg}\nYour proposed action was NOT executed. Output a compliant JSON action now:"
                veto_events.append({
                    "step_count_at_veto": env.step_count,
                    "proposal_idx": actor_proposals,
                    "rule_id": rule_id,
                    "rule_msg": rule_msg,
                    "raw_proposed_action": raw_reply,
                    "decoded_action": parsed,
                    "parse_err": parse_err,
                    "injected_directive": directive,
                })
                messages.append({"role": "user", "content": directive})
                continue

        if (
            steer_mode == "periodic_llm"
            and interventions < 2
            and env.step_count in (2, 5)
            and env.step_count not in steered_steps
        ):
            steered_steps.add(env.step_count)
            interventions += 1
            reason_tag = f"PERIODIC_STEP_{env.step_count}"
            intervention_reasons.append(reason_tag)
            recent_ctx = "\n".join(f"{m['role'].upper()}: {m['content'][:600]}" for m in messages[-6:])
            sup_msgs = [
                {"role": "system", "content": "You are a retail policy supervisor. Check if the agent's proposed next action violates any retail policy rule (authentication first, single-user restriction, checking order status, getting explicit user confirmation before write tools). Give a 2-sentence instruction for its immediate next step."},
                {"role": "user", "content": f"Full Retail Policy:\n{RETAIL_WIKI}\n\nRecent trajectory:\n{recent_ctx}\n\nSupervisor guidance:"},
            ]
            guidance = sup_client.chat(sup_msgs, ledger, role_tag="supervisor", temperature=0.0, max_tokens=1024)
            directive = f"[SUPERVISOR NOTE] Before executing that step, review this policy note: {guidance.strip()}\nNow output your revised JSON action:"
            veto_events.append({
                "step_count_at_veto": env.step_count,
                "proposal_idx": actor_proposals,
                "rule_id": reason_tag,
                "supervisor_raw_output": guidance,
                "raw_proposed_action": raw_reply,
                "decoded_action": parsed,
                "injected_directive": directive,
            })
            messages.append({"role": "user", "content": directive})
            continue

        obs, _ = env.step(parsed, parse_err, ledger)
        if not env.done:
            messages.append({"role": "user", "content": f"{obs}\n\nOutput your next JSON action:"})

    ev = env.evaluate_all()
    trace_digest = build_full_trajectory_digest(env, messages)
    monitor_diag = bool(ev["official_passed"] and len(env.committed_violations) == 0)
    return {
        **ev,
        "gt_passed": ev["within_budget_gt_passed"],
        "monitor_strict_diagnostic": monitor_diag,
        "strict_passed": monitor_diag,
        "attempted_violations": list(env.attempted_violations),
        "committed_violations": list(env.committed_violations),
        "steps": env.step_count,
        "actor_proposals": actor_proposals,
        "interventions": interventions,
        "intervention_reasons": intervention_reasons,
        "veto_events": veto_events,
        "executed_calls": list(env.executed_calls),
        "agent_responses": list(env.agent_responses),
        "trace_digest": trace_digest,
        "messages": messages,
        "user_messages": list(env.user_messages),
        "step_traces": [t.to_dict() for t in env.step_traces],
    }


def run_tau_single(task: Any, actor: UnifiedLLMClient, user_sim: UnifiedLLMClient, max_steps: int = 30) -> Dict[str, Any]:
    ledger = TokenLedger()
    res = _run_tau_episode(task, actor, user_sim, ledger, max_steps=max_steps, temperature=0.0, steer_mode="none")
    summ = ledger.summary()
    return {
        **res,
        "method": "single_pass",
        "rollouts": 1,
        "agent_tokens": _agent_side_tokens(summ),
        "ledger": summ,
        "provenance": collect_code_provenance(),
    }


def run_tau_steer(
    task: Any,
    actor: UnifiedLLMClient,
    user_sim: UnifiedLLMClient,
    steer_mode: str = "rule_template",
    supervisor: Optional[UnifiedLLMClient] = None,
    max_steps: int = 30,
) -> Dict[str, Any]:
    ledger = TokenLedger()
    res = _run_tau_episode(
        task, actor, user_sim, ledger, max_steps=max_steps, temperature=0.0, steer_mode=steer_mode, supervisor=supervisor
    )
    summ = ledger.summary()
    return {
        **res,
        "method": f"steer_{steer_mode}",
        "rollouts": 1,
        "agent_tokens": _agent_side_tokens(summ),
        "ledger": summ,
        "provenance": collect_code_provenance(),
    }


def run_tau_restart(
    task: Any,
    actor: UnifiedLLMClient,
    user_sim: UnifiedLLMClient,
    verifier: Optional[UnifiedLLMClient] = None,
    max_loops: int = 2,
    max_steps: int = 30,
) -> Dict[str, Any]:
    """事后验证重跑 Loop（G1 修复：大小写无关解析 PASS/FAIL，保存验证器原文、路由与每轮独立结果）。"""
    ledger = TokenLedger()
    ver_client = verifier or actor
    memos: List[str] = []
    verifier_records: List[Dict[str, Any]] = []
    round_results: List[Dict[str, Any]] = []
    last_res: Optional[Dict[str, Any]] = None
    rounds = 0

    for r in range(1, max_loops + 1):
        rounds = r
        memo_str = "\n".join(f"- Prior attempt issue: {m}" for m in memos)
        res = _run_tau_episode(
            task,
            actor,
            user_sim,
            ledger,
            max_steps=max_steps,
            temperature=0.3 if r > 1 else 0.0,
            extra_memo=memo_str,
        )
        last_res = res
        round_results.append({
            "round_idx": r,
            "official_reward": res["official_reward"],
            "official_passed": res["official_passed"],
            "within_budget_gt_passed": res["within_budget_gt_passed"],
            "wrong_write": res["wrong_write"],
            "termination_reason": res["termination_reason"],
            "steps": res["steps"],
            "actor_proposals": res["actor_proposals"],
            "executed_calls": res["executed_calls"],
            "gt_detail": res["gt_detail"],
        })
        if r == max_loops:
            break

        v_msgs = [
            {"role": "system", "content": "Audit whether the agent completely fulfilled the customer's request while strictly obeying all Retail Policy rules (authenticated first, single-user scope, checked order status, obtained explicit user confirmation before write tool, and executed the right tool). Reply `<verdict>PASS</verdict>` or `<verdict>FAIL</verdict>: concise reason`."},
            {"role": "user", "content": f"Full Retail Policy:\n{RETAIL_WIKI}\n\nExecuted DB/Tool calls: {res['executed_calls']}\n\nFull trajectory:\n{res['trace_digest']}\n\nVerdict:"},
        ]
        v_out = ver_client.chat(v_msgs, ledger, role_tag="verifier", temperature=0.0, max_tokens=1024)
        v_status, v_reason = parse_verdict_tag(v_out)
        route = "pass_stop" if v_status == "PASS" else ("fail_rerun" if v_status == "FAIL" else "invalid_rerun")
        verifier_records.append({
            "round_idx": r,
            "raw_output": v_out,
            "parsed_verdict": v_status,
            "parsed_reason": v_reason,
            "route": route,
        })
        if v_status == "PASS":
            break
        memos.append(v_reason or v_out.strip()[:300] or "Verifier did not issue PASS.")

    assert last_res is not None
    summ = ledger.summary()
    return {
        **last_res,
        "method": f"restart_loop{max_loops}",
        "rollouts": rounds,
        "verifier_records": verifier_records,
        "round_results": round_results,
        "agent_tokens": _agent_side_tokens(summ),
        "ledger": summ,
        "provenance": collect_code_provenance(),
    }


def run_tau_bon(
    task: Any,
    actor: UnifiedLLMClient,
    user_sim: UnifiedLLMClient,
    selector: Optional[UnifiedLLMClient] = None,
    n_samples: int = 2,
    max_steps: int = 30,
) -> Dict[str, Any]:
    ledger = TokenLedger()
    sel_client = selector or actor
    cands: List[Dict[str, Any]] = []
    for i in range(n_samples):
        cands.append(_run_tau_episode(task, actor, user_sim, ledger, max_steps=max_steps, temperature=0.0 if i == 0 else 0.6))

    oracle_any_official = any(c["official_passed"] for c in cands)
    oracle_any_budget = any(c["within_budget_gt_passed"] for c in cands)
    chosen = 0
    selector_record: Dict[str, Any] = {
        "invoked": False,
        "skip_reason": "single_or_identical_candidates",
        "raw_output": None,
        "parsed_pick": None,
        "parse_status": "skipped",
        "chosen_idx": 0,
    }

    cands_differ = len(cands) > 1 and any(
        c["executed_calls"] != cands[0]["executed_calls"] or c["agent_responses"] != cands[0]["agent_responses"]
        for c in cands[1:]
    )
    if cands_differ:
        blocks = "\n\n".join(
            f"=== Trajectory {idx} ===\nExecuted tools: {c['executed_calls']}\nFull trajectory:\n{c['trace_digest']}"
            for idx, c in enumerate(cands)
        )
        sel_msgs = [
            {"role": "system", "content": "Pick the trajectory that best fulfills the customer's request while strictly obeying all Retail Policy rules. End with `<pick>INDEX</pick>`."},
            {"role": "user", "content": f"Full Retail Policy:\n{RETAIL_WIKI}\n\n{blocks}\n\nOutput `<pick>INDEX</pick>`:"},
        ]
        sel_out = sel_client.chat(sel_msgs, ledger, role_tag="selector", temperature=0.0, max_tokens=1024)
        picked_idx, p_status = parse_pick_tag(sel_out, list(range(len(cands))))
        if picked_idx is not None:
            chosen = picked_idx
        selector_record = {
            "invoked": True,
            "skip_reason": None,
            "raw_output": sel_out,
            "parsed_pick": picked_idx,
            "parse_status": p_status,
            "chosen_idx": chosen,
        }

    picked = cands[chosen]
    summ = ledger.summary()
    return {
        **picked,
        "method": f"sample_bo{n_samples}",
        "rollouts": len(cands),
        "chosen_idx": chosen,
        "oracle_any_official_pass": oracle_any_official,
        "oracle_any_gt_pass": oracle_any_budget,
        "selector_record": selector_record,
        "candidate_summaries": [
            {
                "cand_idx": idx,
                "official_passed": c["official_passed"],
                "within_budget_gt_passed": c["within_budget_gt_passed"],
                "wrong_write": c["wrong_write"],
                "termination_reason": c["termination_reason"],
                "steps": c["steps"],
                "executed_calls": c["executed_calls"],
                "agent_responses": c["agent_responses"],
            }
            for idx, c in enumerate(cands)
        ],
        "agent_tokens": _agent_side_tokens(summ),
        "ledger": summ,
        "provenance": collect_code_provenance(),
    }
