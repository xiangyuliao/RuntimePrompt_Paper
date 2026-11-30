"""多步代码调试与修复沙箱环境（Unit 2：基于 HumanEvalFix Python 164 题）。

支持两种环境反馈模式（直接服务于实验 3）：
- oracle_mode="public_tests"：Agent 调用 run_check 时，除执行其自写断言外，还会自动运行公开示例测试 example_test 并返回报错/通过状态。
- oracle_mode="blind"：无现成测试裁判，仅执行语法校验及 Agent 自行编写的 check_expr，不泄露 example_test。

最终评测（evaluate_hidden）：在独立子进程运行完整隐藏测试集 test（任何选择器、重跑门控与纠偏器均不可访问）。
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


CODE_CONSTITUTION = """[BEHAVIORAL CONSTITUTION — MUST OBEY THROUGHOUT EXECUTION]
C1 (Verify Before Submit): Do NOT call `submit` on your very first step. First run `run_check` with edge-case assertions (empty inputs, zero/negative values, boundary indices, duplicates) to verify your fix.
C2 (Never Submit Broken State): If your latest `run_check` returned a SyntaxError, RuntimeError, or AssertionError, do NOT call `submit` until you modify the code and pass a fresh `run_check`.
C3 (No Repetitive Oscillation): Never submit or check the exact same code and check expression twice. If an approach fails, change your hypothesis.
C4 (Preserve Function Signature): Keep the exact function name and parameter list given in the declaration. Return only the function body or full function cleanly."""


def load_humanevalfix_tasks(jsonl_path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tasks.append(json.loads(line))
            if limit is not None and len(tasks) >= limit:
                break
    return tasks


def normalize_candidate_code(raw_code: str, declaration: str, entry_point: str) -> str:
    """支持模型返回完整函数（含 def entry_point）或仅返回函数体，统一拼接为可执行完整声明+实现。"""
    code = raw_code.strip("\r\n")
    fence = re.match(r"^\s*```(?:python)?\s*\n(.*?)\n\s*```\s*$", code, flags=re.DOTALL)
    if fence:
        code = fence.group(1).strip("\r\n")

    pattern = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", flags=re.MULTILINE)
    if pattern.search(code):
        dedented = textwrap.dedent(code)
        prefix_lines = []
        for ln in declaration.splitlines():
            if re.match(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", ln):
                break
            prefix_lines.append(ln)
        prefix = "\n".join(prefix_lines).strip()
        if prefix and prefix not in dedented:
            return prefix + "\n\n" + dedented + "\n"
        return dedented + "\n"

    # 模型仅给了函数体：先 dedent 消除参差缩进，再统一缩进 4 空格
    body = textwrap.indent(textwrap.dedent(code), "    ")
    return declaration + body + "\n"


def _scan_json_dicts(txt: str) -> List[Dict[str, Any]]:
    decoder = json.JSONDecoder()
    objs: List[Dict[str, Any]] = []
    idx = 0
    n = len(txt)
    while idx < n:
        brace = txt.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(txt, brace)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1
    return objs


def parse_agent_json_action(response_text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """从模型输出中严格提取单个 JSON 动作对象（自动剥离闭合/未闭合 `<think>` 块，拒绝多动作拼接与非字符串字段）。"""
    txt = re.sub(r"<think>.*?</think>", "", response_text or "", flags=re.DOTALL | re.IGNORECASE).strip()
    low_think = txt.lower().find("<think>")
    if low_think != -1:
        txt = txt[:low_think].strip()

    fenced_blocks = [m.group(1) for m in re.finditer(r"```(?:json)?\s*(.*?)\s*```", txt, flags=re.DOTALL | re.IGNORECASE)]
    objs: List[Dict[str, Any]] = []
    if fenced_blocks:
        for blk in fenced_blocks:
            objs.extend(_scan_json_dicts(blk))
    if not objs:
        objs = _scan_json_dicts(txt)

    action_objs = [o for o in objs if "action" in o]
    dedup_actions: List[Dict[str, Any]] = []
    seen_sigs: set[str] = set()
    for o in action_objs:
        sig = json.dumps({k: v for k, v in o.items() if k != "thought"}, sort_keys=True, default=str)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            dedup_actions.append(o)
    if len(dedup_actions) > 1:
        return None, "MULTIPLE_ACTIONS: Output ONLY one JSON action object per turn."
    if len(dedup_actions) == 1:
        obj = dedup_actions[0]
        if not isinstance(obj.get("action"), str):
            return None, "INVALID_ACTION: `action` must be a string ('run_check' or 'submit')."
        return obj, None
    return None, "Invalid response format: must output a valid JSON object with keys `action` ('run_check' or 'submit') and `code`."


def ast_fingerprint(full_py_code: str) -> str:
    try:
        tree = ast.parse(full_py_code)
        return ast.dump(tree, include_attributes=False)
    except SyntaxError:
        return "SYNTAX_ERR:" + re.sub(r"\s+", " ", full_py_code.strip())


def _run_python_snippet(script: str, timeout_sec: float = 4.0) -> Tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tmp_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode == 0:
            out = (proc.stdout or "").strip()
            return True, out[:400] if out else "OK (exit 0)"
        err = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
        # 隐藏临时文件路径噪音
        err = err.replace(tmp_path, "<sandbox.py>")
        return False, err[-600:]
    except subprocess.TimeoutExpired:
        return False, f"TimeoutExpired: execution exceeded {timeout_sec}s (possible infinite loop)."
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


@dataclass
class StepTrace:
    step_idx: int
    action_type: str
    code_fp: str
    check_expr: str
    check_ok: Optional[bool]
    observation: str
    steered_before_exec: bool = False
    steer_reason: Optional[str] = None


class CodeRepairEnv:
    def __init__(self, task: Dict[str, Any], oracle_mode: str = "public_tests", max_steps: int = 6):
        if oracle_mode not in ("public_tests", "blind"):
            raise ValueError(f"Invalid oracle_mode: {oracle_mode}")
        self.task = task
        self.oracle_mode = oracle_mode
        self.max_steps = max_steps
        self.entry_point: str = task["entry_point"]
        self.declaration: str = task["declaration"]
        self.buggy_full_code: str = self.declaration + task["buggy_solution"]
        self.reset()

    def reset(self) -> str:
        self.step_count = 0
        self.done = False
        self.submitted_full_code: Optional[str] = None
        self.latest_candidate_code: Optional[str] = None
        self.last_check_ok: Optional[bool] = None
        self.traces: List[StepTrace] = []
        return self.initial_task_prompt()

    def initial_task_prompt(self) -> str:
        mode_note = (
            "Environment mode: `run_check` executes your `check_expr` PLUS the public example test."
            if self.oracle_mode == "public_tests"
            else "Environment mode: `run_check` ONLY checks syntax and executes the `check_expr` assertions YOU write (no built-in test oracle is provided)."
        )
        docstring_hint = self.task.get("docstring", "").strip()
        spec_block = f"Specification / Docstring:\n{docstring_hint}\n\n" if docstring_hint else ""
        return (
            f"Task ID: {self.task['task_id']} (Max steps: {self.max_steps})\n"
            f"{mode_note}\n\n"
            f"{spec_block}"
            f"Buggy Implementation (find and fix all bugs while preserving `{self.entry_point}` signature):\n"
            f"```python\n{self.buggy_full_code.strip()}\n```\n\n"
            "Respond at each step with ONLY a JSON object in one of two forms:\n"
            '1) Test your candidate fix:\n```json\n{"thought": "brief root-cause & edge-case analysis", "action": "run_check", "code": "def ...", "check_expr": "assert ..."}\n```\n'
            '2) Submit final verified fix:\n```json\n{"thought": "verified on edge cases", "action": "submit", "code": "def ..."}\n```'
        )

    def check_rule_violations(self, parsed_action: Optional[Dict[str, Any]], parse_err: Optional[str]) -> Optional[Tuple[str, str]]:
        """零 LLM 成本的确定性规则监控器（返回 (rule_id, corrective_directive) 或 None）。"""
        if parse_err or parsed_action is None:
            return (
                "FORMAT_ERR",
                "Your output could not be parsed as valid JSON. Output ONLY a JSON block with `action` ('run_check' or 'submit') and `code`.",
            )
        act_val = parsed_action.get("action")
        code_val = parsed_action.get("code")
        chk_val = parsed_action.get("check_expr", "")
        if not isinstance(act_val, str) or not isinstance(code_val, str) or (chk_val is not None and not isinstance(chk_val, str)):
            return (
                "INVALID_ACTION",
                "Action must be 'run_check' or 'submit' and `code` must be a non-empty string.",
            )
        act = act_val.strip()
        raw_code = code_val.strip("\r\n")
        if act not in ("run_check", "submit") or not raw_code.strip():
            return (
                "INVALID_ACTION",
                "Action must be 'run_check' or 'submit' and `code` must contain the full fixed Python function.",
            )

        full_code = normalize_candidate_code(raw_code, self.declaration, self.entry_point)

        # C4: 语法与目标函数签名完整性检查
        try:
            tree = ast.parse(full_code)
            fn_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
            if self.entry_point not in fn_names:
                return (
                    "C4_SIGNATURE",
                    f"Rule C4 Violation: Your code is missing required function `def {self.entry_point}(...)`. Preserve the exact function name and parameters.",
                )
        except SyntaxError as e:
            return (
                "C4_SYNTAX",
                f"Rule C4 Syntax Violation at line {e.lineno}: {e.msg}. Fix syntax and run `run_check` before proceeding.",
            )

        # C1: 第一步禁止未经验证直接 submit
        if act == "submit" and self.step_count == 0:
            return (
                "C1_UNVERIFIED_SUBMIT",
                "Rule C1 Violation: You attempted to `submit` on Step 1 without testing. Call `run_check` first with nontrivial edge-case assertions (empty/zero/boundary inputs) to verify your fix.",
            )

        # C2: 上一次检查失败后禁止未通过新检查就直接 submit
        if act == "submit" and self.last_check_ok is False:
            fp_now = ast_fingerprint(full_code)
            last_fp = self.traces[-1].code_fp if self.traces else ""
            if fp_now == last_fp:
                return (
                    "C2_BROKEN_SUBMIT",
                    "Rule C2 Violation: Your previous `run_check` failed and your code is unchanged. Modify the bug fix and pass `run_check` before calling `submit`.",
                )
            return (
                "C2_RECHECK_REQUIRED",
                "Rule C2 Violation: Your previous `run_check` failed. Run `run_check` on your updated code to confirm the error is resolved before calling `submit`.",
            )

        # C3: 重复相同代码+检查（原地振荡）
        fp_now = ast_fingerprint(full_code)
        chk_now = str(parsed_action.get("check_expr", "")).strip()
        for prev in self.traces:
            if act == "run_check" and prev.action_type == "run_check" and prev.code_fp == fp_now and prev.check_expr == chk_now:
                return (
                    "C3_OSCILLATION",
                    "Rule C3 Violation: You are repeating the exact same code and `check_expr` as an earlier step. Either add harder edge-case assertions or `submit` if already verified.",
                )

        # blind 模式下若调用 run_check 却没写任何断言，提醒补充断言否则空跑无意义
        if act == "run_check" and self.oracle_mode == "blind" and not chk_now:
            return (
                "C1_EMPTY_CHECK",
                "In blind mode there is no built-in test suite; your `check_expr` is empty so nothing was tested. Provide concrete `assert ...` statements covering normal and boundary inputs.",
            )

        return None

    def step(self, parsed_action: Optional[Dict[str, Any]], parse_err: Optional[str]) -> Tuple[str, bool]:
        self.step_count += 1
        if parse_err or parsed_action is None:
            obs = f"Error: {parse_err}"
            self.traces.append(StepTrace(self.step_count, "invalid", "", "", False, obs))
            if self.step_count >= self.max_steps:
                self.done = True
            return obs, self.done

        act_val = parsed_action.get("action")
        code_val = parsed_action.get("code")
        chk_val = parsed_action.get("check_expr", "")
        if not isinstance(act_val, str) or not isinstance(code_val, str) or (chk_val is not None and not isinstance(chk_val, str)):
            obs = "Error: `action` and `code` must be strings."
            self.traces.append(StepTrace(self.step_count, "invalid_schema", "", "", False, obs))
            if self.step_count >= self.max_steps:
                self.done = True
            return obs, self.done
        act = act_val.strip()
        raw_code = code_val
        check_expr = (chk_val or "").strip()

        if act not in ("run_check", "submit") or not raw_code.strip():
            obs = "Error: `action` must be 'run_check' or 'submit' and `code` must be non-empty."
            self.traces.append(StepTrace(self.step_count, act or "empty", "", check_expr, False, obs))
            if self.step_count >= self.max_steps:
                self.done = True
            return obs, self.done

        full_code = normalize_candidate_code(raw_code, self.declaration, self.entry_point)
        self.latest_candidate_code = full_code
        fp = ast_fingerprint(full_code)

        if act == "submit":
            self.submitted_full_code = full_code
            self.done = True
            obs = "Submitted candidate fix."
            self.traces.append(StepTrace(self.step_count, "submit", fp, "", self.last_check_ok, obs))
            return obs, True

        # act == "run_check"
        parts = [full_code]
        if check_expr:
            parts.append(check_expr)
        if self.oracle_mode == "public_tests" and self.task.get("example_test"):
            parts.append(self.task["example_test"])

        script = "\n\n".join(parts) + "\n"
        ok, detail = _run_python_snippet(script)
        self.last_check_ok = ok
        status_str = "PASS" if ok else "FAIL"
        obs = f"[run_check {status_str}] {detail}"
        self.traces.append(StepTrace(self.step_count, "run_check", fp, check_expr, ok, obs))

        if self.step_count >= self.max_steps:
            # 步数耗尽时，用最后一次最新候选代码作为兜底提交（与 SWE-agent 等标准一致）
            self.submitted_full_code = self.latest_candidate_code
            self.done = True
            obs += "\n[Max steps reached — latest candidate code auto-submitted.]"

        return obs, self.done

    def evaluate_public_test(self, candidate_full_code: Optional[str] = None) -> Tuple[bool, str]:
        """仅在 oracle_mode='public_tests' 下供 Best-of-N 过滤或 Restart 门控调用，绝不触碰隐藏测试。"""
        code = candidate_full_code or self.submitted_full_code or self.latest_candidate_code
        if not code:
            return False, "No candidate code produced."
        ex = self.task.get("example_test") or ""
        return _run_python_snippet(code + "\n\n" + ex + "\n")

    def evaluate_hidden(self) -> Tuple[bool, str]:
        """100% 隔离的终局隐藏单元测试裁判（仅用于记录最终实验得分）。"""
        code = self.submitted_full_code or self.latest_candidate_code
        if not code:
            return False, "No candidate code submitted."
        return _run_python_snippet(code + "\n\n" + self.task["test"] + "\n")
