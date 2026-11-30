"""统一模型调用、标签解析、代码溯源与精确 Token / 成本记账模块（Unit 1 — G1/G5 升级版）。

设计准则（遵守 AGENTS.md 与总审 G1/G5）：
1. 所有输入、输出、内部思考/推理（thought / reasoning）Token 全部精确计入账本，绝不漏记监督者、验证器或选择器开销。
2. 逐次调用保留完整 CallRecord（含 seed、num_ctx、temperature、重试次数、原始 usage 与上下文截断标记），支持 100% 离线复算。
3. 提供统一的验证器 `<verdict>` 与选择器 `<pick>` 大小写无关解析函数（自动剥离 `<think>` 块，杜绝死分支）。
4. 严格区分 is_official（官方 API 与本地开源模型）与中转站（仅限调试探索），绝不打印或落盘任何 API Key。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _get_env_key(name: str) -> Optional[str]:
    val = os.environ.get(name)
    if val:
        return val.strip()
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as k:
                v, _ = winreg.QueryValueEx(k, name)
                if v:
                    return str(v).strip()
        except OSError:
            pass
    return None


def _redact(text: str, secret: Optional[str] = None) -> str:
    if secret:
        text = text.replace(secret, "***")
    return re.sub(r"(sk|AQ)[-_.][A-Za-z0-9*_\-]{4,}", "[REDACTED]", text)


def strip_thinking_blocks(raw_text: str) -> str:
    """剥离闭合 `<think>...</think>` 及未闭合尾部 `<think>...`，防止思考草稿污染标签或 JSON 解析。"""
    if not raw_text:
        return ""
    txt = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE)
    idx = txt.lower().find("<think>")
    if idx != -1:
        txt = txt[:idx]
    return txt.strip()


def parse_verdict_tag(raw_text: str) -> Tuple[str, str]:
    """解析验证器输出中的 `<verdict>PASS|FAIL</verdict>`（G1 标准实现）。

    返回 `(status, reason)`：
    - `status` 取值严格为 `"PASS"` | `"FAIL"` | `"INVALID"`；
    - 大小写无关；若出现多个标签且结论冲突（同时含 PASS 与 FAIL），或标签内容非法/缺失，一律返回 `"INVALID"`。
    """
    cleaned = strip_thinking_blocks(raw_text)
    if not cleaned:
        return "INVALID", ""

    matches = list(re.finditer(r"<verdict>\s*([^<]*?)\s*</verdict>", cleaned, flags=re.IGNORECASE | re.DOTALL))
    if not matches:
        return "INVALID", cleaned[:300]

    verdicts: List[str] = []
    for m in matches:
        tok = m.group(1).strip().upper()
        if tok not in ("PASS", "FAIL"):
            return "INVALID", cleaned[:300]
        verdicts.append(tok)

    unique = set(verdicts)
    if len(unique) != 1:
        return "INVALID", cleaned[:300]

    status = verdicts[-1]
    last_m = matches[-1]
    tail = cleaned[last_m.end() :].lstrip(" \t\r\n:：-—.")
    head = cleaned[: matches[0].start()].strip()
    reason = (tail or head)[:300]
    return status, reason


def parse_pick_tag(raw_text: str, valid_indices: Sequence[int]) -> Tuple[Optional[int], str]:
    """解析选择器输出中的 `<pick>INDEX</pick>`（大小写无关，先剥离思考块）。"""
    cleaned = strip_thinking_blocks(raw_text)
    if not cleaned:
        return None, "empty_output"
    matches = list(re.finditer(r"<pick>\s*(-?\d+)\s*</pick>", cleaned, flags=re.IGNORECASE))
    if not matches:
        return None, "missing_pick_tag"
    idx = int(matches[-1].group(1))
    if idx not in valid_indices:
        return None, f"out_of_range:{idx}"
    return idx, "ok"


def collect_code_provenance(extra_paths: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """采集当前评测代码的 SHA-256 指纹与 Git 状态（满足总审 G5 可追溯性要求）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(os.path.dirname(here))
    file_hashes: Dict[str, str] = {}

    targets: List[str] = []
    for fn in sorted(os.listdir(here)):
        if fn.endswith(".py"):
            targets.append(os.path.join(here, fn))
    for p in extra_paths or []:
        if os.path.isfile(p):
            targets.append(os.path.abspath(p))

    for p in targets:
        rel = os.path.relpath(p, repo_root).replace("\\", "/")
        with open(p, "rb") as fh:
            file_hashes[rel] = hashlib.sha256(fh.read()).hexdigest()

    git_bin = "git"
    alt_git = r"C:\Users\Leo\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\git\cmd\git.exe"
    if os.name == "nt" and os.path.isfile(alt_git):
        git_bin = alt_git

    def _git_out(args: List[str], cwd: str) -> Optional[str]:
        try:
            proc = subprocess.run([git_bin] + args, cwd=cwd, capture_output=True, text=True, timeout=4.0)
            if proc.returncode == 0:
                return proc.stdout.strip()
        except Exception:
            pass
        return None

    git_commit = _git_out(["rev-parse", "HEAD"], repo_root)
    git_status = _git_out(["status", "--porcelain"], repo_root)
    dirty_lines: List[str] = []
    if git_status is not None:
        for ln in git_status.splitlines():
            s = ln.strip()
            if not s:
                continue
            # 正在写入的新实验日志（`?? experiments/logs/...`）不属于代码/配置工作区污染
            if s.startswith("?? ") and s[3:].replace("\\", "/").strip('"').startswith("experiments/logs/"):
                continue
            dirty_lines.append(ln)
    submod_dir = os.path.join(repo_root, "benchmarks", "tau-bench")
    submod_commit = _git_out(["rev-parse", "HEAD"], submod_dir) if os.path.isdir(submod_dir) else None
    tau3_dir = os.path.join(repo_root, "benchmarks", "tau2-bench-v1.0.1")
    tau3_commit = _git_out(["rev-parse", "HEAD"], tau3_dir) if os.path.isdir(tau3_dir) else None

    return {
        "git_commit": git_commit,
        "git_dirty": bool(dirty_lines) if git_status is not None else None,
        "tau_bench_submodule_commit": submod_commit,
        "tau3_bench_commit": tau3_commit,
        "harness_sha256": file_hashes,
    }


def build_gemini_interactions_input(messages: Sequence[Dict[str, str]]) -> Tuple[List[str], Any]:
    """将标准多轮消息转换为 Gemini Interactions API 原生 `steps` 输入（修复总审 3.6 拍平文本混杂）。"""
    sys_parts = [m["content"] for m in messages if m.get("role") == "system"]
    turns: List[Dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "system":
            continue
        step_type = "user_input" if role == "user" else "model_output"
        turns.append(
            {
                "type": step_type,
                "content": [{"type": "text", "text": m.get("content", "")}],
            }
        )
    if not turns:
        inp: Any = ""
    elif len(turns) == 1 and turns[0]["type"] == "user_input":
        inp = turns[0]["content"][0]["text"]
    else:
        inp = turns
    return sys_parts, inp
# 官方公开参考单价（美元 / 百万 Token）：仅作预算估算参考，实际花费以云端账单为准
PRICING_USD_PER_1M: Dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-carbon": (2.00, 10.00),
    "gemini-4-argon": (2.00, 10.00),
    "deepseek-flash": (0.28, 0.42),
    "deepseek-v4-pro": (0.55, 2.19),
}


@dataclass
class CallRecord:
    role_tag: str  # e.g. "actor", "supervisor", "selector", "verifier", "env_user"
    provider: str
    model_requested: str
    model_returned: str
    is_official: bool
    input_tokens: int
    output_visible_tokens: int
    thought_tokens: int
    billed_output_tokens: int  # 实际按输出计费的总生成 Token（含思考 Token）
    cached_tokens: int
    total_tokens: int          # input_tokens + billed_output_tokens
    est_cost_usd: float
    latency_sec: float
    temperature: float = 0.0
    max_tokens: int = 0
    seed: Optional[int] = None
    num_ctx: Optional[int] = None
    attempt_count: int = 1
    prompt_truncated: bool = False
    raw_usage: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class TokenLedger:
    records: List[CallRecord] = field(default_factory=list)

    def add(self, rec: CallRecord) -> None:
        self.records.append(rec)

    def clone(self) -> "TokenLedger":
        return TokenLedger(records=[ copy_rec for copy_rec in (dataclasses.replace(r, raw_usage=dict(r.raw_usage)) for r in self.records) ])

    @property
    def calls(self) -> int:
        return len(self.records)

    @property
    def input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.records)

    @property
    def billed_output_tokens(self) -> int:
        return sum(r.billed_output_tokens for r in self.records)

    @property
    def thought_tokens(self) -> int:
        return sum(r.thought_tokens for r in self.records)

    @property
    def total_tokens(self) -> int:
        return sum(r.total_tokens for r in self.records)

    @property
    def weighted_tokens(self) -> float:
        """按 1×输入 + 4×输出（含思考）计算的等价成本 Token，供本地模型与跨方法统一对齐。"""
        return float(self.input_tokens + 4 * self.billed_output_tokens)

    @property
    def agent_side_tokens(self) -> int:
        """剔除环境模拟用户（env_user）后，纯属 Agent 侧（actor/supervisor/verifier/selector）消耗的总 Token。"""
        return sum(r.total_tokens for r in self.records if r.role_tag != "env_user")

    @property
    def agent_side_weighted_tokens(self) -> float:
        """剔除 env_user 后的等价成本加权 Token（1×in + 4×billed_out）。"""
        return float(
            sum(
                r.input_tokens + 4 * r.billed_output_tokens
                for r in self.records
                if r.role_tag != "env_user"
            )
        )

    @property
    def est_cost_usd(self) -> float:
        return round(sum(r.est_cost_usd for r in self.records), 6)

    @property
    def wall_time_sec(self) -> float:
        return round(sum(r.latency_sec for r in self.records), 3)

    @property
    def all_official(self) -> bool:
        return bool(self.records) and all(r.is_official for r in self.records)

    @property
    def any_prompt_truncated(self) -> bool:
        return any(r.prompt_truncated for r in self.records)

    def summary(self, include_records: bool = True) -> Dict[str, Any]:
        by_role: Dict[str, int] = {}
        calls_by_role: Dict[str, int] = {}
        for r in self.records:
            by_role[r.role_tag] = by_role.get(r.role_tag, 0) + r.total_tokens
            calls_by_role[r.role_tag] = calls_by_role.get(r.role_tag, 0) + 1
        out: Dict[str, Any] = {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "billed_output_tokens": self.billed_output_tokens,
            "thought_tokens": self.thought_tokens,
            "total_tokens": self.total_tokens,
            "weighted_tokens": self.weighted_tokens,
            "est_cost_usd": self.est_cost_usd,
            "llm_time_sec": self.wall_time_sec,
            "all_official": self.all_official,
            "any_prompt_truncated": self.any_prompt_truncated,
            "tokens_by_role": by_role,
            "calls_by_role": calls_by_role,
        }
        if include_records:
            out["call_records"] = [r.to_dict() for r in self.records]
        return out


@dataclass(frozen=True)
class BudgetCap:
    """代码级硬性算力预算上限（G6 标准实现）。

    所有对比臂共享同一 `BudgetCap`：
    - `max_actor_proposals`: 允许的最大 Actor 动作提案次数（被守卫否决或被重采样丢弃的提案一律计入）；
    - `max_agent_tokens`: 允许的最大 Agent 侧总 Token（含 actor/supervisor/verifier/selector，不含 env_user）；
    - `max_weighted_tokens`: 允许的最大 Agent 侧加权 Token（1×in + 4×out）。
    一旦在调用前或调用返回后超限，立即将环境标为 `budget_exhausted`（`natural_termination=False`、`official_reward=0.0`），
    且调用返回后超限的那一次提案**绝不送入 `env.step()` 执行**。
    """

    max_actor_proposals: Optional[int] = None
    max_agent_tokens: Optional[int] = None
    max_weighted_tokens: Optional[float] = None

    def check_before_call(
        self,
        ledger: TokenLedger,
        actor_proposals: int,
        is_actor_proposal: bool = False,
    ) -> Optional[str]:
        next_props = actor_proposals + (1 if is_actor_proposal else 0)
        if self.max_actor_proposals is not None and next_props > self.max_actor_proposals:
            return (
                f"max_actor_proposals_exceeded({next_props}>{self.max_actor_proposals})"
            )
        if self.max_agent_tokens is not None and ledger.agent_side_tokens >= self.max_agent_tokens:
            return (
                f"max_agent_tokens_reached({ledger.agent_side_tokens}>={self.max_agent_tokens})"
            )
        if (
            self.max_weighted_tokens is not None
            and ledger.agent_side_weighted_tokens >= self.max_weighted_tokens
        ):
            return (
                f"max_weighted_tokens_reached({ledger.agent_side_weighted_tokens}>={self.max_weighted_tokens})"
            )
        return None

    def check_after_call(
        self,
        ledger: TokenLedger,
        actor_proposals: int,
    ) -> Optional[str]:
        if self.max_actor_proposals is not None and actor_proposals > self.max_actor_proposals:
            return (
                f"max_actor_proposals_exceeded({actor_proposals}>{self.max_actor_proposals})"
            )
        if self.max_agent_tokens is not None and ledger.agent_side_tokens > self.max_agent_tokens:
            return (
                f"max_agent_tokens_exceeded({ledger.agent_side_tokens}>{self.max_agent_tokens})"
            )
        if (
            self.max_weighted_tokens is not None
            and ledger.agent_side_weighted_tokens > self.max_weighted_tokens
        ):
            return (
                f"max_weighted_tokens_exceeded({ledger.agent_side_weighted_tokens}>{self.max_weighted_tokens})"
            )
        return None

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


class UnifiedLLMClient:
    """支持 gemini / deepseek / apinebula_openai / apinebula_claude / ollama / vllm 的统一无状态对话客户端。"""

    PROVIDER_CONFIG = {
        "gemini": {"is_official": True, "env": "GEMINI_API_KEY"},
        "deepseek": {"is_official": True, "env": "DEEPSEEK_API_KEY", "base": "https://api.deepseek.com"},
        "apinebula_openai": {"is_official": False, "env": "OPENAI_API_KEY", "base": "https://api.apinebula.ai/v1"},
        "apinebula_claude": {"is_official": False, "env": "ANTHROPIC_API_KEY", "base": "https://api.apinebula.ai/v1"},
        "ollama": {"is_official": True, "env": None, "base": "http://127.0.0.1:11434"},
        "vllm": {"is_official": True, "env": None, "base": os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")},
    }

    def __init__(
        self,
        provider: str,
        model: str,
        default_seed: Optional[int] = None,
        default_num_ctx: Optional[int] = None,
    ):
        if provider not in self.PROVIDER_CONFIG:
            raise ValueError(f"Unsupported provider: {provider}")
        self.provider = provider
        self.model = model
        self.default_seed = default_seed
        self.default_num_ctx = default_num_ctx
        self.cfg = self.PROVIDER_CONFIG[provider]
        self._gemini_client = None
        self._ollama_metadata_cache: Optional[Dict[str, Any]] = None

    def model_metadata(self) -> Dict[str, Any]:
        """获取模型配置与模板摘要（Ollama 在线时查询 `/api/show` 的模板哈希与 num_ctx；离线时不报错）。"""
        meta: Dict[str, Any] = {
            "provider": self.provider,
            "model": self.model,
            "default_seed": self.default_seed,
            "default_num_ctx": self.default_num_ctx,
        }
        if self.provider == "ollama":
            if self._ollama_metadata_cache is not None:
                return {**meta, **self._ollama_metadata_cache}
            base_model = self.model
            for suf in (":nothink", ":think"):
                if base_model.endswith(suf):
                    base_model = base_model[: -len(suf)]
                    break
            try:
                req = urllib.request.Request(
                    self.cfg["base"].rstrip("/") + "/api/show",
                    data=json.dumps({"name": base_model}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3.0) as r:
                    info = json.loads(r.read().decode("utf-8", "replace"))
                tmpl = str(info.get("template") or "")
                params = str(info.get("parameters") or "")
                self._ollama_metadata_cache = {
                    "ollama_template_sha256": hashlib.sha256(tmpl.encode("utf-8")).hexdigest() if tmpl else None,
                    "ollama_parameters": params,
                }
                return {**meta, **self._ollama_metadata_cache}
            except Exception:
                return meta
        return meta

    def chat(
        self,
        messages: List[Dict[str, str]],
        ledger: TokenLedger,
        role_tag: str = "actor",
        temperature: float = 0.0,
        max_tokens: int = 1536,
        timeout: float = 90.0,
        seed: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ) -> str:
        eff_seed = seed if seed is not None else self.default_seed
        eff_ctx = num_ctx if num_ctx is not None else self.default_num_ctx
        if self.provider == "gemini":
            return self._call_gemini(messages, ledger, role_tag, temperature, max_tokens, timeout, eff_seed)
        if self.provider == "ollama":
            return self._call_ollama(messages, ledger, role_tag, temperature, max_tokens, timeout, eff_seed, eff_ctx)
        return self._call_openai_compat(messages, ledger, role_tag, temperature, max_tokens, timeout, eff_seed)

    def _estimate_usd(self, in_tok: int, billed_out_tok: int) -> float:
        in_p, out_p = PRICING_USD_PER_1M.get(self.model, (0.50, 2.00))
        return (in_tok * in_p + billed_out_tok * out_p) / 1_000_000.0

    def _call_gemini(
        self,
        messages: List[Dict[str, str]],
        ledger: TokenLedger,
        role_tag: str,
        temperature: float,
        max_tokens: int,
        timeout: float,
        seed: Optional[int],
    ) -> str:
        key = _get_env_key("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("Missing GEMINI_API_KEY")
        if self._gemini_client is None:
            from google import genai
            self._gemini_client = genai.Client(api_key=key)

        sys_parts, inp = build_gemini_interactions_input(messages)

        gen_cfg: Dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if seed is not None:
            gen_cfg["seed"] = seed

        kwargs: Dict[str, Any] = {
            "model": self.model,
            "input": inp,
            "store": False,
            "generation_config": gen_cfg,
            "timeout": timeout,
        }
        if sys_parts:
            kwargs["system_instruction"] = "\n\n".join(sys_parts)

        t0 = time.time()
        last_err = None
        attempts_used = 0
        for attempt in range(3):
            attempts_used = attempt + 1
            try:
                res = self._gemini_client.interactions.create(**kwargs)
                break
            except Exception as e:
                last_err = e
                if attempt < 2 and ("429" in str(e) or "503" in str(e) or "timeout" in str(e).lower()):
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise RuntimeError(_redact(str(e), key)) from None
        else:
            raise RuntimeError(_redact(str(last_err), key))
        dt = time.time() - t0

        u = getattr(res, "usage", None)
        in_tok = int(getattr(u, "total_input_tokens", 0) or 0)
        out_vis = int(getattr(u, "total_output_tokens", 0) or 0)
        thought_tok = int(getattr(u, "total_thought_tokens", 0) or 0)
        cached_tok = int(getattr(u, "total_cached_tokens", 0) or 0)
        tool_tok = int(getattr(u, "total_tool_use_tokens", 0) or 0)
        raw_total = int(getattr(u, "total_tokens", 0) or (in_tok + out_vis + thought_tok))
        billed_out = max(out_vis + thought_tok, raw_total - in_tok)
        total_tok = in_tok + billed_out

        ledger.add(CallRecord(
            role_tag=role_tag,
            provider=self.provider,
            model_requested=self.model,
            model_returned=str(getattr(res, "model", self.model)),
            is_official=True,
            input_tokens=in_tok,
            output_visible_tokens=out_vis,
            thought_tokens=thought_tok,
            billed_output_tokens=billed_out,
            cached_tokens=cached_tok,
            total_tokens=total_tok,
            est_cost_usd=self._estimate_usd(in_tok, billed_out),
            latency_sec=round(dt, 3),
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            num_ctx=None,
            attempt_count=attempts_used,
            prompt_truncated=False,
            raw_usage={
                "total_input_tokens": in_tok,
                "total_output_tokens": out_vis,
                "total_thought_tokens": thought_tok,
                "total_cached_tokens": cached_tok,
                "total_tool_use_tokens": tool_tok,
                "total_tokens": raw_total,
            },
        ))
        return res.output_text or ""

    def _call_openai_compat(
        self,
        messages: List[Dict[str, str]],
        ledger: TokenLedger,
        role_tag: str,
        temperature: float,
        max_tokens: int,
        timeout: float,
        seed: Optional[int],
    ) -> str:
        env_name = self.cfg["env"]
        key = _get_env_key(env_name) if env_name else "EMPTY"
        if not key:
            raise RuntimeError(f"Missing {env_name}")
        url = self.cfg["base"].rstrip("/") + "/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if seed is not None:
            payload["seed"] = seed

        data_bytes = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "runtimeprompt-harness/1.1",
        }
        t0 = time.time()
        body = None
        last_err = None
        attempts_used = 0
        for attempt in range(3):
            attempts_used = attempt + 1
            req = urllib.request.Request(url, data=data_bytes, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    body = json.loads(r.read().decode("utf-8", "replace"))
                break
            except urllib.error.HTTPError as e:
                err_txt = _redact(e.read().decode("utf-8", "replace")[:400], key)
                last_err = f"HTTP {e.code}: {err_txt}"
                if attempt < 2 and e.code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise RuntimeError(last_err) from None
            except Exception as e:
                last_err = f"{type(e).__name__}: {_redact(str(e)[:200], key)}"
                if attempt < 2:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise RuntimeError(last_err) from None
        dt = time.time() - t0

        u = body.get("usage") or {}
        in_tok = int(u.get("prompt_tokens") or 0)
        comp_tok = int(u.get("completion_tokens") or 0)
        comp_details = u.get("completion_tokens_details") or {}
        thought_tok = int(comp_details.get("reasoning_tokens") or 0)
        prompt_details = u.get("prompt_tokens_details") or {}
        cached_tok = int(prompt_details.get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0)
        raw_total = int(u.get("total_tokens") or (in_tok + comp_tok))
        billed_out = max(comp_tok, raw_total - in_tok)
        out_vis = max(0, billed_out - thought_tok)
        total_tok = in_tok + billed_out

        msg = ((body.get("choices") or [{}])[0].get("message") or {})
        content = msg.get("content") or ""

        ledger.add(CallRecord(
            role_tag=role_tag,
            provider=self.provider,
            model_requested=self.model,
            model_returned=str(body.get("model") or self.model),
            is_official=bool(self.cfg["is_official"]),
            input_tokens=in_tok,
            output_visible_tokens=out_vis,
            thought_tokens=thought_tok,
            billed_output_tokens=billed_out,
            cached_tokens=cached_tok,
            total_tokens=total_tok,
            est_cost_usd=self._estimate_usd(in_tok, billed_out),
            latency_sec=round(dt, 3),
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            num_ctx=None,
            attempt_count=attempts_used,
            prompt_truncated=False,
            raw_usage=dict(u),
        ))
        return content

    def _call_ollama(
        self,
        messages: List[Dict[str, str]],
        ledger: TokenLedger,
        role_tag: str,
        temperature: float,
        max_tokens: int,
        timeout: float,
        seed: Optional[int],
        num_ctx: Optional[int],
    ) -> str:
        url = self.cfg["base"].rstrip("/") + "/api/chat"
        base_model = self.model
        think_flag: Optional[bool] = None
        if self.model.endswith(":nothink"):
            base_model = self.model[: -len(":nothink")]
            think_flag = False
        elif self.model.endswith(":think"):
            base_model = self.model[: -len(":think")]
            think_flag = True

        opts: Dict[str, Any] = {"temperature": temperature, "num_predict": max_tokens}
        if seed is not None:
            opts["seed"] = seed
        if num_ctx is not None:
            opts["num_ctx"] = num_ctx

        payload: Dict[str, Any] = {
            "model": base_model,
            "messages": messages,
            "stream": False,
            "options": opts,
        }
        if think_flag is not None:
            payload["think"] = think_flag

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read().decode("utf-8", "replace"))
        dt = time.time() - t0

        in_tok = int(body.get("prompt_eval_count") or 0)
        billed_out = int(body.get("eval_count") or 0)
        cached_tok = int(body.get("prompt_eval_cached_count") or 0)
        msg_obj = body.get("message") or {}
        content = msg_obj.get("content") or ""
        thinking_txt = msg_obj.get("thinking") or ""
        if thinking_txt and billed_out > 0:
            ratio = len(thinking_txt) / max(1, len(thinking_txt) + len(content))
            thought_tok = int(round(billed_out * ratio))
        else:
            thought_tok = 0
        vis_out = max(0, billed_out - thought_tok)
        truncated = bool(num_ctx is not None and in_tok >= num_ctx)

        ledger.add(CallRecord(
            role_tag=role_tag,
            provider="ollama",
            model_requested=self.model,
            model_returned=str(body.get("model") or base_model),
            is_official=True,
            input_tokens=in_tok,
            output_visible_tokens=vis_out,
            thought_tokens=thought_tok,
            billed_output_tokens=billed_out,
            cached_tokens=cached_tok,
            total_tokens=in_tok + billed_out,
            est_cost_usd=0.0,
            latency_sec=round(dt, 3),
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            num_ctx=num_ctx,
            attempt_count=1,
            prompt_truncated=truncated,
            raw_usage={
                "prompt_eval_count": in_tok,
                "eval_count": billed_out,
                "prompt_eval_cached_count": cached_tok,
                "done_reason": body.get("done_reason"),
            },
        ))
        return content
