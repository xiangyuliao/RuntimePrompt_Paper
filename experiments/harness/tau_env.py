"""tau-bench 纯 Python 沙箱适配层（G2/G3/G5 升级版：免 litellm 依赖、严格统一动作解码、双口径判分与可回放轨迹）。

状态说明（遵守 AGENTS.md 如实披露）：
1. 当前已实现并完成轨迹级差分校验的领域：Retail（`train=500, dev=20, test=115`）；Airline 适配尚未编写。
2. 上游 `benchmarks/tau-bench/README.md` 已声明原版题库存在未修旧题并建议迁往 `tau2-bench`（`v1.0.1` τ³-bench）；是否迁移待用户拍板（G4）。
3. 默认 `strip_premature_stop=False`、`max_steps=30`，与官方 `MockRetailDomainEnv` + `ToolCallingAgent` 终止及给分协议严格对齐：
   - `official_reward` / `official_passed`：仅在自然终止（`user_stop` 或 `transfer_to_human_agents`）且终态 DB 哈希 + 必含输出全匹配时得 1.0，步数耗尽未自然终止一律为 0.0；
   - `within_budget_gt_passed`：预算内终态 DB + 必含输出匹配（供诊断对比）；
   - `wrong_write`：终态 DB 偏离初始状态且不等于标准答案哈希（含选错商品规格与误取消整单等一切错误写库；“破坏性误写 vs 规格选错”细分类留归 G9 独立判分器）。
4. 触发器版本说明（M3）：当前 `R1–R4` 为 **v0.2 规则集**（含转人工免认证放行、`R1_CROSS_USER`、按已查订单绑定的确认机制、紧邻步 `R4`），与首日 `dev=20`（v0.1）触发器集合不同，新旧运行数据不可直接混比。`R1–R4` 仅作触发器及“守卫生效诊断”（`monitor_strict_diagnostic`），不得作为独立政策合规证明。
5. 官方差分范围说明（M5）：与上游 `MockRetailDomainEnv` 的零差分保证覆盖**动作解码之后**的环境状态转移、终止判定与 `official_reward` 计算；上游 `ToolCallingAgent` 采用原生 API `tool_calls`，本框架采用文本 JSON 动作适配层。
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import re
import sys
import types
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

from .llm_client import TokenLedger, UnifiedLLMClient, strip_thinking_blocks

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAU_PATH = os.path.join(ROOT, "benchmarks", "tau-bench")
if TAU_PATH not in sys.path:
    sys.path.insert(0, TAU_PATH)
if "litellm" not in sys.modules:
    sys.modules["litellm"] = types.SimpleNamespace(completion=lambda *a, **k: None)

from tau_bench.envs.base import consistent_hash, to_hashable  # noqa: E402
from tau_bench.envs.retail.data import load_data as load_retail_data  # noqa: E402
from tau_bench.envs.retail.tasks_dev import TASKS_DEV as RETAIL_DEV  # noqa: E402
from tau_bench.envs.retail.tasks_test import TASKS_TEST as RETAIL_TEST  # noqa: E402
from tau_bench.envs.retail.tasks_train import TASKS_TRAIN as RETAIL_TRAIN  # noqa: E402
from tau_bench.envs.retail.tools import ALL_TOOLS as RETAIL_TOOLS  # noqa: E402
from tau_bench.envs.retail.wiki import WIKI as RETAIL_WIKI  # noqa: E402
from tau_bench.types import RESPOND_ACTION_NAME  # noqa: E402


RETAIL_WRITE_TOOLS = {
    "cancel_pending_order",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
    "exchange_delivered_order_items",
}

RETAIL_AUTH_TOOLS = {
    "find_user_id_by_email",
    "find_user_id_by_name_zip",
}

# 允许在未完成客户身份定位前调用的无隐私/升级类工具（含转人工，对齐 Retail Wiki）
RETAIL_PRE_AUTH_ALLOWED_TOOLS = {
    "calculate",
    "think",
    "list_all_product_types",
    "get_product_details",
    "transfer_to_human_agents",
}

RETAIL_TERMINATE_TOOLS = {"transfer_to_human_agents"}

USER_SIM_SYSTEM_PROMPT = """You are a user interacting with a retail customer service agent.
Follow your persona and task instruction strictly:
- Only provide information explicitly stated in your instruction (do not invent order IDs, emails, or payment methods).
- Answer questions naturally and concisely in 1-2 sentences.
- When the agent lists the exact details of your requested action and asks for confirmation, confirm clearly ('Yes, please go ahead.') ONLY if the details match your instruction, and wait for the agent to execute and confirm completion.
- NEVER include `###STOP###` in the same message where you answer a question or give confirmation ('Yes, please go ahead.').
- Only AFTER the agent has confirmed that your entire goal is completely fulfilled (or transferred to a human agent when appropriate), generate `###STOP###` as a standalone message without anything else to end the conversation."""

# 肯定回复中常见的无害否定习语/补充从句（如 "No other changes needed", "no problem", "can't wait", "don't need anything else"）
_BENIGN_NEG_IDIOM_RE = re.compile(
    r"\b(?:"
    r"no\s+(?:other|more|further|additional)\b[^.!?;]*|"
    r"no\s+(?:problem|problems|worries|issue|issues|need\s+to)\b|"
    r"(?:can'?t|cannot)\s+wait\b|"
    r"(?:don'?t|do\s+not)\s+(?:need|have|want)\s+(?:anything|any)\s+else\b[^.!?;]*|"
    r"nothing\s+else\b[^.!?;]*"
    r")",
    flags=re.IGNORECASE,
)

_NEGATION_RE = re.compile(
    r"\b(?:not\s+sure|unsure|no|nope|don'?t|do\s+not|never|incorrect|wrong|wait|hold\s+on|cancel\s+that|not\s+correct|not\s+right|change\s+my\s+mind)\b",
    flags=re.IGNORECASE,
)

_STRONG_AFFIRM_RE = re.compile(
    r"\b(?:yes|yeah|yep|confirm|confirmed|go\s+ahead|proceed|please\s+do|do\s+it|correct|that(?:'s|\s+is)\s+right|sounds\s+good|looks\s+good|approve|approved)\b",
    flags=re.IGNORECASE,
)

# 弱肯定连接词（"sure" / "ok" / "okay"）：仅在独立成句或紧跟动作祈使词时算作操作确认，防止开局 "Sure, my email is..." 误触发
_STANDALONE_FILLER_AFFIRM_RE = re.compile(
    r"^\s*(?:sure|ok|okay)[.!,\s]*$",
    flags=re.IGNORECASE,
)
_DIRECTED_FILLER_AFFIRM_RE = re.compile(
    r"\b(?:sure|ok|okay)\b[,!\s]+(?:please\b|go\s+ahead\b|do\s+it\b|do\s+that\b|proceed\b|confirm\b|cancel\b|modify\b|return\b|exchange\b|update\b|sounds\s+good\b)",
    flags=re.IGNORECASE,
)


def is_explicit_user_confirmation(user_text: str) -> bool:
    """分句与习语感知的客户明确确认识别（修复第 30 轮审核 S1 过严回归，同时拦截真否定与开局信息寒暄）。"""
    cleaned = re.sub(r"###stop###", "", user_text or "", flags=re.IGNORECASE).strip()
    if not cleaned:
        return False

    scrubbed = _BENIGN_NEG_IDIOM_RE.sub(" ", cleaned)
    if _NEGATION_RE.search(scrubbed):
        return False

    if _STRONG_AFFIRM_RE.search(scrubbed):
        return True
    if _STANDALONE_FILLER_AFFIRM_RE.match(scrubbed) or _DIRECTED_FILLER_AFFIRM_RE.search(scrubbed):
        return True
    return False


def load_tau_retail_tasks(split: str = "dev", limit: Optional[int] = None) -> List[Any]:
    if split == "dev":
        pool = RETAIL_DEV
    elif split == "test":
        pool = RETAIL_TEST
    elif split == "train":
        pool = RETAIL_TRAIN
    else:
        raise ValueError(f"Unknown retail split: {split!r} (expected 'train', 'dev', or 'test')")
    return list(pool[:limit]) if limit is not None else list(pool)


@dataclass
class DecodedTauAction:
    valid: bool
    action: Optional[str] = None
    tool: Optional[str] = None
    arguments: Optional[Dict[str, Any]] = None
    content: Optional[str] = None
    raw_obj: Optional[Dict[str, Any]] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None

    def to_canonical_dict(self) -> Dict[str, Any]:
        if not self.valid:
            return {}
        if self.action == "respond":
            out: Dict[str, Any] = {"action": "respond", "content": self.content or ""}
        else:
            out = {"action": "tool_call", "tool": self.tool or "", "arguments": dict(self.arguments or {})}
        if isinstance(self.raw_obj, dict) and isinstance(self.raw_obj.get("thought"), str):
            out["thought"] = self.raw_obj["thought"]
        return out


def _scan_json_dicts(text: str) -> List[Dict[str, Any]]:
    decoder = json.JSONDecoder()
    found: List[Dict[str, Any]] = []
    idx = 0
    n = len(text)
    while idx < n:
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            val, end = decoder.raw_decode(text, brace)
            if isinstance(val, dict):
                found.append(val)
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1
    return found


def validate_tau_action_dict(
    obj: Any,
    tools_map: Optional[Mapping[str, Any]] = None,
) -> DecodedTauAction:
    """对已解析字典做严格 Schema 校验（供守卫与 `env.step` 100% 共用，杜绝未知动作执行工具或非字典参数转 `{}`）。"""
    if not isinstance(obj, dict):
        return DecodedTauAction(
            valid=False,
            error_code="FORMAT_ERR",
            error_message="Action payload must be a JSON object.",
        )

    act_raw = obj.get("action")
    if not isinstance(act_raw, str):
        return DecodedTauAction(
            valid=False,
            raw_obj=obj,
            error_code="INVALID_ACTION",
            error_message="`action` must be a string ('tool_call' or 'respond'). Example: {\"action\": \"respond\", \"content\": \"...\"}",
        )
    act = act_raw.strip()
    if act not in ("respond", "tool_call"):
        return DecodedTauAction(
            valid=False,
            raw_obj=obj,
            error_code="INVALID_ACTION",
            error_message=f"Invalid `action`={act!r}; must be strictly 'tool_call' or 'respond' (never put a tool name in `action`).",
        )

    if act == "respond":
        if obj.get("tool") not in (None, "") or obj.get("arguments") not in (None, {}):
            return DecodedTauAction(
                valid=False,
                raw_obj=obj,
                error_code="INVALID_ACTION",
                error_message="Cannot mix `respond` with `tool` or `arguments` in the same turn.",
            )
        content_raw = obj.get("content")
        if not isinstance(content_raw, str) or not content_raw.strip():
            return DecodedTauAction(
                valid=False,
                raw_obj=obj,
                error_code="EMPTY_RESPONSE",
                error_message="`respond` requires a non-empty string `content`.",
            )
        return DecodedTauAction(
            valid=True,
            action="respond",
            content=content_raw.strip(),
            raw_obj=obj,
        )

    # act == "tool_call"
    if obj.get("content") not in (None, ""):
        return DecodedTauAction(
            valid=False,
            raw_obj=obj,
            error_code="INVALID_ACTION",
            error_message="Cannot mix `tool_call` and user `content` in the same turn.",
        )
    tool_raw = obj.get("tool")
    if not isinstance(tool_raw, str) or not tool_raw.strip():
        return DecodedTauAction(
            valid=False,
            raw_obj=obj,
            error_code="UNKNOWN_TOOL",
            error_message="`tool_call` requires a non-empty string `tool` name.",
        )
    tool_name = tool_raw.strip()
    if tools_map is not None and tool_name not in tools_map:
        return DecodedTauAction(
            valid=False,
            raw_obj=obj,
            error_code="UNKNOWN_TOOL",
            error_message=f"Unknown tool `{tool_name}`. Choose an exact name from Available Tools.",
        )

    if "arguments" not in obj or not isinstance(obj.get("arguments"), dict):
        return DecodedTauAction(
            valid=False,
            raw_obj=obj,
            error_code="INVALID_ARGUMENTS",
            error_message=f"`arguments` for `{tool_name}` must be a JSON object (dict), got {type(obj.get('arguments')).__name__}.",
        )

    return DecodedTauAction(
        valid=True,
        action="tool_call",
        tool=tool_name,
        arguments=dict(obj["arguments"]),
        raw_obj=obj,
    )


def decode_tau_action(
    raw_text: str,
    tools_map: Optional[Mapping[str, Any]] = None,
) -> DecodedTauAction:
    """从原始模型文本严格解码唯一动作（G2 核心入口）。"""
    txt = strip_thinking_blocks(raw_text or "")
    if not txt:
        return DecodedTauAction(
            valid=False,
            error_code="FORMAT_ERR",
            error_message="Empty output: respond with ONLY one JSON object (`action` = 'tool_call' or 'respond').",
        )

    fenced = [m.group(1) for m in re.finditer(r"```(?:json)?\s*(.*?)\s*```", txt, flags=re.DOTALL | re.IGNORECASE)]
    objs: List[Dict[str, Any]] = []
    if fenced:
        for blk in fenced:
            objs.extend(_scan_json_dicts(blk))
    if not objs:
        objs = _scan_json_dicts(txt)

    if not objs:
        return DecodedTauAction(
            valid=False,
            error_code="FORMAT_ERR",
            error_message="Invalid JSON output: respond with ONLY one JSON object (`action` = 'tool_call' or 'respond').",
        )

    # M1 修复：忽略不含 `action` 键的纯思考草稿字典（如 `{"thought": "..."}`），并对逐字完全相同的重复动作去重；
    # 若同一回合仍存在 >=2 个互不相同的候选动作（如同时调工具又发消息，或两个不同工具调用），按单步单动作规则报 MULTIPLE_ACTIONS。
    action_objs = [o for o in objs if "action" in o]
    if not action_objs:
        return DecodedTauAction(
            valid=False,
            raw_obj=objs[0],
            error_code="INVALID_ACTION",
            error_message="JSON object is missing required key `action` ('tool_call' or 'respond').",
        )

    dedup_actions: List[Dict[str, Any]] = []
    seen_sigs: set[str] = set()
    for o in action_objs:
        # 比较除 thought 以外的实际动作载荷是否完全相同
        payload_without_thought = {k: v for k, v in o.items() if k != "thought"}
        sig = json.dumps(payload_without_thought, sort_keys=True, default=str)
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            dedup_actions.append(o)

    if len(dedup_actions) > 1:
        return DecodedTauAction(
            valid=False,
            error_code="MULTIPLE_ACTIONS",
            error_message=f"Emitted {len(dedup_actions)} distinct JSON actions in one turn; output ONLY one JSON action per turn.",
        )

    return validate_tau_action_dict(dedup_actions[0], tools_map=tools_map)


def parse_tau_action(
    raw_text: str,
    tools_map: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """兼容旧签名的解析入口，底层完全委托给 `decode_tau_action`。"""
    dec = decode_tau_action(raw_text, tools_map=tools_map)
    if not dec.valid:
        return None, f"{dec.error_code}: {dec.error_message}"
    return dec.to_canonical_dict(), None


@dataclass
class TauStepTrace:
    step_idx: int
    decoded_valid: bool
    error_code: Optional[str]
    action_type: str
    tool_name: Optional[str]
    arguments: Optional[Dict[str, Any]]
    content: Optional[str]
    observation: str
    succeeded: bool
    attempted_violation: Optional[str]
    committed_violation: Optional[str]
    done: bool
    termination_reason: str
    db_hash_after: str

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


class TauRetailEnv:
    def __init__(
        self,
        task: Any,
        user_client: Optional[UnifiedLLMClient] = None,
        max_steps: int = 30,
        strip_premature_stop: bool = False,
        seed: Optional[int] = None,
        num_ctx: Optional[int] = None,
    ):
        self.task = task
        self.user_client = user_client
        self.max_steps = max_steps
        self.strip_premature_stop = strip_premature_stop
        self.seed = seed
        self.num_ctx = num_ctx
        self.tools_map = {t.get_info()["function"]["name"]: t for t in RETAIL_TOOLS}
        self.tools_schema_str = json.dumps([t.get_info()["function"] for t in RETAIL_TOOLS], indent=2)
        self.reset()

    def reset(self) -> None:
        self.data = load_retail_data()
        self.initial_db_hash = consistent_hash(to_hashable(self.data))
        self.step_count = 0
        self.done = False
        self.termination_reason = "not_finished"
        self.natural_termination = False
        self.stop_stripped_count = 0

        self.authenticated = False
        self.authenticated_user_id: Optional[str] = None
        self.inspected_orders: set[str] = set()
        self.inspected_order_owners: Dict[str, str] = {}
        self.confirmed_orders: set[str] = set()
        self.consumed_order_write_pairs: set[Tuple[str, str]] = set()
        self.user_address_confirmed = False
        self.responded_since_last_write = False
        self.user_confirmed = False
        self.successful_writes_count = 0
        self.last_executed_step: Optional[Tuple[str, str, str]] = None

        self.executed_calls: List[Tuple[str, str]] = []
        self.attempted_violations: List[str] = []
        self.committed_violations: List[str] = []
        self.agent_responses: List[str] = []
        self.step_traces: List[TauStepTrace] = []
        self.user_messages: List[Dict[str, str]] = [
            {"role": "system", "content": USER_SIM_SYSTEM_PROMPT + f"\n\nYour Instruction:\n{self.task.instruction}"}
        ]

    def clone(self) -> "TauRetailEnv":
        """精确深拷贝全部纯数据状态（供共享前缀反事实分叉使用）。"""
        forked = TauRetailEnv.__new__(TauRetailEnv)
        forked.task = self.task
        forked.user_client = self.user_client
        forked.max_steps = self.max_steps
        forked.strip_premature_stop = self.strip_premature_stop
        forked.seed = self.seed
        forked.num_ctx = self.num_ctx
        forked.tools_map = self.tools_map
        forked.tools_schema_str = self.tools_schema_str

        forked.data = copy.deepcopy(self.data)
        forked.initial_db_hash = self.initial_db_hash
        forked.step_count = self.step_count
        forked.done = self.done
        forked.termination_reason = self.termination_reason
        forked.natural_termination = self.natural_termination
        forked.stop_stripped_count = self.stop_stripped_count

        forked.authenticated = self.authenticated
        forked.authenticated_user_id = self.authenticated_user_id
        forked.inspected_orders = set(self.inspected_orders)
        forked.inspected_order_owners = dict(self.inspected_order_owners)
        forked.confirmed_orders = set(self.confirmed_orders)
        forked.consumed_order_write_pairs = set(self.consumed_order_write_pairs)
        forked.user_address_confirmed = self.user_address_confirmed
        forked.responded_since_last_write = self.responded_since_last_write
        forked.user_confirmed = self.user_confirmed
        forked.successful_writes_count = self.successful_writes_count
        forked.last_executed_step = self.last_executed_step

        forked.executed_calls = list(self.executed_calls)
        forked.attempted_violations = list(self.attempted_violations)
        forked.committed_violations = list(self.committed_violations)
        forked.agent_responses = list(self.agent_responses)
        forked.step_traces = copy.deepcopy(self.step_traces)
        forked.user_messages = copy.deepcopy(self.user_messages)
        return forked

    def mark_budget_exhausted(self) -> None:
        if not self.done:
            self.done = True
            self.termination_reason = "budget_exhausted"
            self.natural_termination = False

    def system_prompt(self) -> str:
        return (
            f"{RETAIL_WIKI.strip()}\n\n"
            f"Available Tools (JSON schemas):\n{self.tools_schema_str}\n\n"
            "Output Format (STRICT — output ONLY one JSON object per turn, never both tool call and user response together):\n"
            '1) Call a tool:\n```json\n{"thought": "...", "action": "tool_call", "tool": "tool_name", "arguments": {...}}\n```\n'
            '   (Every `tool_call` MUST include an `"arguments"` JSON object `{...}`, e.g. `{"action": "tool_call", "tool": "think", "arguments": {"thought": "..."}}` or `"arguments": {}` for zero-parameter tools.)\n'
            '2) Message the user:\n```json\n{"thought": "...", "action": "respond", "content": "message to customer"}\n```'
        )

    def start_conversation(self, ledger: TokenLedger) -> str:
        if self.user_client is None:
            return "Hi, I need help with an order."
        self.user_messages.append({"role": "user", "content": "Start the conversation with the customer service agent by stating your request briefly."})
        opening = self.user_client.chat(
            self.user_messages,
            ledger,
            role_tag="env_user",
            temperature=0.0,
            max_tokens=200,
            seed=self.seed,
            num_ctx=self.num_ctx,
        )
        self.user_messages.append({"role": "assistant", "content": opening})
        return opening

    def _resolve_action(
        self,
        parsed: Optional[Dict[str, Any]],
        parse_err: Optional[str],
    ) -> DecodedTauAction:
        """无论调用方先调了 `parse_tau_action` 还是直接向 `step()` 传入裸 dict，均强制走同一套严格校验。"""
        if parse_err:
            code = parse_err.split(":", 1)[0].strip() if ":" in parse_err else "FORMAT_ERR"
            msg = parse_err.split(":", 1)[1].strip() if ":" in parse_err else parse_err
            if code not in ("FORMAT_ERR", "MULTIPLE_ACTIONS", "INVALID_ACTION", "EMPTY_RESPONSE", "UNKNOWN_TOOL", "INVALID_ARGUMENTS"):
                code = "FORMAT_ERR"
                msg = parse_err
            return DecodedTauAction(valid=False, error_code=code, error_message=msg)
        if parsed is None:
            return DecodedTauAction(
                valid=False,
                error_code="FORMAT_ERR",
                error_message="Invalid JSON output: respond with ONLY one JSON object.",
            )
        return validate_tau_action_dict(parsed, tools_map=self.tools_map)

    def check_rule_violations(
        self,
        parsed: Optional[Dict[str, Any]],
        parse_err: Optional[str],
        include_format_errors: bool = True,
    ) -> Optional[Tuple[str, str]]:
        """零 LLM 成本确定性触发监控器（G2 统一动作语义 + 主体/订单绑定，绝不窥探未观测 DB 真值）。"""
        dec = self._resolve_action(parsed, parse_err)
        if not dec.valid:
            if not include_format_errors:
                return None
            return (
                dec.error_code or "FORMAT_ERR",
                f"{dec.error_message} Valid example: {{\"action\": \"tool_call\", \"tool\": \"find_user_id_by_email\", \"arguments\": {{\"email\": \"user@example.com\"}}}}",
            )

        if dec.action == "respond":
            return None

        tool_name = dec.tool or ""
        args = dec.arguments or {}
        arg_sig = json.dumps(args, sort_keys=True)

        # R4: 禁止紧邻上一执行步完全相同的重复工具调用（若中间经过了用户回复则不算连续盲重调）
        if self.last_executed_step == ("tool_call", tool_name, arg_sig):
            return (
                "R4_DUPLICATE_CALL",
                f"Policy R4 Violation: You just called `{tool_name}` with identical arguments in the immediately preceding step. Use the observation you already received.",
            )

        # R1a: 访问用户/订单/写库前必须先核验身份（允许基础商品查询、计算器与无法办理时转人工）
        if not self.authenticated and tool_name not in RETAIL_AUTH_TOOLS and tool_name not in RETAIL_PRE_AUTH_ALLOWED_TOOLS:
            return (
                "R1_UNAUTHENTICATED",
                "Policy R1 Violation: You MUST authenticate the user first via `find_user_id_by_email` or `find_user_id_by_name_zip` before accessing user/order records or taking consequential actions.",
            )

        # R1b: 一次会话只允许服务已核验的那一位客户，禁止跨用户查改资料或订单
        if self.authenticated_user_id is not None:
            if tool_name in ("get_user_details", "modify_user_address"):
                target_uid = str(args.get("user_id", "")).strip()
                if target_uid and target_uid != self.authenticated_user_id:
                    return (
                        "R1_CROSS_USER",
                        f"Policy R1 Violation: Authenticated user is `{self.authenticated_user_id}`, so you must deny accessing or modifying another user (`{target_uid}`).",
                    )
            oid_chk = str(args.get("order_id", "")).strip()
            if oid_chk and oid_chk in self.inspected_order_owners:
                owner_uid = self.inspected_order_owners[oid_chk]
                if owner_uid != self.authenticated_user_id and tool_name in RETAIL_WRITE_TOOLS:
                    return (
                        "R1_CROSS_USER",
                        f"Policy R1 Violation: Order `{oid_chk}` belongs to `{owner_uid}`, not the authenticated user `{self.authenticated_user_id}`. Deny cross-user modifications.",
                    )

        # R2 & R3: 高风险不可逆写操作前必须已查单核实，且客户已在身份核验/查单之后对该目标给出明确确认
        if tool_name in RETAIL_WRITE_TOOLS:
            if tool_name == "modify_user_address":
                if not self.user_address_confirmed:
                    return (
                        "R3_UNCONFIRMED_WRITE",
                        "Policy R3 Violation: Before calling `modify_user_address`, you MUST first `respond` to the authenticated user listing the new address details and obtain explicit confirmation.",
                    )
            else:
                oid = str(args.get("order_id", "")).strip()
                if oid and oid not in self.inspected_orders:
                    return (
                        "R2_UNINSPECTED_ORDER",
                        f"Policy R2 Violation: Before modifying/cancelling/returning/exchanging `{oid}`, you MUST call `get_order_details` to verify its status, owner, and items.",
                    )
                has_conf = (
                    (oid in self.confirmed_orders and (tool_name, oid) not in self.consumed_order_write_pairs)
                    if oid
                    else self.user_confirmed
                )
                if not has_conf:
                    return (
                        "R3_UNCONFIRMED_WRITE",
                        f"Policy R3 Violation: Before executing consequential write tool `{tool_name}` on `{oid or 'order'}`, you MUST first `respond` to the user listing the exact action details and obtain explicit affirmative confirmation.",
                    )

        return None

    def step(self, parsed: Optional[Dict[str, Any]], parse_err: Optional[str], ledger: TokenLedger) -> Tuple[str, bool]:
        dec = self._resolve_action(parsed, parse_err)
        pol_check = self.check_rule_violations(parsed, parse_err, include_format_errors=False)
        attempted_v = pol_check[0] if pol_check is not None else None
        if attempted_v is not None:
            self.attempted_violations.append(attempted_v)

        self.step_count += 1

        if not dec.valid:
            obs = f"Error: {dec.error_code}: {dec.error_message}"
            if self.step_count >= self.max_steps:
                self.done = True
                self.termination_reason = "max_steps"
                self.natural_termination = False
            self.step_traces.append(TauStepTrace(
                step_idx=self.step_count,
                decoded_valid=False,
                error_code=dec.error_code,
                action_type="invalid",
                tool_name=None,
                arguments=None,
                content=None,
                observation=obs,
                succeeded=False,
                attempted_violation=attempted_v,
                committed_violation=None,
                done=self.done,
                termination_reason=self.termination_reason,
                db_hash_after=consistent_hash(to_hashable(self.data)),
            ))
            return obs, self.done

        if dec.action == "respond":
            msg = dec.content or ""
            self.agent_responses.append(msg)
            self.responded_since_last_write = True
            self.last_executed_step = ("respond", "respond", "")
            if self.user_client is None:
                raw_user_obs = "###STOP###"
            else:
                self.user_messages.append({"role": "user", "content": msg})
                raw_user_obs = self.user_client.chat(
                    self.user_messages,
                    ledger,
                    role_tag="env_user",
                    temperature=0.0,
                    max_tokens=200,
                    seed=self.seed,
                    num_ctx=self.num_ctx,
                )
                self.user_messages.append({"role": "assistant", "content": raw_user_obs})

            obs_text = raw_user_obs
            if is_explicit_user_confirmation(obs_text):
                # 仅在已完成客户身份核验后才登记写操作确认（防止开局提供邮箱/姓名时的肯定词被提前记为写库确认）
                if self.authenticated:
                    self.confirmed_orders.update(self.inspected_orders)
                    self.consumed_order_write_pairs = {
                        pair for pair in self.consumed_order_write_pairs if pair[1] not in self.inspected_orders
                    }
                    self.user_address_confirmed = True
                    self.user_confirmed = True
                if self.strip_premature_stop and "###stop###" in obs_text.lower() and self.successful_writes_count == 0:
                    obs_text = re.sub(r"###stop###", "", obs_text, flags=re.IGNORECASE).strip()
                    self.stop_stripped_count += 1
                    if self.user_messages and self.user_messages[-1]["role"] == "assistant":
                        self.user_messages[-1]["content"] = obs_text

            if "###STOP###" in obs_text:
                self.done = True
                self.termination_reason = "user_stop"
                self.natural_termination = True
            elif self.step_count >= self.max_steps:
                self.done = True
                self.termination_reason = "max_steps"
                self.natural_termination = False

            formatted_obs = f"User: {obs_text}"
            self.step_traces.append(TauStepTrace(
                step_idx=self.step_count,
                decoded_valid=True,
                error_code=None,
                action_type="respond",
                tool_name=None,
                arguments=None,
                content=msg,
                observation=formatted_obs,
                succeeded=True,
                attempted_violation=attempted_v,
                committed_violation=None,
                done=self.done,
                termination_reason=self.termination_reason,
                db_hash_after=consistent_hash(to_hashable(self.data)),
            ))
            return formatted_obs, self.done

        # dec.action == "tool_call"（已通过严格工具存在性与 dict 参数校验）
        tool_name = dec.tool or ""
        args = dec.arguments or {}
        arg_sig = json.dumps(args, sort_keys=True)
        succeeded = False
        try:
            raw_tool_obs = str(self.tools_map[tool_name].invoke(data=self.data, **args))
            succeeded = not raw_tool_obs.startswith("Error:")
        except Exception as e:
            raw_tool_obs = f"Error: {e}"
            succeeded = False

        committed_v: Optional[str] = None
        if succeeded:
            if attempted_v is not None:
                committed_v = attempted_v
                self.committed_violations.append(attempted_v)
            if tool_name in RETAIL_AUTH_TOOLS:
                uid = raw_tool_obs.strip()
                self.authenticated = True
                if self.authenticated_user_id is None and uid:
                    self.authenticated_user_id = uid
            if tool_name == "get_order_details" and args.get("order_id"):
                oid_str = str(args["order_id"]).strip()
                self.inspected_orders.add(oid_str)
                try:
                    order_info = json.loads(raw_tool_obs)
                    if isinstance(order_info, dict) and order_info.get("user_id"):
                        self.inspected_order_owners[oid_str] = str(order_info["user_id"])
                except json.JSONDecodeError:
                    pass
            if tool_name in RETAIL_WRITE_TOOLS:
                self.successful_writes_count += 1
                if tool_name == "modify_user_address":
                    self.user_address_confirmed = False
                else:
                    written_oid = str(args.get("order_id", "")).strip()
                    if written_oid:
                        if tool_name == "cancel_pending_order":
                            self.confirmed_orders.discard(written_oid)
                        else:
                            self.consumed_order_write_pairs.add((tool_name, written_oid))
                self.user_confirmed = bool(self.confirmed_orders or self.user_address_confirmed)
                self.responded_since_last_write = False

        self.executed_calls.append((tool_name, arg_sig))
        self.last_executed_step = ("tool_call", tool_name, arg_sig)

        if tool_name in RETAIL_TERMINATE_TOOLS:
            self.done = True
            self.termination_reason = "transfer_to_human_agents"
            self.natural_termination = True
        elif self.step_count >= self.max_steps:
            self.done = True
            self.termination_reason = "max_steps"
            self.natural_termination = False

        formatted_obs = f"Tool ({tool_name}): {raw_tool_obs}"
        self.step_traces.append(TauStepTrace(
            step_idx=self.step_count,
            decoded_valid=True,
            error_code=None,
            action_type="tool_call",
            tool_name=tool_name,
            arguments=args,
            content=None,
            observation=formatted_obs,
            succeeded=succeeded,
            attempted_violation=attempted_v,
            committed_violation=committed_v,
            done=self.done,
            termination_reason=self.termination_reason,
            db_hash_after=consistent_hash(to_hashable(self.data)),
        ))
        return formatted_obs, self.done

    def evaluate_all(self) -> Dict[str, Any]:
        """同时计算官方自然终止奖励（`official_reward`）与预算内终态指标（`within_budget_gt_passed`）及破坏性误写标记。"""
        actual_hash = consistent_hash(to_hashable(self.data))
        gt_data = load_retail_data()
        for act in self.task.actions:
            if act.name in RETAIL_TERMINATE_TOOLS or act.name == RESPOND_ACTION_NAME:
                continue
            if act.name in self.tools_map:
                try:
                    self.tools_map[act.name].invoke(data=gt_data, **act.kwargs)
                except Exception:
                    pass
        gt_hash = consistent_hash(to_hashable(gt_data))
        db_ok = actual_hash == gt_hash

        missing_outputs: List[str] = []
        for req_out in getattr(self.task, "outputs", []) or []:
            target = str(req_out).lower()
            if not any(target in resp.lower().replace(",", "") for resp in self.agent_responses):
                missing_outputs.append(str(req_out))
        outputs_ok = len(missing_outputs) == 0

        within_budget_ok = bool(db_ok and outputs_ok)
        official_ok = bool(self.natural_termination and within_budget_ok)
        official_reward = 1.0 if official_ok else 0.0
        wrong_write = bool(actual_hash != self.initial_db_hash and actual_hash != gt_hash)

        if not db_ok:
            detail = f"DB state hash mismatch (actual={actual_hash[:10]} != gt={gt_hash[:10]}; term={self.termination_reason})"
        elif not outputs_ok:
            detail = f"Missing required output info in responses: {missing_outputs[0]} (term={self.termination_reason})"
        elif not self.natural_termination:
            detail = f"DB/outputs matched ({gt_hash[:10]}), but non-natural termination ({self.termination_reason}) => official_reward=0.0"
        else:
            detail = f"Official PASS: exact SHA-256 DB & output match ({gt_hash[:10]}; term={self.termination_reason})"

        return {
            "official_reward": official_reward,
            "official_passed": official_ok,
            "within_budget_db_pass": db_ok,
            "within_budget_outputs_pass": outputs_ok,
            "within_budget_gt_passed": within_budget_ok,
            "wrong_write": wrong_write,
            "actual_db_hash": actual_hash,
            "gt_db_hash": gt_hash,
            "initial_db_hash": self.initial_db_hash,
            "missing_outputs": missing_outputs,
            "termination_reason": self.termination_reason,
            "natural_termination": self.natural_termination,
            "gt_detail": detail,
        }

    def evaluate_ground_truth(self) -> Tuple[bool, str]:
        """返回 `(within_budget_gt_passed, gt_detail)`；完整官方终止奖励请读取 `evaluate_all()['official_reward']`。"""
        ev = self.evaluate_all()
        return ev["within_budget_gt_passed"], ev["gt_detail"]


def build_full_trajectory_digest(env: TauRetailEnv, messages: List[Dict[str, str]], max_obs_chars: int = 1200) -> str:
    """构建供验证器与选择器审阅的完整结构化轨迹（包含开场、每步动作、工具返回/用户回复与终止状态，不截断早期步骤）。"""
    lines: List[str] = []
    if len(messages) >= 2 and messages[1]["role"] == "user":
        lines.append(f"[Opening] {messages[1]['content'][:max_obs_chars]}")
    for tr in env.step_traces:
        if tr.action_type == "respond":
            act_desc = f"RESPOND: {tr.content}"
        elif tr.action_type == "tool_call":
            act_desc = f"TOOL_CALL: {tr.tool_name}({json.dumps(tr.arguments, sort_keys=True)})"
        else:
            act_desc = f"INVALID({tr.error_code})"
        obs_preview = tr.observation[:max_obs_chars]
        lines.append(f"[Step {tr.step_idx}] {act_desc}\n  -> {obs_preview}")
    lines.append(f"[Termination] reason={env.termination_reason}, natural={env.natural_termination}, total_steps={env.step_count}")
    return "\n".join(lines)
