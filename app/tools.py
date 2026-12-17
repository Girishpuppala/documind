"""Tool calling: two tools (calculator, today's date) and our own tool loop.

The loop is written by hand instead of using an SDK helper, so you can see exactly what
happens: send the tools with the request -> the model asks for a tool -> we run it ->
we send the result back -> repeat until the model gives a final answer.

Each provider spells this differently, so there is one small adapter per provider.
"""

import ast
import json
import math
import operator
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel

from app.llm import LLM, ChatRequest, ChatResponse, ProviderError, Usage, _post_json

MAX_TOOL_STEPS = 5

# ---------------------------------------------------------------------------
# The tools
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression exactly. Use it for any calculation instead of "
                       "doing math in your head. Supports + - * / // % ** and parentheses, plus sqrt(), "
                       "round(), abs(), min() and max().",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "For example: (1250 * 12) / 52"}},
            "required": ["expression"],
        },
    },
    {
        "name": "get_current_date",
        "description": "Get today's date, weekday and current time. Use it for questions about today, now, "
                       "or how long until or since a date.",
        "parameters": {
            "type": "object",
            "properties": {"timezone": {"type": "string",
                                        "description": "IANA time zone, e.g. America/New_York. Default: UTC"}},
            "required": [],
        },
    },
]

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"sqrt": math.sqrt, "round": round, "abs": abs, "min": min, "max": max}


def calculate(expression: str) -> float | int:
    """Safe arithmetic: parses the expression and only allows numbers, operators and a few
    math functions. Never uses eval(), so input like __import__('os') is rejected."""
    if len(expression) > 300:
        raise ValueError("expression too long")

    def ev(node: ast.AST):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("exponent too large")
            return _BINARY[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
                and not node.keywords):
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"not allowed: {ast.unparse(node) if hasattr(ast, 'unparse') else type(node).__name__}")

    result = ev(ast.parse(expression.replace("^", "**"), mode="eval"))
    if isinstance(result, float) and result.is_integer() and abs(result) < 1e15:
        return int(result)
    return round(result, 10) if isinstance(result, float) else result


def current_date(timezone: str | None = None) -> dict:
    tz_name = timezone or "UTC"
    try:
        tz = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError) as e:
        raise ValueError(f"unknown time zone '{tz_name}'") from e
    now = datetime.now(tz)
    return {"date": now.date().isoformat(), "weekday": now.strftime("%A"), "time": now.strftime("%H:%M"),
            "timezone": tz_name}


def run_tool(name: str, args: dict) -> str:
    """Run a tool and return its result as text. Errors go back to the model as text too,
    so it can correct itself (e.g. fix a bad expression) instead of the request failing."""
    try:
        if name == "calculator":
            return str(calculate(str(args.get("expression", ""))))
        if name == "get_current_date":
            return json.dumps(current_date(args.get("timezone")))
        return f"error: unknown tool '{name}'"
    except (ValueError, TypeError, ZeroDivisionError, SyntaxError, OverflowError) as e:
        return f"error: {e}"


class ToolCall(BaseModel):
    name: str
    arguments: dict
    result: str


# ---------------------------------------------------------------------------
# The tool loop, one adapter per provider
# ---------------------------------------------------------------------------


def _add(usage: Usage, tin: int | None, tout: int | None) -> None:
    usage.input_tokens = (usage.input_tokens or 0) + (tin or 0)
    usage.output_tokens = (usage.output_tokens or 0) + (tout or 0)


async def _anthropic(llm: LLM, req: ChatRequest, calls: list[ToolCall], usage: Usage) -> tuple[str, str | None, str]:
    payload = llm._payload(req, False)
    payload["tools"] = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                        for t in TOOLS]
    for _ in range(MAX_TOOL_STEPS):
        data = await llm.send(payload)  # drops temperature if the model rejects it
        u = data.get("usage") or {}
        _add(usage, u.get("input_tokens"), u.get("output_tokens"))
        blocks = data.get("content", [])
        uses = [b for b in blocks if b.get("type") == "tool_use"]
        if data.get("stop_reason") != "tool_use" or not uses:
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            return text, data.get("stop_reason"), data.get("model", llm.model_for(req))
        payload["messages"].append({"role": "assistant", "content": blocks})
        results = []
        for b in uses:
            out = run_tool(b["name"], b.get("input") or {})
            calls.append(ToolCall(name=b["name"], arguments=b.get("input") or {}, result=out))
            results.append({"type": "tool_result", "tool_use_id": b["id"], "content": out})
        payload["messages"].append({"role": "user", "content": results})
    raise ProviderError(llm.name, f"the model kept calling tools after {MAX_TOOL_STEPS} steps", 502)


def _openai_tools() -> list[dict]:
    return [{"type": "function", "function": t} for t in TOOLS]


async def _openai(llm: LLM, req: ChatRequest, calls: list[ToolCall], usage: Usage) -> tuple[str, str | None, str]:
    payload = llm._payload(req, False)
    payload["tools"] = _openai_tools()
    for _ in range(MAX_TOOL_STEPS):
        data = await _post_json(llm.client, llm.name, llm._url, payload, llm._headers)
        u = data.get("usage") or {}
        _add(usage, u.get("prompt_tokens"), u.get("completion_tokens"))
        choice = data["choices"][0]
        msg = choice["message"]
        if not msg.get("tool_calls"):
            return msg.get("content") or "", choice.get("finish_reason"), data.get("model", llm.model_for(req))
        payload["messages"].append(msg)
        for c in msg["tool_calls"]:
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except ValueError:
                args = {}
            out = run_tool(c["function"]["name"], args)
            calls.append(ToolCall(name=c["function"]["name"], arguments=args, result=out))
            payload["messages"].append({"role": "tool", "tool_call_id": c["id"], "content": out})
    raise ProviderError(llm.name, f"the model kept calling tools after {MAX_TOOL_STEPS} steps", 502)


async def _ollama(llm: LLM, req: ChatRequest, calls: list[ToolCall], usage: Usage) -> tuple[str, str | None, str]:
    payload = llm._payload(req, False)
    payload["tools"] = _openai_tools()
    for _ in range(MAX_TOOL_STEPS):
        data = await _post_json(llm.client, llm.name, llm._url, payload)
        _add(usage, data.get("prompt_eval_count"), data.get("eval_count"))
        msg = data.get("message") or {}
        if not msg.get("tool_calls"):
            return msg.get("content", ""), data.get("done_reason"), data.get("model", llm.model_for(req))
        payload["messages"].append(msg)
        for c in msg["tool_calls"]:
            fn = c.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            out = run_tool(fn.get("name", ""), args)
            calls.append(ToolCall(name=fn.get("name", ""), arguments=args, result=out))
            payload["messages"].append({"role": "tool", "content": out, "tool_name": fn.get("name", "")})
    raise ProviderError(llm.name, f"the model kept calling tools after {MAX_TOOL_STEPS} steps", 502)


_ADAPTERS = {"anthropic": _anthropic, "openai": _openai, "ollama": _ollama, "groq": _openai}


async def chat_with_tools(llm: LLM, req: ChatRequest) -> tuple[ChatResponse, list[ToolCall]]:
    llm.ensure_configured()
    calls: list[ToolCall] = []
    usage = Usage()
    content, finish, model = await _ADAPTERS[llm.name](llm, req, calls, usage)
    return ChatResponse(provider=llm.name, model=model, content=content, finish_reason=finish, usage=usage), calls
