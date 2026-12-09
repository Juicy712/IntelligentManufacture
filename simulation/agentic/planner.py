"""Tongji AGI tool-call transport and a deterministic offline planner."""

import json
import os
from pathlib import Path
import time
import tomllib

import httpx


DEFAULT_API_BASE = "https://agi.tongji.edu.cn/v1"
DEFAULT_MODEL = "DeepSeek-V4.1-Flash"
KEY_CONFIG = Path(__file__).resolve().parents[2] / "tongji.local.toml"
SYSTEM_PROMPT = """You supervise a dual-arm simulated bottling recovery station.
Arm 0 handles the bottle, arm 1 opens the cap. A visual policy has paused.
Use one registered tool per turn. Diagnose from the current sensor summary and the
last tool result. A locked fixture is required for opening. An incoming bottle may
already be open. Retrieve the open bottle from the fixture, collect >=95% of the
original liquid in the blue pool, and place the bottle stably in the green bin.
If a lift fails, inspect the result and retry opening after clearance. If liquid
remains after an interrupted pour, drain again. If a partially full bottle was
released in the bin, retrieve it before draining. Prefer recovery primitives after
a visual policy stall to avoid repeating the same failure. Resume the visual policy
only when the current state supports it. Observe the remaining step budget.
Use finish_episode only when the episode is complete or no safe recovery is possible.
Give a short diagnosis in content when calling a tool.
"""

TOOL_DESCRIPTIONS = {
    "get_station_state": "Read current bottle, arm, fixture, cap, liquid and budget sensors.",
    "load_bottle_to_fixture": "Pick up or retain the bottle and seat it in the fixture.",
    "uncap_bottle": "Attempt one press-lift cycle and withdraw the opener. Skip if already open.",
    "side_grasp_bottle": "Side grasp the opened bottle and lift it out of the fixture.",
    "drain_bottle": "Pour once into the blue pool, then return upright. Reports remaining liquid.",
    "place_in_bin": "Place the held bottle in the green bin after at least 95% liquid recovery.",
    "recover_bottle_from_bin": "Retrieve a released bottle with residual liquid from the green bin.",
    "run_dp_policy": "Resume visual DP for at most max_steps; the watchdog remains active.",
    "finish_episode": "Stop the episode. The simulator determines the outcome.",
}

TOOLS = [
    dict(type="function", function=dict(
        name=name, description=description, parameters=dict(
            type="object", additionalProperties=False,
            properties={"max_steps": {"type": "integer", "minimum": 1, "maximum": 1150}}
            if name == "run_dp_policy" else {},
        ),
    ))
    for name, description in TOOL_DESCRIPTIONS.items()
]


def planner_stats():
    return dict(llm_calls=0, api_requests=0, prompt_tokens=0, completion_tokens=0, total_tokens=0,
                api_elapsed_s=0.0)


class PlannerError(RuntimeError):
    """Report a transport or protocol error without exposing request details."""


def load_api_key():
    try:
        with KEY_CONFIG.open("rb") as stream:
            local_key = tomllib.load(stream).get("TONGJI_API_KEY", "")
    except FileNotFoundError:
        local_key = ""
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        raise PlannerError(f"Cannot read {KEY_CONFIG.name} as TOML") from None
    if not isinstance(local_key, str):
        raise PlannerError(f"TONGJI_API_KEY must be quoted in {KEY_CONFIG.name}")
    key = local_key.strip() or os.environ.get("TONGJI_API_KEY", "").strip()
    if not key:
        raise PlannerError(f"Fill in TONGJI_API_KEY in {KEY_CONFIG.name} or set it in the environment")
    return key


class DeepSeekPlanner:
    def __init__(self, api_base=DEFAULT_API_BASE, model=DEFAULT_MODEL, transport=None):
        key = load_api_key()
        self.key = key
        self.endpoint = api_base.rstrip("/")
        if not self.endpoint.endswith("/chat/completions"):
            self.endpoint += "/chat/completions"
        self.model = model
        self.client = httpx.Client(
            headers={"Authorization": f"Bearer {key}"}, timeout=httpx.Timeout(45.0, connect=10.0),
            transport=transport,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.client.close()

    def plan(self, messages, state, stats):
        stats["llm_calls"] += 1
        start = time.monotonic()
        try:
            for attempt in range(3):
                stats["api_requests"] += 1
                try:
                    response = self.client.post(self.endpoint, json=dict(
                        model=self.model, messages=messages, tools=TOOLS, tool_choice="auto",
                        temperature=0.0, max_tokens=2048, stream=False,
                    ))
                    status = response.status_code
                    if response.is_success:
                        return self.parse_response(response, stats)
                    if status != 429 and status < 500:
                        raise PlannerError(f"Tongji AGI HTTP {status}")
                    reason = f"Tongji AGI HTTP {status}"
                except httpx.HTTPError:
                    reason = "Tongji AGI connection or timeout error"
                if attempt < 2:
                    time.sleep(2 ** attempt)
            raise PlannerError(reason)
        finally:
            stats["api_elapsed_s"] += time.monotonic() - start

    def parse_response(self, response, stats):
        try:
            payload = response.json()
            usage = payload.get("usage") or {}
            for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
                stats[field] += int(usage.get(field, 0))
            message = payload["choices"][0]["message"]
            calls = message.get("tool_calls") or []
            content = message.get("content")
            # Keep the original tool-call structure for the next turn.
            result = {"role": "assistant", "content": content}
            if calls:
                result["tool_calls"] = calls
            return json.loads(json.dumps(result).replace(self.key, "[redacted]"))
        except (ValueError, TypeError, AttributeError, IndexError, KeyError):
            raise PlannerError("Invalid Tongji AGI response") from None


class MockPlanner:
    """Select recovery tools from sensors alone, without API calls."""

    def plan(self, messages, state, stats):
        if state["process_success"]:
            name = "finish_episode"
        elif not state["fixture_loaded"]:
            name = "load_bottle_to_fixture"
        elif not state["opened"] or state["cap_held"]:
            name = "uncap_bottle"
        elif state["fixture_locked"]:
            name = "side_grasp_bottle"
        elif state["arm0_holding_bottle"]:
            name = "drain_bottle" if state["liquid_collected"] < 0.95 else "place_in_bin"
        elif state["liquid_collected"] < 0.95:
            name = "recover_bottle_from_bin"
        elif state["in_trash"]:
            name = "place_in_bin"
        else:
            name = "finish_episode"
        return dict(role="assistant", content=None, tool_calls=[
            dict(id=f"mock-{len(messages)}", type="function",
                 function=dict(name=name, arguments="{}")),
        ])
