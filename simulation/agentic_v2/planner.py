"""Chat Completions for an agent that inspects the robot's observations."""

import time

import httpx

from ..agentic.planner import DeepSeekPlanner, PlannerError


SYSTEM_PROMPT = """You control a simulated dual-arm bottle processing station. Start by inspecting
each observation. STATION shows the orange infeed, central fixture, blue liquid tray and green
recovery bin. CAP / FIXTURE shows the cap and opening head. CARRIER WRIST shows the carrier fingers.
The numeric observation contains only robot poses (meters, quaternions xyzw), finger positions,
press travel and the step budget. Compare camera images across turns to infer progress. The workflow
is to load the fixture, open a capped bottle, take it out with the side grip, empty it into the blue
tray, and place the empty bottle upright inside the green bin. If the bottle is already uncapped,
skip opening. When a lift fails, withdraw and retry the press/lift if the cap is still present.

Use exactly one tool per turn. Briefly describe visible evidence for your action. On the initial
view, begin with the policy if the capped bottle is upright at its usual position on the infeed.
Choose a chunk size up to 450 steps; multiples of eight such as 248 or 352 align with the policy's
action chunks. Continue using the policy
when motion is progressing normally. A newly loaded, capped bottle aligned under the opening head
is a normal intermediate view; let the policy continue if successive images show progress.
If the workpiece and arms show little progress across chunks, diagnose visually and choose a
recovery motion. If a chunk leaves the bottle at the infeed while the fingers are nearby but
clearly empty, use the load motion before spending more budget on another pickup attempt.
Check the bottle base in STATION; a bottle close to the wrist camera can still be resting on the
infeed. Allow roughly 1100 steps for the recovery sequence if the fixture is still empty.
The cap is a separate yellow-gold disc. An uncapped neck is dark brown and its rim looks flat
in the simulation. If there is no gold disc on the neck in CAP / FIXTURE, use the side grasp
directly once the bottle is in the fixture. A loose gold disc on the table is a removed cap.
Tool return codes describe execution; inspect the next images to check the outcome. Preserve time
for remaining operations. Once the bottle has visibly been poured and is upright in the carrier's
grasp, choose place_in_bin for a controlled release. If pouring is uncertain and the bottle is
held clear of the fixture, drain it before attempting placement. To verify placement, look for the bottle base inside the green rim in
STATION and the open fingers separated from it. A nearby bottle can fill the wrist view even
after release, so use the station view to locate its base. Finish when the empty bottle is stably
inside the bin with the gripper clear, or when recovery is no longer possible. Infer workpiece
positions and completed milestones from the camera images.
"""

TOOL_DESCRIPTIONS = {
    "run_dp_policy": "Run the visual DP macro for 50–450 control steps, default 250, then inspect the new view.",
    "load_bottle_to_fixture": "Pick up or retain the bottle and put it into the center fixture.",
    "uncap_bottle": "Withdraw from the cap, press and lift once, then clear the fixture.",
    "side_grasp_bottle": "Grasp the body of the open bottle in the fixture and lift it.",
    "drain_bottle": "Pour the held bottle over the blue liquid tray and return upright.",
    "place_in_bin": "Bring the held, emptied bottle upright and place it in the green recovery bin.",
    "park_arms": "Raise and move both arms to their parked positions, keeping any grasp.",
    "finish_episode": "End the current episode after inspecting the latest images.",
}

TOOLS = [
    dict(type="function", function=dict(
        name=name, description=description, parameters=dict(
            type="object", additionalProperties=False,
            properties={"steps": {"type": "integer", "minimum": 50, "maximum": 450, "default": 250}}
            if name == "run_dp_policy" else {},
        ),
    ))
    for name, description in TOOL_DESCRIPTIONS.items()
]


class VisionPlanner(DeepSeekPlanner):
    def plan(self, messages, stats):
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
                    if response.is_success:
                        return self.parse_response(response, stats)
                    reason = f"Tongji AGI HTTP {response.status_code}"
                    if response.status_code != 429 and response.status_code < 500:
                        raise PlannerError(reason)
                except httpx.HTTPError:
                    reason = "Tongji AGI connection or timeout error"
                if attempt < 2:
                    time.sleep(2 ** attempt)
            raise PlannerError(reason)
        finally:
            stats["api_elapsed_s"] += time.monotonic() - start
