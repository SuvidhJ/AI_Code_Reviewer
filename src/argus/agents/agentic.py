"""Agentic investigation loop (ADR-0008).

Instead of native function calling — which free-tier and local providers
support inconsistently — agents investigate through the structured output they
already produce: any response may carry ``requests`` (read_file / grep /
search_code / list_files). The loop executes them and re-asks with the results
appended, up to a hard round budget, so it runs identically on Gemini's free
tier, Ollama, GitHub Models, and the deterministic fake.

Cost profile is free-tier native: a response with no requests costs exactly one
call (same as non-agentic); each investigation round adds one.
"""

from __future__ import annotations

from dataclasses import replace

from ..llm.base import BaseLLMClient
from ..schemas.llm import LLMRequest, LLMResponse
from ..schemas.review import LLMUsage
from .toolbox import ReviewToolbox

TOOLS_SECTION = """## Investigation tools (optional)
If — and only if — you cannot judge confidently from the context above, fill `requests`
with up to {max_requests} read-only lookups; results are appended and you answer again
({rounds} round(s) available). Tools:
- read_file — {{"tool": "read_file", "path": "pkg/mod.py", "start_line": 1, "end_line": 120}}
- grep — {{"tool": "grep", "pattern": "def validate"}}  (Python regex, whole repo)
- search_code — {{"tool": "search_code", "query": "where are orders validated"}}
- list_files — {{"tool": "list_files", "path": "pkg"}}
Typical use: read a called function's definition, or grep for who validates a value,
before deciding whether an issue is real. Leave `requests` EMPTY once you can answer —
every round costs a model call."""


def render_tools_section(max_rounds: int, max_requests: int) -> str:
    return TOOLS_SECTION.format(max_requests=max_requests, rounds=max_rounds)


def run_investigation(
    client: BaseLLMClient,
    request: LLMRequest,
    toolbox: ReviewToolbox | None,
    max_rounds: int = 2,
    max_requests_per_round: int = 4,
) -> tuple[LLMResponse, LLMUsage]:
    """Drive the request→investigate→re-ask loop; returns (final response, total usage).

    With ``toolbox=None`` (agentic mode off) this is exactly one structured call
    and any ``requests`` in the output are ignored.
    """
    usage = LLMUsage()
    user = request.user
    response: LLMResponse
    for round_no in range(max_rounds + 1):
        response = client.complete_structured(replace(request, user=user))
        usage = usage.add(response.usage)
        tool_requests = list(getattr(response.parsed, "requests", None) or [])
        if toolbox is None or not tool_requests or round_no >= max_rounds:
            break
        results = toolbox.run_all(tool_requests[:max_requests_per_round])
        remaining = max_rounds - round_no - 1
        user = (
            f"{user}\n\n## Investigation results (round {round_no + 1})\n{results}\n\n"
            f"Answer using this context ({remaining} investigation round(s) left)."
        )
    return response, usage
