import json
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from scripts.ops.report_token_usage import summarize
from src.utils.tracking.core import calculate_cost_from_per_call_records
from src.utils.tracking.per_call_token_tracker import PerCallTokenTracker


def _reply(*names):
    return AIMessage(
        content="answer",
        response_metadata={"model_name": "test-model"},
        usage_metadata={
            "input_tokens": 100,
            "input_token_details": {"cache_read": 80},
            "output_tokens": 12,
            "total_tokens": 112,
        },
        tool_calls=[
            {"id": f"id-{i}", "name": name, "args": {"s": "private-argument"}}
            for i, name in enumerate(names)
        ],
    )


def _finish(tracker, run_id, reply):
    tracker.on_llm_end(
        LLMResult(generations=[[ChatGeneration(message=reply)]]), run_id=run_id
    )


def test_tool_history_and_parallel_results_are_separate_from_billing():
    tracker = PerCallTokenTracker()
    messages = [HumanMessage(content="private-prompt")]
    replies = [_reply("quotes", "news"), _reply("quotes"), _reply()]
    for index, reply in enumerate(replies):
        run_id = uuid4()
        tracker.on_chat_model_start({}, [messages], run_id=run_id)
        _finish(tracker, run_id, reply)
        messages.append(reply)
        if index == 0:
            messages.extend([
                ToolMessage(content="private-result", tool_call_id="id-0"),
                ToolMessage(content=[
                    {"type": "text", "text": "\u65b0\u95fb"},
                    {"type": "image", "data": "private-image"},
                ], tool_call_id="id-1"),
            ])
        elif index == 1:
            messages.append(ToolMessage(content="abc", name="quotes", tool_call_id="id-0"))
            messages.append(HumanMessage(
                content="runtime reminder", additional_kwargs={"lc_source": "runtime_update"}
            ))

    records = tracker.get_per_call_records()
    priced = calculate_cost_from_per_call_records(records)
    calls = priced["per_call_costs"]
    assert [call["profile"]["stage"] for call in calls] == [
        "prompt_to_tools", "after_tools_to_tools", "after_tools_to_answer",
    ]
    assert "private-" not in json.dumps(priced)
    baseline = calculate_cost_from_per_call_records([
        {k: v for k, v in record.items() if k != "profile"} for record in records
    ])
    assert priced["by_model"] == baseline["by_model"]
    assert priced["total_cost"] == baseline["total_cost"]
    report = summarize([("a", "entry", calls), ("a", "entry", baseline["per_call_costs"][:1])])
    task = report["tasks"]["a"]
    assert task["stages"]["unprofiled"]["calls"] == 1
    assert task["totals"]["profiled_calls"] == 3
    assert task["totals"]["total_tokens"] == 448
    assert report["totals"]["uncached_input_tokens"] == 80
    assert sum(stage["total_tokens"] for stage in task["stages"].values()) == 448
    quotes = task["tools"]["quotes"]
    assert quotes["requested"] == quotes["result_messages"] == 2
    assert quotes["history_messages"] == 1
    assert quotes["history_chars"] == len("private-result")
    assert quotes["result_chars"] == len("private-resultabc")
    news = task["tools"]["news"]
    assert news["result_tokens_est"] == news["history_tokens_est"] == 2
    assert news["nontext_blocks"] == 2


def test_interleaved_runs_and_failed_requests_do_not_mix_profiles():
    tracker = PerCallTokenTracker()
    failed, first, second = uuid4(), uuid4(), uuid4()
    for run, name in [(failed, "discard"), (first, "news"), (second, "prices")]:
        tracker.on_chat_model_start({}, [[
            ToolMessage(content="abc", name=name, tool_call_id="same-id"),
            HumanMessage(content="next turn"),
        ]], run_id=run)
    tracker.on_llm_error(ValueError(), run_id=failed)
    _finish(tracker, second, _reply())
    _finish(tracker, first, _reply())
    profiles = [record["profile"] for record in tracker.get_per_call_records()]
    assert [list(p["tools"]) for p in profiles] == [["prices"], ["news"]]
    assert profiles[0]["stage"] == "prompt_to_answer"
    assert profiles[0]["tools"]["prices"]["history_messages"] == 1
    assert not tracker._run_attribution


@pytest.mark.parametrize("broken", ["profile_input", "finish_profile"])
def test_profiling_failure_preserves_usage(monkeypatch, broken):
    def fail(*args):
        raise RuntimeError("private-error")

    monkeypatch.setattr(f"src.utils.tracking.per_call_token_tracker.{broken}", fail)
    tracker = PerCallTokenTracker()
    run_id = uuid4()
    tracker.on_chat_model_start({}, [[HumanMessage(content="test")]], run_id=run_id)
    _finish(tracker, run_id, _reply("test"))
    record, = tracker.get_per_call_records()
    assert record["usage"]["input_tokens"] == 100
    assert "profile" not in record
