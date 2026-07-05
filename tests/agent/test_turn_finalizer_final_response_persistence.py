from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent.turn_finalizer import finalize_turn


class FakeAgent:
    def __init__(self):
        self.max_iterations = 90
        self.iteration_budget = SimpleNamespace(remaining=10, used=1, max_total=90)
        self.quiet_mode = True
        self.model = "test-model"
        self.provider = "test-provider"
        self.base_url = ""
        self.session_id = "sess-test"
        self.context_compressor = SimpleNamespace(last_prompt_tokens=0)
        self.session_input_tokens = 0
        self.session_output_tokens = 0
        self.session_cache_read_tokens = 0
        self.session_cache_write_tokens = 0
        self.session_reasoning_tokens = 0
        self.session_prompt_tokens = 0
        self.session_completion_tokens = 0
        self.session_total_tokens = 0
        self.session_estimated_cost_usd = 0
        self.session_cost_status = "unknown"
        self.session_cost_source = "test"
        self._tool_guardrail_halt_decision = None
        self._interrupt_message = None
        self._response_was_previewed = True
        self._skill_nudge_interval = 0
        self._iters_since_skill = 0
        self.valid_tool_names = []
        self.persisted_messages = None

    def _handle_max_iterations(self, messages, api_call_count):
        raise AssertionError("not expected")

    def _emit_status(self, *_args, **_kwargs):
        pass

    def _safe_print(self, *_args, **_kwargs):
        pass

    def _save_trajectory(self, *_args, **_kwargs):
        pass

    def _cleanup_task_resources(self, *_args, **_kwargs):
        pass

    def _drop_trailing_empty_response_scaffolding(self, messages):
        pass

    def _persist_session(self, messages, conversation_history):
        self.persisted_messages = list(messages)

    def _file_mutation_verifier_enabled(self):
        return False

    def _turn_completion_explainer_enabled(self):
        return False

    def _drain_pending_steer(self):
        return None

    def clear_interrupt(self):
        pass

    def _sync_external_memory_for_turn(self, **_kwargs):
        pass


def test_final_response_closes_tool_tail_before_persistence(monkeypatch):
    """A recovered/previewed final response must be durable in session history.

    Regression for turns where the caller receives a non-empty final_response,
    but the message transcript still ends at a tool result. If persisted that
    way, the next turn reloads a stale/malformed history and can appear to loop
    because the assistant's visible final answer is missing from durable state.
    """
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])
    agent = FakeAgent()
    messages = [
        {"role": "user", "content": "do it"},
        {
            "role": "assistant",
            "content": "I'll check.",
            "tool_calls": [
                {"id": "call-1", "function": {"name": "terminal", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "name": "terminal", "content": "ok"},
    ]

    result = finalize_turn(
        agent,
        final_response="Done.",
        api_call_count=2,
        interrupted=False,
        failed=False,
        messages=messages,
        conversation_history=[],
        effective_task_id="task",
        turn_id="turn",
        user_message="do it",
        original_user_message="do it",
        _should_review_memory=False,
        _turn_exit_reason="fallback_prior_turn_content",
    )

    assert result["messages"][-1] == {"role": "assistant", "content": "Done."}
    assert agent.persisted_messages is not None
    assert agent.persisted_messages[-1] == {"role": "assistant", "content": "Done."}


def test_priority_first_thinking_token_cleaner_runs_before_persistence(monkeypatch):
    """Strip thinking blocks BEFORE _persist_session fires.

    Regression test: strip_thinking_tokens() must be called inside the
    try block at PRIORITY-FIRST hook-chain position 0, before any other
    post-processor (including compression token counting and
     _persist_session). This ensures persisted history is already clean.
    """
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda *_a, **_kw: [])

    # Track call order
    call_order = []

    _original_persist = FakeAgent._persist_session

    def _track_persist(self, msgs, chist):
        call_order.append("_persist_session")
        return _original_persist(self, msgs, chist)

    agent = FakeAgent()
    agent._persist_session = lambda *a, **k: _track_persist(agent, *a, **k)

    mock_strip = MagicMock(return_value=["<thinking>removed</thinking>"])

    messages = [
        {"role": "user", "content": "do it"},
        {
            "role": "assistant",
            "content": "<thinking>I need to think.</thinking>\nI'll check.",
            "tool_calls": [
                {"id": "call-1", "function": {"name": "terminal", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "name": "terminal", "content": "ok"},
    ]

    with patch("agent.thinking_token_cleaner.strip_thinking_tokens", mock_strip):
        result = finalize_turn(
            agent,
            final_response="Done.",
            api_call_count=2,
            interrupted=False,
            failed=False,
            messages=messages,
            conversation_history=[],
            effective_task_id="task",
            turn_id="turn",
            user_message="do it",
            original_user_message="do it",
            _should_review_memory=False,
            _turn_exit_reason="fallback_prior_turn_content",
        )

    # strip_thinking_tokens should have been called on messages
    assert mock_strip.called, "strip_thinking_tokens must be called"
    assert mock_strip.call_args[0][0] is messages, \
        "stripper must see the same messages list"

    # _persist_session must be called (which implies strip ran first)
    assert call_order == ["_persist_session"], \
        f"Expected _persist_session, got {call_order}"
    assert agent.persisted_messages[-1] == \
        {"role": "assistant", "content": "Done."}
