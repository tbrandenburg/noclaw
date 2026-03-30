"""Tests for the Codex CLI execution mode (codex_session.py)."""

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from server.agent.codex_session import run_codex_session
from server.agent.session import Task, SessionStatus


def _make_async_iter(lines):
    """Create an object that can be used with 'async for' over the given byte lines."""

    class AsyncIterator:
        def __init__(self, items):
            self._items = iter(items)

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self._items)
            except StopIteration:
                raise StopAsyncIteration

    return AsyncIterator(lines)


def _make_jsonl_bytes(events):
    """Encode a list of event dicts as JSONL byte lines."""
    return [json.dumps(e).encode() + b"\n" for e in events]


def _make_mock_proc(stdout_lines=None, stderr_lines=None, returncode=0, pid=12345):
    """Build a mock asyncio subprocess with configurable stdout/stderr."""
    mock_proc = MagicMock()
    mock_proc.pid = pid
    mock_proc.returncode = returncode
    mock_proc.stdout = _make_async_iter(stdout_lines or [])
    mock_proc.stderr = _make_async_iter(stderr_lines or [])
    mock_proc.wait = AsyncMock(return_value=returncode)
    mock_proc.terminate = MagicMock()
    return mock_proc


class TestCodexSessionBinaryCheck:
    async def test_returns_error_when_codex_not_installed(self, tmp_path):
        task = Task(prompt="hello", execution_mode="codex")
        with patch("shutil.which", return_value=None):
            result = await run_codex_session("agent-1", task, tmp_path, "gpt-5.3")
        assert result.status == SessionStatus.ERROR
        assert "codex CLI not found" in result.error


class TestCodexSessionOutputParsing:
    async def test_parses_thread_id_and_response(self, tmp_path):
        events = [
            {"type": "thread.started", "thread_id": "abc-123"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {"id": "i1", "type": "agent_message", "text": "Hello world"},
            },
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 10,
                    "cached_input_tokens": 0,
                    "output_tokens": 5,
                },
            },
        ]
        mock_proc = _make_mock_proc(stdout_lines=_make_jsonl_bytes(events))

        task = Task(prompt="test prompt", execution_mode="codex")
        with (
            patch("shutil.which", return_value="/usr/bin/codex"),
            patch("asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("server.agent.codex_session.registry"),
        ):
            result = await run_codex_session("agent-1", task, tmp_path, "gpt-5.3")

        assert result.status == SessionStatus.COMPLETED
        assert result.response == "Hello world"
        assert result.session_id == "abc-123"
        assert result.tokens_used == 15

    async def test_concatenates_multiple_agent_messages(self, tmp_path):
        events = [
            {"type": "thread.started", "thread_id": "xyz-456"},
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "Part 1. "},
            },
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "Part 2."},
            },
            {
                "type": "turn.completed",
                "usage": {"input_tokens": 5, "output_tokens": 3},
            },
        ]
        mock_proc = _make_mock_proc(stdout_lines=_make_jsonl_bytes(events))

        task = Task(prompt="multi part", execution_mode="codex")
        with (
            patch("shutil.which", return_value="/usr/bin/codex"),
            patch("asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("server.agent.codex_session.registry"),
        ):
            result = await run_codex_session("agent-1", task, tmp_path, "gpt-5.3")

        assert result.response == "Part 1. Part 2."

    async def test_ignores_non_agent_message_items(self, tmp_path):
        events = [
            {"type": "thread.started", "thread_id": "t1"},
            {
                "type": "item.completed",
                "item": {"type": "command_execution", "text": "should be ignored"},
            },
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "real answer"},
            },
            {
                "type": "turn.completed",
                "usage": {"input_tokens": 3, "output_tokens": 2},
            },
        ]
        mock_proc = _make_mock_proc(stdout_lines=_make_jsonl_bytes(events))

        task = Task(prompt="test", execution_mode="codex")
        with (
            patch("shutil.which", return_value="/usr/bin/codex"),
            patch("asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("server.agent.codex_session.registry"),
        ):
            result = await run_codex_session("agent-1", task, tmp_path, "gpt-5.3")

        assert result.response == "real answer"

    async def test_returns_error_on_nonzero_exit_with_no_response(self, tmp_path):
        mock_proc = _make_mock_proc(
            stdout_lines=[],
            stderr_lines=[b"auth failed\n"],
            returncode=1,
        )

        task = Task(prompt="test", execution_mode="codex")
        with (
            patch("shutil.which", return_value="/usr/bin/codex"),
            patch("asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("server.agent.codex_session.registry"),
        ):
            result = await run_codex_session("agent-1", task, tmp_path, "gpt-5.3")

        assert result.status == SessionStatus.ERROR
        assert "auth failed" in result.error or "1" in result.error

    async def test_completed_with_nonzero_exit_if_response_present(self, tmp_path):
        """A non-zero exit code is tolerated when a response was captured."""
        events = [
            {"type": "thread.started", "thread_id": "t2"},
            {
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "done"},
            },
            {
                "type": "turn.completed",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        ]
        mock_proc = _make_mock_proc(
            stdout_lines=_make_jsonl_bytes(events), returncode=1
        )

        task = Task(prompt="test", execution_mode="codex")
        with (
            patch("shutil.which", return_value="/usr/bin/codex"),
            patch("asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("server.agent.codex_session.registry"),
        ):
            result = await run_codex_session("agent-1", task, tmp_path, "gpt-5.3")

        assert result.status == SessionStatus.COMPLETED
        assert result.response == "done"

    async def test_skips_malformed_json_lines(self, tmp_path):
        stdout_lines = [
            b"not-json\n",
            json.dumps({"type": "thread.started", "thread_id": "t3"}).encode() + b"\n",
            b"also not json\n",
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": "ok"},
                }
            ).encode()
            + b"\n",
            json.dumps(
                {
                    "type": "turn.completed",
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                }
            ).encode()
            + b"\n",
        ]
        mock_proc = _make_mock_proc(stdout_lines=stdout_lines)

        task = Task(prompt="test", execution_mode="codex")
        with (
            patch("shutil.which", return_value="/usr/bin/codex"),
            patch("asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("server.agent.codex_session.registry"),
        ):
            result = await run_codex_session("agent-1", task, tmp_path, "gpt-5.3")

        assert result.status == SessionStatus.COMPLETED
        assert result.response == "ok"


class TestCodexSessionAgentsMd:
    async def test_writes_agents_md_when_system_prompt_provided_and_absent(
        self, tmp_path
    ):
        agents_md = tmp_path / "AGENTS.md"
        assert not agents_md.exists()

        mock_proc = _make_mock_proc()

        task = Task(prompt="test", execution_mode="codex")
        with (
            patch("shutil.which", return_value="/usr/bin/codex"),
            patch("asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("server.agent.codex_session.registry"),
        ):
            await run_codex_session(
                "agent-1", task, tmp_path, "gpt-5.3", system_prompt="Be helpful."
            )

        # AGENTS.md must be cleaned up in finally block
        assert not agents_md.exists()

    async def test_does_not_overwrite_existing_agents_md(self, tmp_path):
        agents_md = tmp_path / "AGENTS.md"
        agents_md.write_text("existing content")

        mock_proc = _make_mock_proc()

        task = Task(prompt="test", execution_mode="codex")
        with (
            patch("shutil.which", return_value="/usr/bin/codex"),
            patch("asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("server.agent.codex_session.registry"),
        ):
            await run_codex_session(
                "agent-1", task, tmp_path, "gpt-5.3", system_prompt="Override me."
            )

        # Existing AGENTS.md must be preserved unchanged
        assert agents_md.read_text() == "existing content"

    async def test_no_agents_md_written_when_system_prompt_empty(self, tmp_path):
        mock_proc = _make_mock_proc()

        task = Task(prompt="test", execution_mode="codex")
        with (
            patch("shutil.which", return_value="/usr/bin/codex"),
            patch("asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("server.agent.codex_session.registry"),
        ):
            await run_codex_session(
                "agent-1", task, tmp_path, "gpt-5.3", system_prompt=""
            )

        assert not (tmp_path / "AGENTS.md").exists()


class TestCodexSessionProgressFile:
    async def test_stderr_lines_written_to_progress_file(self, tmp_path):
        """Stderr output must be captured to the progress file during the run."""
        stderr_lines = [b"Initializing...\n", b"Running tool...\n"]
        # Use returncode=1 with no response to expose the progress lines in the error
        mock_proc = _make_mock_proc(stderr_lines=stderr_lines, returncode=1)

        task = Task(prompt="test", execution_mode="codex")
        with (
            patch("shutil.which", return_value="/usr/bin/codex"),
            patch("asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("server.agent.codex_session.registry"),
        ):
            result = await run_codex_session("agent-1", task, tmp_path, "gpt-5.3")

        # The last stderr line should appear in the error message
        assert result.status == SessionStatus.ERROR
        assert "Running tool..." in result.error

    async def test_progress_file_cleaned_up_after_session(self, tmp_path):
        mock_proc = _make_mock_proc()

        task = Task(prompt="test", execution_mode="codex")
        with (
            patch("shutil.which", return_value="/usr/bin/codex"),
            patch("asyncio.create_subprocess_exec", return_value=mock_proc),
            patch("server.agent.codex_session.registry"),
        ):
            await run_codex_session("agent-1", task, tmp_path, "gpt-5.3")

        progress_file = tmp_path / ".progress" / "agent-1.log"
        assert not progress_file.exists()


class TestCodexSessionResumeCommand:
    async def test_resume_builds_resume_subcommand(self, tmp_path):
        """When resume_session_id is set, cmd must start with 'codex exec resume'."""
        captured_cmd = []

        async def fake_subprocess(*cmd, **kwargs):
            captured_cmd.extend(cmd)
            return _make_mock_proc()

        task = Task(
            prompt="follow up", execution_mode="codex", resume_session_id="sess-abc"
        )
        with (
            patch("shutil.which", return_value="/usr/bin/codex"),
            patch("asyncio.create_subprocess_exec", side_effect=fake_subprocess),
            patch("server.agent.codex_session.registry"),
        ):
            await run_codex_session("agent-1", task, tmp_path, "gpt-5.3")

        assert captured_cmd[:4] == ["codex", "exec", "resume", "sess-abc"]
        assert "follow up" in captured_cmd

    async def test_new_session_builds_exec_command(self, tmp_path):
        """Without resume_session_id, cmd must start with 'codex exec'."""
        captured_cmd = []

        async def fake_subprocess(*cmd, **kwargs):
            captured_cmd.extend(cmd)
            return _make_mock_proc()

        task = Task(prompt="hello world", execution_mode="codex")
        with (
            patch("shutil.which", return_value="/usr/bin/codex"),
            patch("asyncio.create_subprocess_exec", side_effect=fake_subprocess),
            patch("server.agent.codex_session.registry"),
        ):
            await run_codex_session("agent-1", task, tmp_path, "gpt-5.3")

        assert captured_cmd[:2] == ["codex", "exec"]
        assert "resume" not in captured_cmd
        assert "hello world" in captured_cmd
