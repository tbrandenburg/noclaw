"""
Codex session — runs an OpenAI Codex CLI session.

Third execution mode. Spawns `codex exec --json` as a subprocess and
parses JSONL events from stdout. Requires `codex` CLI installed globally
(npm install -g @openai/codex) and authenticated via `~/.codex/auth.json`
(run `codex` interactively once to complete OAuth).

Note: If AGENTS.md already exists in the workspace, the system_prompt
argument is silently ignored (existing AGENTS.md is preserved unchanged).
"""

import asyncio
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Optional

from .session import Task, SessionResult, SessionStatus
from . import registry
from .registry import ActiveSession

logger = logging.getLogger(__name__)


async def run_codex_session(
    agent_id: str,
    task: Task,
    workspace: Path,
    model: str,
    system_prompt: str = "",
    timeout: int = 0,
) -> SessionResult:
    """
    Run a single Codex CLI agent session.

    Args:
        agent_id: Identifier for this agent
        task: The task to execute
        workspace: Working directory for the agent
        model: Codex model ID to use (e.g. "gpt-5.3")
        system_prompt: Written to AGENTS.md in workspace if set and AGENTS.md absent
        timeout: Max seconds for the session (0 = unlimited)

    Returns:
        SessionResult with the agent's output
    """
    if not shutil.which("codex"):
        return SessionResult(
            agent_id=agent_id,
            status=SessionStatus.ERROR,
            error="codex CLI not found. Install with: npm install -g @openai/codex",
        )

    start_time = time.time()
    progress_dir = workspace / ".progress"
    progress_dir.mkdir(parents=True, exist_ok=True)
    progress_file = progress_dir / f"{agent_id}.log"
    progress_file.write_text("")

    agents_md = workspace / "AGENTS.md"
    wrote_agents_md = False
    if system_prompt and not agents_md.exists():
        agents_md.write_text(system_prompt)
        wrote_agents_md = True

    try:
        # Build command
        if task.resume_session_id:
            cmd = [
                "codex",
                "exec",
                "resume",
                task.resume_session_id,
                "--json",
                "--dangerously-bypass-approvals-and-sandbox",
                "--skip-git-repo-check",
                "--model",
                model,
            ]
            if task.prompt:
                cmd.append(task.prompt)
        else:
            cmd = [
                "codex",
                "exec",
                "--json",
                "--dangerously-bypass-approvals-and-sandbox",
                "--skip-git-repo-check",
                "--model",
                model,
                task.prompt,
            ]

        logger.info(f"[{agent_id}] Starting codex session, model={model}")

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(workspace.resolve()),
        )

        session = ActiveSession(
            agent_id=agent_id,
            started_at=start_time,
            model=model,
            prompt_preview=task.prompt[:80] if task.prompt else "",
            workspace=str(workspace),
            pid=proc.pid,
        )
        registry.register(session)

        session_id: Optional[str] = None
        response_text = ""
        tokens_used: Optional[int] = None

        async def _read_stdout() -> None:
            nonlocal session_id, response_text, tokens_used
            async for raw_line in proc.stdout:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                event_type = event.get("type", "")
                if event_type == "thread.started":
                    session_id = event.get("thread_id")
                    logger.info(f"[{agent_id}] thread_id={session_id}")
                elif event_type == "item.completed":
                    item = event.get("item", {})
                    if item.get("type") == "agent_message":
                        response_text += item.get("text", "")
                elif event_type == "turn.completed":
                    usage = event.get("usage", {})
                    tokens_used = usage.get("input_tokens", 0) + usage.get(
                        "output_tokens", 0
                    )

        async def _read_stderr() -> None:
            async for raw_line in proc.stderr:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line:
                    with progress_file.open("a") as pf:
                        pf.write(line + "\n")

        coro = asyncio.gather(_read_stdout(), _read_stderr())

        if timeout > 0:
            try:
                await asyncio.wait_for(coro, timeout=timeout)
            except asyncio.TimeoutError:
                proc.terminate()
                await proc.wait()
                elapsed = time.time() - start_time
                return SessionResult(
                    agent_id=agent_id,
                    status=SessionStatus.TIMEOUT,
                    error=f"Session timed out after {timeout}s",
                    duration_seconds=elapsed,
                )
        else:
            await coro

        await proc.wait()
        elapsed = time.time() - start_time

        if proc.returncode != 0 and not response_text:
            try:
                progress_lines = progress_file.read_text().strip().splitlines()
                error_detail = (
                    progress_lines[-1]
                    if progress_lines
                    else f"exit code {proc.returncode}"
                )
            except OSError:
                error_detail = f"exit code {proc.returncode}"
            return SessionResult(
                agent_id=agent_id,
                status=SessionStatus.ERROR,
                error=f"codex exited with {proc.returncode}: {error_detail}",
                duration_seconds=elapsed,
            )

        return SessionResult(
            agent_id=agent_id,
            status=SessionStatus.COMPLETED,
            response=response_text,
            session_id=session_id,
            model_used=model,
            tokens_used=tokens_used,
            duration_seconds=elapsed,
        )

    except Exception as exc:
        elapsed = time.time() - start_time
        logger.error(f"[{agent_id}] Session error: {exc}", exc_info=True)
        return SessionResult(
            agent_id=agent_id,
            status=SessionStatus.ERROR,
            error=str(exc),
            duration_seconds=elapsed,
        )
    finally:
        registry.unregister(agent_id)
        if progress_file.exists():
            progress_file.unlink(missing_ok=True)
        if wrote_agents_md and agents_md.exists():
            agents_md.unlink(missing_ok=True)
