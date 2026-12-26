"""NI Multisim simulation backend powered by ``multisim-mcp`` over MCP stdio."""

from __future__ import annotations

import collections
import contextlib
import importlib.util
import json
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from ..raw_reader import LogData, parse_ltspice_log, read_raw_file
from ..schema import CaseConfig
from .base import BackendError, SimulationOutput, SpiceBackend, read_text_auto_encoding

_MCP_PROTOCOL_VERSION = "2024-11-05"
_DOT_ANALYSIS_RE = re.compile(r"^\.(ac|tran|dc|noise|op)\b(.*)$", re.IGNORECASE)
_END_RE = re.compile(r"^\.end(?:\s|$)", re.IGNORECASE)
_UNSUPPORTED_LTSPICE_DIRECTIVE_RE = re.compile(r"^\.(?:meas|measure|step)\b", re.IGNORECASE)


class MultisimClientProtocol(Protocol):
    """Minimal client contract required by :class:`MultisimBackend`."""

    def run_spice(
        self,
        case_name: str,
        netlist: str,
        analysis_cmd: str,
        *,
        output_raw: str | Path | None = None,
        output_log: str | Path | None = None,
        timeout: float = 120.0,
    ) -> dict[str, Any]: ...

    def close(self) -> None: ...


def _split_command(raw: str | Sequence[str]) -> list[str]:
    if isinstance(raw, str):
        return shlex.split(raw, posix=(os.name != "nt"))
    return [str(part) for part in raw]


def find_multisim_mcp_command(override: str | Sequence[str] | None = None) -> list[str] | None:
    """Resolve the command used to launch ``multisim-mcp`` in stdio server mode."""
    if override is not None:
        parts = _split_command(override)
        return parts if parts else None

    env_cmd = os.environ.get("MULTISIM_MCP_CMD")
    if env_cmd and env_cmd.strip():
        parts = _split_command(env_cmd.strip())
        if parts:
            return parts

    if importlib.util.find_spec("multisim_mcp") is not None:
        return [sys.executable, "-m", "multisim_mcp", "serve"]

    exe = shutil.which("multisim-mcp")
    if exe:
        return [exe, "serve"]

    return None


def extract_multisim_netlist_and_command(
    netlist_text: str,
    *,
    explicit_cmd: str | None = None,
    analysis_hint: str | None = None,
) -> tuple[str, str]:
    """Prepare a clean SPICE netlist and single-line Nutmeg analysis command for Multisim XSPICE.

    If ``explicit_cmd`` is provided, it is normalized (any leading ``.`` stripped) and used
    directly; otherwise the first ``.ac`` / ``.tran`` / ``.dc`` / ``.noise`` / ``.op`` directive
    in ``netlist_text`` is extracted as the interactive Nutmeg analysis command and removed from
    the body so XSPICE executes it cleanly via ``DoCommandLine``.
    """
    lines = [ln.rstrip() for ln in netlist_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    extracted_cmd: str | None = None
    body_lines: list[str] = []
    has_end = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            body_lines.append("")
            continue
        if stripped.startswith("*"):
            body_lines.append(line)
            continue
        if _UNSUPPORTED_LTSPICE_DIRECTIVE_RE.match(stripped):
            raise BackendError(
                f"Multisim XSPICE backend does not support directive {stripped!r}; "
                "use LTspice/ngspice for .step/.meas netlists or supply a single-corner netlist."
            )
        m = _DOT_ANALYSIS_RE.match(stripped)
        if m:
            if extracted_cmd is None:
                extracted_cmd = f"{m.group(1).lower()}{m.group(2)}".strip()
            continue
        if _END_RE.match(stripped):
            has_end = True
        body_lines.append(line)

    if not has_end:
        body_lines.append(".end")

    cmd = explicit_cmd.strip() if explicit_cmd and explicit_cmd.strip() else extracted_cmd
    if not cmd:
        hint = f" (case analysis={analysis_hint!r})" if analysis_hint else ""
        raise BackendError(
            f"No SPICE analysis directive (.ac/.tran/.dc/.noise/.op) found in netlist{hint}. "
            "Add one to the netlist or set params.analysis_cmd in bench.yaml."
        )
    if cmd.startswith("."):
        cmd = cmd[1:].strip()

    clean_netlist = "\n".join(body_lines).strip() + "\n"
    return clean_netlist, cmd


class _StdioMultisimMcpClient:
    """Zero-dependency MCP JSON-RPC 2.0 stdio client for ``multisim-mcp``."""

    def __init__(
        self,
        command: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: float = 180.0,
    ) -> None:
        self.command = list(command)
        self.env = {**os.environ, **(env or {})}
        self.timeout = float(timeout)
        self._proc: subprocess.Popen[str] | None = None
        self._resp_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._stderr_lines: collections.deque[str] = collections.deque(maxlen=200)
        self._req_id = 0

    def _drain_stdout(self, proc: subprocess.Popen[str], q: queue.Queue[tuple[str, Any]]) -> None:
        assert proc.stdout is not None
        try:
            for raw_line in proc.stdout:
                line = raw_line.lstrip("\ufeff").strip()
                if not line:
                    continue
                try:
                    q.put(("msg", json.loads(line)))
                except json.JSONDecodeError:
                    continue
        except (OSError, ValueError):
            pass
        finally:
            q.put(("eof", None))

    def _drain_stderr(self, proc: subprocess.Popen[str], buf: collections.deque[str]) -> None:
        assert proc.stderr is not None
        try:
            for raw_line in proc.stderr:
                buf.append(raw_line.rstrip())
        except (OSError, ValueError):
            pass

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self.close()
        self._resp_queue = queue.Queue()
        self._stderr_lines = collections.deque(maxlen=200)
        try:
            self._proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=self.env,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            raise BackendError(
                f"Failed to launch multisim-mcp server ({self.command!r}): {exc}"
            ) from exc

        threading.Thread(
            target=self._drain_stdout,
            args=(self._proc, self._resp_queue),
            daemon=True,
        ).start()
        threading.Thread(
            target=self._drain_stderr,
            args=(self._proc, self._stderr_lines),
            daemon=True,
        ).start()

        try:
            self._request(
                "initialize",
                {
                    "protocolVersion": _MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "analog-spec-bench", "version": "0.1.0"},
                },
                timeout=30.0,
            )
            self._notify("notifications/initialized", {})
        except Exception:
            self.close()
            raise

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise BackendError("multisim-mcp stdio process is not running.")
        self._proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": method, "params": params}, ensure_ascii=False, allow_nan=False)
            + "\n"
        )
        self._proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any], timeout: float) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None:
            raise BackendError("multisim-mcp stdio process is not running.")
        self._req_id += 1
        req_id = self._req_id
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        try:
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
            self._proc.stdin.flush()
        except OSError as exc:
            raise BackendError(f"Failed to send MCP request {method!r}: {exc}") from exc

        deadline = time.monotonic() + float(timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                err_tail = "\n".join(self._stderr_lines)
                raise BackendError(
                    f"multisim-mcp timed out after {timeout:.1f}s waiting for {method!r}.\nstderr:\n{err_tail}"
                )
            try:
                kind, item = self._resp_queue.get(timeout=remaining)
            except queue.Empty as exc:
                err_tail = "\n".join(self._stderr_lines)
                raise BackendError(
                    f"multisim-mcp timed out after {timeout:.1f}s waiting for {method!r}.\nstderr:\n{err_tail}"
                ) from exc

            if kind == "eof":
                err_tail = "\n".join(self._stderr_lines)
                raise BackendError(
                    f"multisim-mcp exited unexpectedly while handling {method!r}.\nstderr:\n{err_tail}"
                )
            if isinstance(item, dict) and item.get("id") == req_id:
                if "error" in item:
                    raise BackendError(f"multisim-mcp JSON-RPC error ({method}): {item['error']}")
                return item["result"]

    def run_spice(
        self,
        case_name: str,
        netlist: str,
        analysis_cmd: str,
        *,
        output_raw: str | Path | None = None,
        output_log: str | Path | None = None,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        self._ensure_started()
        args: dict[str, Any] = {
            "case_name": case_name,
            "netlist": netlist,
            "analysis_cmd": analysis_cmd,
            "timeout": float(timeout),
        }
        if output_raw is not None:
            args["output_raw"] = str(output_raw)
        if output_log is not None:
            args["output_log"] = str(output_log)

        res = self._request(
            "tools/call",
            {"name": "multisim_run_spice", "arguments": args},
            timeout=max(self.timeout, float(timeout) + 45.0),
        )
        text_parts = [c.get("text", "") for c in res.get("content", []) if c.get("type") == "text"]
        combined = "\n".join(text_parts)
        if res.get("isError"):
            raise BackendError(f"multisim_run_spice failed on {case_name!r}: {combined}")
        try:
            return json.loads(combined)
        except json.JSONDecodeError as exc:
            raise BackendError(f"Invalid JSON payload from multisim_run_spice: {combined[:500]}") from exc

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            proc.wait(timeout=10.0)
        except (OSError, subprocess.SubprocessError):
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                proc.terminate()
                proc.wait(timeout=3.0)
            if proc.poll() is None:
                with contextlib.suppress(OSError, subprocess.SubprocessError):
                    proc.kill()
                    proc.wait(timeout=2.0)
        for stream in (proc.stdout, proc.stderr):
            with contextlib.suppress(OSError):
                if stream is not None and not stream.closed:
                    stream.close()


class MultisimBackend(SpiceBackend):
    """Executes SPICE netlists in NI Multisim via ``multisim-mcp`` over MCP stdio."""

    name = "multisim"

    def __init__(
        self,
        command: str | Sequence[str] | None = None,
        *,
        workdir: str | Path | None = None,
        timeout: float = 120.0,
        client: MultisimClientProtocol | None = None,
    ) -> None:
        self._explicit_cmd = command
        self._workdir = str(workdir) if workdir is not None else None
        self.timeout = float(timeout)
        self._injected_client = client
        self._owned_client: _StdioMultisimMcpClient | None = None

    def _get_client(self) -> MultisimClientProtocol:
        if self._injected_client is not None:
            return self._injected_client
        if self._owned_client is None:
            cmd = find_multisim_mcp_command(self._explicit_cmd)
            if not cmd:
                raise BackendError(
                    "multisim-mcp not found. Install it (`pip install multisim-mcp` or "
                    "`git clone https://github.com/deklen258/multisim-mcp && pip install -e .`) "
                    "or set MULTISIM_MCP_CMD / settings.multisim_mcp_cmd."
                )
            extra_env: dict[str, str] = {}
            if self._workdir:
                extra_env["MULTISIM_MCP_WORKDIR"] = self._workdir
            self._owned_client = _StdioMultisimMcpClient(
                cmd,
                env=extra_env,
                timeout=max(180.0, self.timeout + 45.0),
            )
        return self._owned_client

    def run_case(self, case: CaseConfig) -> SimulationOutput:
        if case.netlist is None:
            raise BackendError(f"Case {case.id!r} has no netlist path.")
        if not case.netlist.is_file():
            raise BackendError(f"Netlist not found for case {case.id!r}: {case.netlist}")

        raw_path = case.netlist.with_suffix(".raw")
        log_path = case.netlist.with_suffix(".log")

        for stale in (raw_path, log_path):
            with contextlib.suppress(OSError):
                if stale.is_file():
                    stale.unlink()

        netlist_text = read_text_auto_encoding(case.netlist)
        explicit_cmd = case.params.get("analysis_cmd")
        if explicit_cmd is not None and not isinstance(explicit_cmd, str):
            raise BackendError(f"Case {case.id!r}: params.analysis_cmd must be a string.")
        clean_netlist, analysis_cmd = extract_multisim_netlist_and_command(
            netlist_text,
            explicit_cmd=explicit_cmd,
            analysis_hint=case.analysis,
        )

        client = self._get_client()
        t0 = time.perf_counter()
        try:
            payload = client.run_spice(
                case_name=case.id,
                netlist=clean_netlist,
                analysis_cmd=analysis_cmd,
                output_raw=raw_path,
                output_log=log_path,
                timeout=self.timeout,
            )
        except BackendError:
            raise
        except Exception as exc:
            raise BackendError(f"multisim-mcp failed on case {case.id!r}: {exc}") from exc
        elapsed = time.perf_counter() - t0

        actual_raw = Path(payload["raw_path"]) if payload.get("raw_path") else raw_path
        actual_log = Path(payload["log_path"]) if payload.get("log_path") else log_path

        log_text = read_text_auto_encoding(actual_log) if actual_log.is_file() else str(payload.get("log_excerpt") or "")
        log_data = parse_ltspice_log(log_text) if log_text else LogData()

        if not actual_raw.is_file() and case.analysis != "meas_log":
            raise BackendError(
                f"multisim-mcp produced no .raw waveform file for case {case.id!r}: {actual_raw}"
            )
        raw_data = read_raw_file(actual_raw) if actual_raw.is_file() else None

        return SimulationOutput(
            raw=raw_data,
            log=log_data,
            log_text=log_text,
            elapsed_seconds=elapsed,
            raw_path=actual_raw if actual_raw.is_file() else None,
            log_path=actual_log if actual_log.is_file() else None,
            backend_name=self.name,
        )

    def close(self) -> None:
        if self._owned_client is not None:
            client = self._owned_client
            self._owned_client = None
            client.close()
