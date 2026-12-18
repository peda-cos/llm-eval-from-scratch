"""Code execution scoring in a subprocess.

The sandbox is an educational isolation layer: a fresh interpreter, a denied
import list, a wall-clock deadline, and an output cap. It is not a security
boundary for untrusted code.
"""

from __future__ import annotations

import json
import math
import os
import selectors
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Final, Literal, Sequence, cast

from eval_runner.tasks import extract_code_block

DEFAULT_TIMEOUT_S: Final[float] = 2.0
MIN_TIMEOUT_S: Final[float] = 0.1
MAX_TIMEOUT_S: Final[float] = 30.0
OUTPUT_CAP_BYTES: Final[int] = 256 * 1024
DETAIL_LIMIT: Final[int] = 400
RESULT_MARKER: Final[str] = "__eval_runner_result__:"

DENIED_IMPORTS: Final[tuple[str, ...]] = (
    "subprocess",
    "socket",
    "requests",
    "urllib",
    "ctypes",
    "shutil",
    "http.client",
    "asyncio.subprocess",
)

ExitCode = Literal["pass", "assertion_fail", "syntax_error", "timeout", "error"]


@dataclass(frozen=True, slots=True)
class ExecResult:
    """Normalized result for one candidate, whatever the failure mode."""

    exit_code: ExitCode
    score: float
    passed: int
    total: int
    detail: str


CHILD_TEMPLATE: Final[str] = r'''
import builtins
import importlib.abc
import json
import os
import sys

DENIED_IMPORTS = __DENIED_IMPORTS__
MARKER = __RESULT_MARKER__
TARGETS = json.loads(__TARGETS_JSON__)
DETAIL_LIMIT = __DETAIL_LIMIT__
_ORIGINAL_STDOUT = sys.stdout


def _short_exception(exc):
    message = str(exc)
    name = type(exc).__name__
    text = f"{name}: {message}" if message else name
    return text[:DETAIL_LIMIT]


def _is_denied(fullname):
    return any(
        fullname == denied or fullname.startswith(denied + ".")
        for denied in DENIED_IMPORTS
    )


class _DeniedFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if _is_denied(fullname):
            raise ImportError(f"denied: {fullname}")
        return None


def _denied_system(*args, **kwargs):
    raise ImportError("denied: os.system")


def _flush_streams():
    for stream in (sys.stdout, sys.stderr, _ORIGINAL_STDOUT):
        try:
            stream.flush()
        except Exception:
            pass


def _emit(status, assertions=None, error=None):
    _flush_streams()
    envelope = {
        "status": status,
        "assertions": [] if assertions is None else assertions,
        "error": error,
    }
    try:
        os.write(1, (MARKER + json.dumps(envelope) + "\n").encode("utf-8"))
    except OSError:
        raise SystemExit(1)
    raise SystemExit(0)


sys.meta_path.insert(0, _DeniedFinder())
os.system = _denied_system

try:
    source = sys.stdin.buffer.read().decode("utf-8")
except BaseException as exc:
    _emit("error", error=_short_exception(exc))

namespace = {"__name__": "__candidate__", "__builtins__": builtins}

try:
    compiled = compile(source, "<candidate>", "exec")
except SyntaxError as exc:
    _emit("syntax_error", error=_short_exception(exc))
except BaseException as exc:
    _emit("error", error=_short_exception(exc))

try:
    exec(compiled, namespace)
except SyntaxError as exc:
    _emit("syntax_error", error=_short_exception(exc))
except BaseException as exc:
    _emit("error", error=_short_exception(exc))

outcomes = []
for index, assertion in enumerate(TARGETS):
    try:
        exec(compile(assertion, f"<assertion {index}>", "exec"), namespace)
    except BaseException as exc:
        outcomes.append({"passed": False, "detail": _short_exception(exc)})
    else:
        outcomes.append({"passed": True, "detail": ""})

_emit("ok", assertions=outcomes)
'''


_CHILD_PREFIX, _, _CHILD_SUFFIX = (
    CHILD_TEMPLATE.replace("__DENIED_IMPORTS__", repr(list(DENIED_IMPORTS)))
    .replace("__RESULT_MARKER__", repr(RESULT_MARKER))
    .replace("__DETAIL_LIMIT__", repr(DETAIL_LIMIT))
    .partition("__TARGETS_JSON__")
)


def extract_code(text: str) -> str:
    """Return the first fenced block, matching the task post-process rule."""
    return extract_code_block(text)


def _validate_assertions(assertions: Sequence[str]) -> list[str]:
    if isinstance(assertions, str):
        raise ValueError("assertions must be a non-empty sequence of non-empty strings")
    normalized = list(assertions)
    if not normalized or any(
        not isinstance(assertion, str) or not assertion.strip() for assertion in normalized
    ):
        raise ValueError("assertions must be a non-empty sequence of non-empty strings")
    return normalized


def _render_child_source(assertions: Sequence[str]) -> str:
    return (
        _CHILD_PREFIX
        + repr(json.dumps(list(assertions)))
        + _CHILD_SUFFIX
    )


def _clamp_timeout(timeout_s: float) -> float:
    try:
        requested = float(timeout_s)
    except (TypeError, ValueError) as exc:
        raise ValueError("timeout_s must be a finite number") from exc
    if not math.isfinite(requested):
        raise ValueError("timeout_s must be a finite number")
    return min(MAX_TIMEOUT_S, max(MIN_TIMEOUT_S, requested))


def _failed_exec_result(exit_code: ExitCode, total: int, detail: str) -> ExecResult:
    return ExecResult(
        exit_code=exit_code,
        score=0.0,
        passed=0,
        total=total,
        detail=detail[:DETAIL_LIMIT],
    )


def _kill_process(proc: subprocess.Popen[bytes], pgid: int) -> None:
    if os.name == "posix":
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    if proc.poll() is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass


def _parse_envelope(output: str) -> dict[str, object] | None:
    decoder = json.JSONDecoder()
    search_end = len(output)
    while True:
        marker_index = output.rfind(RESULT_MARKER, 0, search_end)
        if marker_index < 0:
            return None
        start = marker_index + len(RESULT_MARKER)
        try:
            payload, _ = decoder.raw_decode(output, start)
        except json.JSONDecodeError:
            search_end = marker_index
            continue
        if isinstance(payload, dict):
            return cast(dict[str, object], payload)
        search_end = marker_index


def _result_from_envelope(payload: dict[str, object], assertions: Sequence[str]) -> ExecResult:
    total = len(assertions)
    status = payload.get("status")
    error = payload.get("error")
    if status not in ("ok", "syntax_error", "error"):
        return _failed_exec_result("error", total, "malformed result envelope")
    if error is not None and not isinstance(error, str):
        return _failed_exec_result("error", total, "malformed result envelope")

    if status == "syntax_error":
        detail = error if isinstance(error, str) and error else "syntax error"
        return _failed_exec_result("syntax_error", total, detail)
    if status == "error":
        detail = error if isinstance(error, str) and error else "candidate error"
        return _failed_exec_result("error", total, detail)

    raw_assertions = payload.get("assertions")
    if not isinstance(raw_assertions, list) or len(raw_assertions) != total:
        return _failed_exec_result("error", total, "malformed result envelope")

    passed = 0
    failures = 0
    for item in raw_assertions:
        if not isinstance(item, dict):
            return _failed_exec_result("error", total, "malformed result envelope")
        item_passed = item.get("passed")
        item_detail = item.get("detail")
        if not isinstance(item_passed, bool) or not isinstance(item_detail, str):
            return _failed_exec_result("error", total, "malformed result envelope")
        if item_passed:
            passed += 1
        else:
            failures += 1

    if passed == total:
        return ExecResult(
            exit_code="pass",
            score=1.0,
            passed=passed,
            total=total,
            detail="",
        )
    return ExecResult(
        exit_code="assertion_fail",
        score=passed / total,
        passed=passed,
        total=total,
        detail=f"{failures} of {total} assertion(s) failed",
    )


def _write_candidate_source(
    proc: subprocess.Popen[bytes], payload: bytes
) -> str | None:
    assert proc.stdin is not None
    try:
        data = payload
        while data:
            written = proc.stdin.write(data)
            if not written:
                break
            data = data[written:]
    except BrokenPipeError:
        pass
    except OSError as exc:
        return f"could not send candidate: {exc}"
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
    return None


def _collect_process_output(
    proc: subprocess.Popen[bytes],
    selector: selectors.BaseSelector,
    deadline: float,
    timeout_s: float,
    total: int,
) -> tuple[bytes, ExecResult | None]:
    assert proc.stdout is not None
    selector.register(proc.stdout, selectors.EVENT_READ)
    chunks: list[bytes] = []
    size = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return b"", _kill_for_timeout(proc, proc.pid, timeout_s, total)
        if not selector.select(remaining):
            continue
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            break
        size += len(chunk)
        if size > OUTPUT_CAP_BYTES:
            _kill_process(proc, proc.pid)
            return b"", _failed_exec_result("error", total, "output overflow")
        chunks.append(chunk)
    return b"".join(chunks), None


def _kill_for_timeout(
    proc: subprocess.Popen[bytes], pgid: int, timeout_s: float, total: int
) -> ExecResult:
    _kill_process(proc, pgid)
    return _failed_exec_result(
        "timeout", total, f"timeout after {timeout_s:.1f}s"
    )


def _result_from_runner_exit(
    returncode: int, output: bytes, assertions: Sequence[str]
) -> ExecResult:
    total = len(assertions)
    text = output.decode("utf-8", errors="replace")
    if returncode != 0:
        tail = text[-300:].strip()
        detail = f"runner exited with status {returncode}"
        if tail:
            detail = f"{detail}: {tail}"
        return _failed_exec_result("error", total, detail)

    payload = _parse_envelope(text)
    if payload is None:
        if RESULT_MARKER not in text:
            return _failed_exec_result("error", total, "missing result envelope")
        return _failed_exec_result("error", total, "malformed result envelope")
    return _result_from_envelope(payload, assertions)


def _execute_candidate(
    code: str,
    normalized_assertions: Sequence[str],
    timeout_s: float,
) -> ExecResult:
    total = len(normalized_assertions)
    timeout = _clamp_timeout(timeout_s)
    child = _render_child_source(normalized_assertions)
    try:
        payload_bytes = code.encode("utf-8")
    except UnicodeEncodeError as exc:
        return _failed_exec_result(
            "error", total, f"candidate code is not UTF-8 encodable: {exc}"
        )

    try:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", child],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            start_new_session=os.name == "posix",
        )
    except OSError as exc:
        return _failed_exec_result("error", total, f"could not run candidate: {exc}")
    assert proc.stdin is not None
    assert proc.stdout is not None
    pgid = proc.pid
    deadline = time.monotonic() + timeout
    selector = selectors.DefaultSelector()
    completed = False

    try:
        send_error = _write_candidate_source(proc, payload_bytes)
        if send_error is not None:
            return _failed_exec_result("error", total, send_error)

        output, failure = _collect_process_output(
            proc, selector, deadline, timeout, total
        )
        if failure is not None:
            return failure

        wait_remaining = deadline - time.monotonic()
        try:
            proc.wait(timeout=max(wait_remaining, 0.01))
        except subprocess.TimeoutExpired:
            return _kill_for_timeout(proc, pgid, timeout, total)
        completed = True

        assert proc.returncode is not None
        return _result_from_runner_exit(
            proc.returncode, output, normalized_assertions
        )
    finally:
        selector.close()
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        if not completed:
            _kill_process(proc, pgid)


def run_candidate(
    code: str,
    assertions: Sequence[str],
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> ExecResult:
    """Execute candidate code in a fresh interpreter and score its assertions."""
    normalized = _validate_assertions(assertions)
    return _execute_candidate(code, normalized, timeout_s)


def score_code(
    code: str,
    assertions: Sequence[str],
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> ExecResult:
    """Score already-extracted code, rejecting an empty prediction."""
    normalized = _validate_assertions(assertions)
    if not code.strip():
        return _failed_exec_result(
            "error", len(normalized), "no code block found"
        )
    return _execute_candidate(code, normalized, timeout_s)


def score_code_exec(
    generation: str,
    assertions: Sequence[str],
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> ExecResult:
    """Extract the first fenced block and score it against the assertions."""
    normalized = _validate_assertions(assertions)
    code = extract_code(generation)
    if not code.strip():
        return _failed_exec_result("error", len(normalized), "no code block found")
    return _execute_candidate(code, normalized, timeout_s)
