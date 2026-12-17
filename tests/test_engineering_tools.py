"""Tests for safe engineering tools: list_files, read_file, search_code, run_python, run_tests, git_diff."""

from pathlib import Path
import pytest

from ai_software_engineering_agent.agent_state import AgentState
from ai_software_engineering_agent.engineering_tools import (
    EngineeringToolContext,
    create_engineering_tool_registry,
    create_git_diff_handler,
    create_list_files_handler,
    create_read_file_handler,
    create_run_python_handler,
    create_run_tests_handler,
    create_search_code_handler,
)


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    """Create a sample repository directory with mock source files."""
    repo = tmp_path / "test_repo"
    repo.mkdir()

    src = repo / "src"
    src.mkdir()
    (src / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "def multiply(a: int, b: int) -> int:\n"
        "    return a * b\n",
        encoding="utf-8",
    )

    tests = repo / "tests"
    tests.mkdir()
    (tests / "test_calc.py").write_text(
        "from src.calc import add, multiply\n"
        "\n"
        "def test_add():\n"
        "    assert add(2, 3) == 5\n"
        "\n"
        "def test_multiply():\n"
        "    assert multiply(3, 4) == 12\n",
        encoding="utf-8",
    )

    # Ignored directory
    cache = repo / "__pycache__"
    cache.mkdir()
    (cache / "calc.cpython-311.pyc").write_bytes(b"\x00\x01\x02")

    return repo


@pytest.mark.asyncio
async def test_list_files_finds_files_and_ignores_caches(sample_repo: Path):
    context = EngineeringToolContext(repo_root=sample_repo)
    handler = create_list_files_handler(context)
    state = AgentState(task="test")

    res = await handler({"recursive": True}, state)
    assert "src/calc.py" in res
    assert "tests/test_calc.py" in res
    assert "__pycache__" not in res
    assert ".pyc" not in res


@pytest.mark.asyncio
async def test_list_files_rejects_path_traversal(sample_repo: Path):
    context = EngineeringToolContext(repo_root=sample_repo)
    handler = create_list_files_handler(context)
    state = AgentState(task="test")

    res = await handler({"path": "../outside"}, state)
    assert "Security Error" in res


@pytest.mark.asyncio
async def test_read_file_slices_lines_with_numbering(sample_repo: Path):
    context = EngineeringToolContext(repo_root=sample_repo)
    handler = create_read_file_handler(context)
    state = AgentState(task="test")

    # Read entire file
    res = await handler({"file_path": "src/calc.py"}, state)
    assert "def add" in res
    assert "1: def add" in res
    assert "4: def multiply" in res

    # Read line slice
    slice_res = await handler({"file_path": "src/calc.py", "start_line": 4, "end_line": 5}, state)
    assert "4: def multiply" in slice_res
    assert "1: def add" not in slice_res


@pytest.mark.asyncio
async def test_read_file_rejects_path_traversal_and_nonexistent(sample_repo: Path):
    context = EngineeringToolContext(repo_root=sample_repo)
    handler = create_read_file_handler(context)
    state = AgentState(task="test")

    res_traversal = await handler({"file_path": "../../secret.txt"}, state)
    assert "Security Error" in res_traversal

    res_missing = await handler({"file_path": "src/nonexistent.py"}, state)
    assert "Error: File 'src/nonexistent.py' does not exist." in res_missing


@pytest.mark.asyncio
async def test_search_code_finds_literal_and_regex(sample_repo: Path):
    context = EngineeringToolContext(repo_root=sample_repo)
    handler = create_search_code_handler(context)
    state = AgentState(task="test")

    # Literal search
    res = await handler({"pattern": "multiply"}, state)
    assert "src/calc.py:4:" in res
    assert "tests/test_calc.py:6:" in res

    # Regex search
    res_regex = await handler({"pattern": r"def\s+add", "is_regex": True}, state)
    assert "src/calc.py:1:" in res_regex

    # Path pattern filter
    res_filtered = await handler({"pattern": "def", "path_pattern": "tests/*.py"}, state)
    assert "tests/test_calc.py" in res_filtered
    assert "src/calc.py" not in res_filtered


@pytest.mark.asyncio
async def test_run_python_executes_code_and_captures_output(sample_repo: Path):
    context = EngineeringToolContext(repo_root=sample_repo)
    handler = create_run_python_handler(context)
    state = AgentState(task="test")

    # Test importing from repo root
    code = "from src.calc import add\nprint(f'SUM={add(10, 20)}')"
    res = await handler({"code": code}, state)
    assert "Exit Code: 0" in res
    assert "SUM=30" in res


@pytest.mark.asyncio
async def test_run_python_captures_errors_and_handles_timeout(sample_repo: Path):
    context = EngineeringToolContext(repo_root=sample_repo)
    handler = create_run_python_handler(context)
    state = AgentState(task="test")

    # Syntax error
    res_err = await handler({"code": "def invalid syntax"}, state)
    assert "Exit Code: 1" in res_err or "SyntaxError" in res_err

    # Timeout
    slow_code = "import time\ntime.sleep(2.0)"
    res_timeout = await handler({"code": slow_code, "timeout_seconds": 0.2}, state)
    assert "Execution Timeout Error" in res_timeout


@pytest.mark.asyncio
async def test_run_tests_runs_pytest_on_repository(sample_repo: Path):
    context = EngineeringToolContext(repo_root=sample_repo)
    handler = create_run_tests_handler(context)
    state = AgentState(task="test")

    res = await handler({"test_target": "tests/test_calc.py"}, state)
    assert "Pytest Run:" in res
    assert "passed" in res.lower()

    # Unauthorized argument rejected
    res_unauth = await handler({"extra_args": ["--override-ini=foo=bar"]}, state)
    assert "Security Error:" in res_unauth


@pytest.mark.asyncio
async def test_git_diff_handles_non_git_repo_cleanly(sample_repo: Path):
    context = EngineeringToolContext(repo_root=sample_repo)
    handler = create_git_diff_handler(context)
    state = AgentState(task="test")

    res = await handler({}, state)
    assert "is not a git repository" in res


def test_create_engineering_tool_registry_registers_all_six_tools(sample_repo: Path):
    context = EngineeringToolContext(repo_root=sample_repo)
    registry = create_engineering_tool_registry(context)

    tool_names = set(registry.list_names())
    expected = {"list_files", "read_file", "search_code", "run_python", "run_tests", "git_diff", "final_answer"}
    assert expected.issubset(tool_names)


def _docker_available() -> bool:
    import shutil
    import subprocess

    if not shutil.which("docker"):
        return False
    try:
        res = subprocess.run(
            ["docker", "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        return res.returncode == 0
    except OSError:
        return False


def test_build_docker_python_command_flags(sample_repo: Path):
    from ai_software_engineering_agent.safety import build_docker_python_command

    cmd = build_docker_python_command(
        code="print(1)",
        repo_root=sample_repo,
        container_name="test-sandbox-1",
    )
    joined = " ".join(cmd)
    assert "--network none" in joined
    assert "--read-only" in joined
    assert "--memory 256m" in joined
    assert "--cpus 0.5" in joined
    assert "--pids-limit 64" in joined
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges" in joined
    assert "--tmpfs /tmp:rw,noexec,nosuid,size=64m" in joined
    assert f"{sample_repo.resolve()}:/workspace:ro" in cmd


@pytest.mark.asyncio
async def test_run_python_docker_mode_kills_on_timeout_and_fails_closed(
    sample_repo: Path, monkeypatch: pytest.MonkeyPatch
):
    import asyncio
    from unittest.mock import AsyncMock

    recorded_cmds: list[tuple[str, ...]] = []

    class FakeTimeoutProcess:
        returncode = None

        async def communicate(self):
            await asyncio.sleep(5)
            return b"", b""

        def kill(self):
            self.returncode = -9

        async def wait(self):
            return -9

    class FakeCleanupProcess:
        returncode = 0

        async def wait(self):
            return 0

    async def fake_exec(*args, **kwargs):
        recorded_cmds.append(args)
        if args[:2] == ("docker", "run"):
            return FakeTimeoutProcess()
        return FakeCleanupProcess()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    context = EngineeringToolContext(repo_root=sample_repo, sandbox_mode="docker")
    handler = create_run_python_handler(context)
    res = await handler({"code": "while True: pass", "timeout_seconds": 0.05}, AgentState(task="test"))

    assert "Execution Timeout Error" in res
    assert recorded_cmds[0][:2] == ("docker", "run")
    assert "--network" in recorded_cmds[0] and "none" in recorded_cmds[0]
    assert any(cmd[:2] == ("docker", "kill") for cmd in recorded_cmds)
    assert any(cmd[:2] == ("docker", "rm") for cmd in recorded_cmds)

    # Fail closed if docker CLI is unavailable (never fall back to unsandboxed subprocess)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(side_effect=FileNotFoundError("no docker")))
    err_res = await handler({"code": "print('hi')"}, AgentState(task="test"))
    assert "Sandbox Error: Docker is required" in err_res


@pytest.mark.skipif(not _docker_available(), reason="Docker daemon not available")
@pytest.mark.asyncio
async def test_docker_sandbox_blocks_network_access(sample_repo: Path):
    context = EngineeringToolContext(repo_root=sample_repo, sandbox_mode="docker")
    handler = create_run_python_handler(context)
    code = (
        "import socket\n"
        "s = socket.socket()\n"
        "s.settimeout(2)\n"
        "s.connect(('1.1.1.1', 80))\n"
    )
    res = await handler({"code": code, "timeout_seconds": 10.0}, AgentState(task="net"))
    assert "Exit Code: 0" not in res


@pytest.mark.skipif(not _docker_available(), reason="Docker daemon not available")
@pytest.mark.asyncio
async def test_docker_sandbox_blocks_repo_writes_but_allows_tmp(sample_repo: Path):
    context = EngineeringToolContext(repo_root=sample_repo, sandbox_mode="docker")
    handler = create_run_python_handler(context)
    code = (
        "with open('/tmp/ok.txt', 'w') as f:\n"
        "    f.write('ok')\n"
        "try:\n"
        "    with open('/workspace/pwned.txt', 'w') as f:\n"
        "        f.write('bad')\n"
        "    print('WROTE_REPO')\n"
        "except OSError as e:\n"
        "    print('BLOCKED_REPO_WRITE', e.errno)\n"
    )
    res = await handler({"code": code, "timeout_seconds": 10.0}, AgentState(task="ro"))
    assert "BLOCKED_REPO_WRITE" in res
    assert "WROTE_REPO" not in res
    assert not (sample_repo / "pwned.txt").exists()


@pytest.mark.skipif(not _docker_available(), reason="Docker daemon not available")
@pytest.mark.asyncio
async def test_docker_sandbox_contains_fork_bomb(sample_repo: Path):
    context = EngineeringToolContext(repo_root=sample_repo, sandbox_mode="docker", sandbox_pids_limit=64)
    handler = create_run_python_handler(context)
    code = (
        "import os\n"
        "pids = []\n"
        "try:\n"
        "    for _ in range(200):\n"
        "        pid = os.fork()\n"
        "        if pid == 0:\n"
        "            import time; time.sleep(1); os._exit(0)\n"
        "        pids.append(pid)\n"
        "except OSError as e:\n"
        "    print('FORK_CONTAINED', e.errno)\n"
    )
    res = await handler({"code": code, "timeout_seconds": 10.0}, AgentState(task="fork"))
    assert "FORK_CONTAINED" in res or "Execution Timeout Error" in res


@pytest.mark.skipif(not _docker_available(), reason="Docker daemon not available")
@pytest.mark.asyncio
async def test_docker_sandbox_kills_memory_bomb(sample_repo: Path):
    context = EngineeringToolContext(repo_root=sample_repo, sandbox_mode="docker", sandbox_memory_limit="256m")
    handler = create_run_python_handler(context)
    code = "data = bytearray(512 * 1024 * 1024)\nprint('ALLOCATED')\n"
    res = await handler({"code": code, "timeout_seconds": 15.0}, AgentState(task="mem"))
    assert "ALLOCATED" not in res
    assert "Exit Code: 0" not in res


@pytest.mark.skipif(not _docker_available(), reason="Docker daemon not available")
@pytest.mark.asyncio
async def test_docker_sandbox_times_out_long_loop(sample_repo: Path):
    context = EngineeringToolContext(repo_root=sample_repo, sandbox_mode="docker")
    handler = create_run_python_handler(context)
    res = await handler({"code": "while True:\n    pass\n", "timeout_seconds": 1.5}, AgentState(task="loop"))
    assert "Execution Timeout Error" in res
