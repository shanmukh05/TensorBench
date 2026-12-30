"""Run candidate Python with a clean environment and bounded output."""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from harness.evaluators.structured import parse_object


def _isolate(root: Path, runtime: set[Path] | None = None) -> list[str]:
    runtime = runtime or {Path(sys.base_prefix).resolve(), Path(sys.prefix).resolve()}
    if sys.platform == "darwin":
        paths = " ".join(f"(subpath {json.dumps(str(p))})" for p in runtime)
        profile = f"""(version 1)
(deny default)
(allow process-exec {paths})
(allow sysctl-read file-read-metadata)
(allow file-read* (literal "/") (subpath "/System") (subpath "/usr/lib") (subpath "/usr/share")
    (subpath "/private/var/db/timezone") (literal "/dev/urandom") {paths})
(allow file-read* file-write* (subpath {json.dumps(str(root))}) (literal "/dev/null"))
"""
        return ["/usr/bin/sandbox-exec", "-p", profile]
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        args = ["bwrap", "--unshare-all", "--die-with-parent", "--proc", "/proc", "--dev", "/dev"]
        for p in sorted(runtime | {Path("/usr"), Path("/lib"), Path("/lib64")}):
            if p.exists():
                args.extend(["--ro-bind", str(p), str(p)])
        return [*args, "--bind", str(root), str(root), "--chdir", str(root)]
    raise RuntimeError("Code execution requires macOS sandbox-exec or Linux bubblewrap")


def run_python(args: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess:
    root = cwd.resolve()
    # Set limits in the child, without a preexec_fn in the threaded harness.
    bootstrap = """
import resource, runpy, sys, os
resource.setrlimit(resource.RLIMIT_FSIZE, (1048576, 1048576))
resource.setrlimit(resource.RLIMIT_CPU, (int(sys.argv[1]), int(sys.argv[1])))
sys.path.insert(0, os.getcwd())
sys.argv = sys.argv[2:]
if sys.argv[0] == '-m':
    sys.argv.pop(0)
    runpy.run_module(sys.argv[0], run_name='__main__', alter_sys=True)
else:
    runpy.run_path(sys.argv[0], run_name='__main__')
"""
    cmd = [*_isolate(root), sys.executable, "-I", "-B", "-c", bootstrap, str(timeout), *args]
    env = {"HOME": str(root), "TMPDIR": str(root), "PATH": os.defpath,
           "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "LC_ALL": "C"}
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, cwd=root, env=env, stdin=subprocess.DEVNULL,
                                stdout=out, stderr=err, start_new_session=True)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
        out.seek(0)
        err.seek(0)
        stdout = out.read(1048576).decode("utf-8", "replace")
        stderr = err.read(1048576).decode("utf-8", "replace")
    if stderr.startswith(("sandbox-exec:", "bwrap:", "dyld[")):
        raise RuntimeError(f"Python isolation failed: {stderr[:300]}")
    return subprocess.CompletedProcess(args, proc.returncode, stdout, stderr)


def read_report(stdout: str, total: int) -> dict:
    """Reject malformed or incomplete candidate-process score reports."""
    try:
        report = parse_object(stdout.strip().splitlines()[-1])
        if (type(report.get("total")) is int and report["total"] == total
                and type(report.get("passed")) is int and 0 <= report["passed"] <= total
                and isinstance(report.get("failures"), list)
                and bool(report["failures"]) == (report["passed"] < total)):
            return report
    except (ValueError, RecursionError, IndexError):
        pass
    return {"passed": 0, "total": total, "failures": ["Invalid or incomplete verifier report"]}


def run_node(script: Path, source: str, timeout: int) -> subprocess.CompletedProcess:
    """Run generated JS with read access to Node and the locked runtime only."""
    binary = shutil.which("node")
    if not binary:
        raise RuntimeError("Node.js is required")
    node = Path(binary).resolve()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        runtime = {script.parent.resolve(), node}
        command = [*_isolate(root, runtime), str(node), "--max-old-space-size=256", str(script)]
        return subprocess.run(command, cwd=root, env={"HOME": str(root), "TMPDIR": str(root),
                              "PATH": os.defpath, "LC_ALL": "C"}, input=source, text=True,
                              capture_output=True, timeout=timeout)
