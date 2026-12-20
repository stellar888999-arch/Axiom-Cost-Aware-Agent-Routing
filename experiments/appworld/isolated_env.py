"""Private AppWorld state and a loopback API process for one run."""

import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from appworld import update_root
from appworld.apps.lib.models.db import get_db_home_path, get_direct_cached_sqlite3_connection
from appworld.requester import Requester


SERVER_CODE = """
import socket
from pathlib import Path
import uvicorn

with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    Path("api-port").write_text(str(listener.getsockname()[1]), encoding="utf-8")
    server = uvicorn.Server(uvicorn.Config("appworld.serve._apis:app", log_level="info"))
    server.run(sockets=[listener])
"""


def wait_for_api(process, port_file, log_path):
    opener = build_opener(ProxyHandler({}))
    deadline = monotonic() + 40
    while monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"AppWorld API exited with {process.returncode}; see {log_path}")
        if port_file.exists():
            port = port_file.read_text(encoding="utf-8").strip()
            if port:
                url = f"http://127.0.0.1:{port}"
                try:
                    with opener.open(f"{url}/docs", timeout=1):
                        return url
                except (URLError, TimeoutError):
                    pass
        sleep(0.1)
    raise TimeoutError(f"AppWorld API was not ready; see {log_path}")


@contextmanager
def isolated_appworld(dataset_root, task_id, artifacts):
    artifacts.mkdir()
    log_path = artifacts / "api.log"
    previous_root = os.environ.get("APPWORLD_ROOT", str(dataset_root))
    previous_cache = os.environ.get("APPWORLD_CACHE")
    with TemporaryDirectory(prefix="axiom-appworld-") as directory:
        root = Path(directory)
        source = dataset_root / "data"
        local = root / "data"
        local.mkdir()
        for name in ("api_docs", "base_dbs", "datasets"):
            shutil.copytree(source / name, local / name)
        shutil.copytree(source / "tasks" / task_id, local / "tasks" / task_id,
                        ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(source / "version.txt", local / "version.txt")
        cache = root / "cache"
        installed_tests = Path(previous_cache or Path.home() / ".cache" / "appworld") / "tests"
        if installed_tests.is_dir():
            shutil.copytree(installed_tests, cache / "tests",
                            ignore=shutil.ignore_patterns("__pycache__"))
        server_env = {name: os.environ[name] for name in ("PATH", "LANG", "LC_ALL")
                      if name in os.environ}
        server_env.update(APPWORLD_ROOT=str(root), APPWORLD_CACHE=str(cache), ON_DISK="false")
        # AppWorld memoizes database paths without including the current root.
        get_db_home_path.cache_clear()
        update_root(str(root))
        os.environ["APPWORLD_CACHE"] = str(cache)
        try:
            with log_path.open("w", encoding="utf-8") as log, subprocess.Popen(
                [sys.executable, "-c", SERVER_CODE], cwd=root, env=server_env,
                stdout=log, stderr=subprocess.STDOUT,
            ) as process:
                try:
                    api_url = wait_for_api(process, root / "api-port", log_path)
                    yield api_url, process.pid
                finally:
                    try:
                        Requester.close_all()
                    finally:
                        if process.poll() is None:
                            process.terminate()
                            try:
                                process.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                process.kill()
                                process.wait()
        finally:
            get_db_home_path.cache_clear()
            get_direct_cached_sqlite3_connection.cache_clear()
            update_root(previous_root)
            if previous_cache is None:
                os.environ.pop("APPWORLD_CACHE", None)
            else:
                os.environ["APPWORLD_CACHE"] = previous_cache
            experiments = root / "experiments"
            if experiments.exists():
                shutil.move(str(experiments), artifacts / "experiments")
