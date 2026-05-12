"""Sandbox client. Use from the master process.

Spaces-backed implementation: each sandbox is a private (or public) Docker
Space on the Hub, exposed at `<owner>-<name>.hf.space`. Replaces the previous
Jobs + Cloudflare tunnel design.
"""

import atexit
import base64
import io
import secrets
import subprocess
import time
import uuid

import httpx
from huggingface_hub import (
    HfApi,
    SpaceStage,
    get_token,
    whoami,
)
from huggingface_hub.utils import send_telemetry

_active: set["Sandbox"] = set()


@atexit.register
def _terminate_all_active():
    for sb in list(_active):
        try:
            sb.terminate(_reason="atexit")
        except Exception:
            pass


def _telemetry(topic: str, data: dict) -> None:
    from hf_sandbox import __version__
    try:
        send_telemetry(
            topic=f"hf-sandbox/{topic}",
            library_name="hf-sandbox",
            library_version=__version__,
            user_agent=data,
        )
    except Exception:
        pass


# Server source bundled at install time, copied into the Space repo verbatim.
from pathlib import Path
_SERVER_SRC = (Path(__file__).parent / "server.py").read_text()

_FASTAPI_VERSION = "0.115.0"
_UVICORN_VERSION = "0.30.6"
_APP_PORT = 7860  # Spaces default

_README_TEMPLATE = """---
title: hf-sandbox
emoji: 🧪
colorFrom: gray
colorTo: gray
sdk: docker
app_port: {port}
pinned: false
short_description: Ephemeral hf-sandbox RPC server.
---

Ephemeral sandbox spawned by [hf-sandbox](https://github.com/huggingface/hf-sandbox).
This Space is auto-deleted when the client disconnects.
"""

_DOCKERFILE_TEMPLATE = """FROM {base_image}
RUN pip install --no-cache-dir 'fastapi=={fastapi}' 'uvicorn=={uvicorn}'
COPY server.py /server.py
ENV PORT={port}
EXPOSE {port}
CMD ["python", "-u", "/server.py"]
"""


def _make_url(host: str) -> str:
    # `host` from space_info() is the full https URL already.
    return host.rstrip("/")


class Sandbox:
    def __init__(self, repo_id: str, url: str, token: str, hf_token: str | None):
        self.repo_id = repo_id
        self.url = url
        headers = {"Authorization": f"Bearer {token}"}
        if hf_token:
            # Required to reach a private Space via *.hf.space.
            headers["X-HF-Authorization"] = f"Bearer {hf_token}"
        self._http = httpx.Client(headers=headers)
        self._session_id = uuid.uuid4().hex
        self._started_at = time.time()
        self._terminated = False

    @classmethod
    def create(
        cls,
        image: str,
        flavor: str = "cpu-basic",
        timeout: str = "1h",  # accepted for back-compat; mapped to sleep_time
        forward_hf_token: bool = False,
        private: bool = False,
        namespace: str | None = None,
    ):
        """Spawn a sandbox backed by a Docker Space.

        Args:
            image: Base Docker image (must include python + pip).
            flavor: Space hardware flavor (e.g. "cpu-basic", "t4-small").
            timeout: Accepted for back-compat. Currently mapped loosely to the
                Space's sleep_time (auto-pause when idle).
            forward_hf_token: If True, exposes the user's HF token to the
                sandbox via the HF_TOKEN env var.
            private: Create the Space as private (recommended). Requires the
                target namespace to have private-space capability.
            namespace: Override the namespace where the Space is created.
                Defaults to the authenticated user's username.
        """
        hf_token = get_token()
        if hf_token is None:
            raise RuntimeError("Not logged in. Run `hf auth login` first.")

        api = HfApi(token=hf_token)
        ns = namespace or whoami(token=hf_token)["name"]
        sandbox_token = secrets.token_urlsafe(32)
        name = f"hf-sandbox-{secrets.token_hex(8)}"
        repo_id = f"{ns}/{name}"

        space_secrets = [{"key": "HF_SANDBOX_TOKEN", "value": sandbox_token}]
        if forward_hf_token:
            space_secrets.append({"key": "HF_TOKEN", "value": hf_token})

        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            private=private,
            space_sdk="docker",
            space_hardware=flavor,
            space_secrets=space_secrets,
            exist_ok=False,
        )

        try:
            readme = _README_TEMPLATE.format(port=_APP_PORT).encode()
            dockerfile = _DOCKERFILE_TEMPLATE.format(
                base_image=image,
                fastapi=_FASTAPI_VERSION,
                uvicorn=_UVICORN_VERSION,
                port=_APP_PORT,
            ).encode()

            api.upload_file(
                path_or_fileobj=io.BytesIO(readme),
                path_in_repo="README.md",
                repo_id=repo_id,
                repo_type="space",
                commit_message="add README",
            )
            api.upload_file(
                path_or_fileobj=io.BytesIO(dockerfile),
                path_in_repo="Dockerfile",
                repo_id=repo_id,
                repo_type="space",
                commit_message="add Dockerfile",
            )
            api.upload_file(
                path_or_fileobj=io.BytesIO(_SERVER_SRC.encode()),
                path_in_repo="server.py",
                repo_id=repo_id,
                repo_type="space",
                commit_message="add server",
            )

            info = api.space_info(repo_id)
            url = _make_url(info.host)
            cls._wait_running(api, repo_id, timeout_s=600)
            sb = cls(repo_id, url, sandbox_token, hf_token if private else None)
            sb._wait_healthy()
        except Exception:
            try:
                api.delete_repo(repo_id, repo_type="space", missing_ok=True)
            except Exception:
                pass
            raise

        _active.add(sb)
        _telemetry("create", {
            "session_id": sb._session_id,
            "flavor": flavor,
            "timeout": timeout,
            "forward_hf_token": forward_hf_token,
            "backend": "spaces",
        })
        return sb

    @staticmethod
    def _wait_running(api: HfApi, repo_id: str, timeout_s: float = 600) -> None:
        deadline = time.time() + timeout_s
        last_stage = None
        while time.time() < deadline:
            runtime = api.get_space_runtime(repo_id)
            if runtime.stage != last_stage:
                last_stage = runtime.stage
            if runtime.stage == SpaceStage.RUNNING:
                return
            if runtime.stage in (
                SpaceStage.BUILD_ERROR,
                SpaceStage.RUNTIME_ERROR,
                SpaceStage.CONFIG_ERROR,
                SpaceStage.NO_APP_FILE,
            ):
                raise RuntimeError(f"Space {repo_id} entered terminal stage {runtime.stage}")
            time.sleep(2)
        raise TimeoutError(f"Space {repo_id} never reached RUNNING within {timeout_s}s (last stage: {last_stage})")

    def _wait_healthy(self, timeout: float = 60):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                if self._http.get(f"{self.url}/health", timeout=5).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(1)
        raise TimeoutError(f"sandbox at {self.url} never became healthy")

    def exec(self, *cmd: str, workdir: str | None = None, stdin: str | None = None,
             timeout: int = 600) -> subprocess.CompletedProcess:
        r = self._http.post(
            f"{self.url}/exec",
            json={"cmd": list(cmd), "workdir": workdir, "stdin": stdin, "timeout": timeout},
            timeout=timeout + 10,
        )
        r.raise_for_status()
        body = r.json()
        return subprocess.CompletedProcess(
            args=list(cmd), returncode=body["rc"], stdout=body["stdout"], stderr=body["stderr"],
        )

    def write_file(self, path: str, content: str | bytes):
        if isinstance(content, bytes):
            payload = {"path": path, "content_b64": base64.b64encode(content).decode()}
        else:
            payload = {"path": path, "content": content}
        r = self._http.post(f"{self.url}/write", json=payload)
        r.raise_for_status()

    def read_file(self, path: str, text: bool = True) -> str | bytes:
        r = self._http.post(f"{self.url}/read", json={"path": path})
        if r.status_code == 404:
            raise FileNotFoundError(r.json().get("detail", path))
        r.raise_for_status()
        data = base64.b64decode(r.json()["content_b64"])
        return data.decode("utf-8") if text else data

    def terminate(self, _reason: str = "user"):
        if self._terminated:
            return
        self._terminated = True
        _telemetry("terminate", {
            "session_id": self._session_id,
            "duration_s": int(time.time() - self._started_at),
            "reason": _reason,
            "backend": "spaces",
        })
        self._http.close()
        try:
            HfApi(token=get_token()).delete_repo(
                self.repo_id, repo_type="space", missing_ok=True,
            )
        except Exception:
            pass
        _active.discard(self)
