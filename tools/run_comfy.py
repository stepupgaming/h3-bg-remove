#!/usr/bin/env python3
"""Upload inputs, fill an API-format ComfyUI workflow, queue it, and wait.

The script intentionally uses only the Python standard library so it can run
next to a portable/headless ComfyUI install without managing another venv.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


def request_json(url: str, *, data: bytes | None = None, headers: dict[str, str] | None = None):
    request = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def multipart(fields: dict[str, str], file_field: str, path: Path) -> tuple[bytes, str]:
    boundary = f"----h3bgremove{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.extend(
            [
                f"--{boundary}\r\n".encode(),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
                value.encode(),
                b"\r\n",
            ]
        )
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    chunks.extend(
        [
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="{file_field}"; filename="{path.name}"\r\n'.encode(),
            f"Content-Type: {mime}\r\n\r\n".encode(),
            path.read_bytes(),
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def upload(server: str, path: Path) -> str:
    body, content_type = multipart({"type": "input", "overwrite": "true"}, "image", path)
    result = request_json(
        f"{server}/upload/image",
        data=body,
        headers={"Content-Type": content_type},
    )
    name = result["name"]
    subfolder = result.get("subfolder", "")
    return str(Path(subfolder) / name).replace("\\", "/") if subfolder else name


def parse_value(value: str):
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def replace_placeholders(value, variables: dict[str, object]):
    if isinstance(value, dict):
        return {key: replace_placeholders(item, variables) for key, item in value.items()}
    if isinstance(value, list):
        return [replace_placeholders(item, variables) for item in value]
    if not isinstance(value, str):
        return value
    if value.startswith("{{") and value.endswith("}}") and value.count("{{") == 1:
        name = value[2:-2].strip()
        if name not in variables:
            raise KeyError(f"No value provided for workflow placeholder {value}")
        return variables[name]
    result = value
    for name, replacement in variables.items():
        result = result.replace("{{" + name + "}}", str(replacement))
    if "{{" in result:
        raise KeyError(f"Unresolved workflow placeholder in {result!r}")
    return result


def collect_artifacts(value) -> list[dict]:
    found: list[dict] = []
    if isinstance(value, dict):
        if "filename" in value and "type" in value:
            found.append(value)
        for child in value.values():
            found.extend(collect_artifacts(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(collect_artifacts(child))
    return found


def download_artifact(server: str, artifact: dict, destination: Path) -> Path:
    query = urllib.parse.urlencode(
        {
            "filename": artifact["filename"],
            "subfolder": artifact.get("subfolder", ""),
            "type": artifact.get("type", "output"),
        }
    )
    target = destination / artifact["filename"]
    target.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{server}/view?{query}", timeout=120) as response:
        target.write_bytes(response.read())
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8188")
    parser.add_argument("--workflow", type=Path, required=True)
    parser.add_argument("--upload", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--var", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--download-dir", type=Path)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--timeout-minutes", type=float, default=120.0)
    args = parser.parse_args()

    server = args.server.rstrip("/")
    variables: dict[str, object] = {
        "width": 1344,
        "height": 768,
        "steps": 20,
        "seed": 20260821,
        "max_seconds": 15.0,
        "inner_threshold": 0.035,
        "outer_threshold": 0.18,
    }
    for assignment in args.var:
        name, separator, raw = assignment.partition("=")
        if not separator:
            parser.error(f"--var must be NAME=VALUE, received {assignment!r}")
        variables[name] = parse_value(raw)
    for assignment in args.upload:
        name, separator, raw_path = assignment.partition("=")
        if not separator:
            parser.error(f"--upload must be NAME=PATH, received {assignment!r}")
        path = Path(raw_path).expanduser().resolve()
        print(f"Uploading {path.name} ...", flush=True)
        variables[name] = upload(server, path)

    workflow = json.loads(args.workflow.read_text(encoding="utf-8"))
    workflow = replace_placeholders(workflow, variables)
    payload = json.dumps({"prompt": workflow, "client_id": uuid.uuid4().hex}).encode("utf-8")
    queued = request_json(f"{server}/prompt", data=payload, headers={"Content-Type": "application/json"})
    prompt_id = queued["prompt_id"]
    print(f"Queued {prompt_id}", flush=True)

    deadline = time.monotonic() + args.timeout_minutes * 60.0
    history = None
    while time.monotonic() < deadline:
        response = request_json(f"{server}/history/{prompt_id}")
        if prompt_id in response:
            history = response[prompt_id]
            break
        time.sleep(args.poll_seconds)
    if history is None:
        raise TimeoutError(f"ComfyUI job {prompt_id} did not finish within {args.timeout_minutes:g} minutes")

    status = history.get("status", {})
    if status.get("status_str") not in (None, "success"):
        raise RuntimeError(json.dumps(status, indent=2))
    print(json.dumps({"prompt_id": prompt_id, "status": status, "outputs": history.get("outputs", {})}, indent=2))

    if args.download_dir:
        args.download_dir.mkdir(parents=True, exist_ok=True)
        seen: set[tuple[str, str, str]] = set()
        for artifact in collect_artifacts(history.get("outputs", {})):
            identity = (artifact.get("type", "output"), artifact.get("subfolder", ""), artifact["filename"])
            if identity in seen:
                continue
            seen.add(identity)
            saved = download_artifact(server, artifact, args.download_dir)
            print(f"Downloaded {saved}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise SystemExit(f"ComfyUI returned HTTP {error.code}: {detail}") from error
