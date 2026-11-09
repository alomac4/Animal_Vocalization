"""Create a sanitized archive without executing project code or following links.

Uses only Python's standard library. The live repository is never modified.
Known local config secrets are scanned as exact bytes, including in binary files.
Pattern scanning is a best-effort safeguard, not proof that a snapshot is secret-free.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import tarfile
import tempfile

SKIP_DIRS = {
    ".git", ".venv", "venv", ".depth-venv", "node_modules", "__pycache__",
    ".expo", ".codex", ".ssh", ".aws", ".azure", ".sandbox", "runtime",
    "logs", "outputs", "dist", ".gradle", ".idea", ".vscode",
}
SKIP_SUFFIXES = {
    ".pem", ".key", ".p12", ".pfx", ".jks", ".keystore", ".pyc", ".log",
    ".zip", ".tar", ".gz", ".tgz", ".7z", ".rar", ".partial", ".sqlite", ".db",
}
PATTERNS = (
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(rb"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{24,}"),
    re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{24,}"),
    re.compile(rb"\bAKIA[A-Z0-9]{16}\b"),
    re.compile(rb'''(?i)["']?(?:api[_-]?key|access[_-]?token|password|client[_-]?secret)["']?\s*[:=]\s*["'][A-Za-z0-9_./+\-=]{24,}["']'''),
)


def excluded(relative: Path) -> bool:
    parts = [part.lower() for part in relative.parts]
    name = parts[-1]
    return (
        any(part in SKIP_DIRS for part in parts)
        or parts[:2] in (["mobile", "android"], ["mobile", "ios"])
        or name == ".env" or name.startswith(".env.")
        or name.endswith(".local.json")
        or name in ("auth.json", "credentials", ".npmrc", ".pypirc", ".netrc", ".gitconfig")
        or relative.suffix.lower() in SKIP_SUFFIXES
        or name.startswith("id_rsa") or name.startswith("id_ed25519")
    )


def is_link(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def known_secrets(root: Path) -> list[bytes]:
    config = root / "backend/server.local.json"
    if not config.exists():
        return []
    data = json.loads(config.read_text(encoding="utf-8-sig"))
    return [value.encode() for key, value in data.items()
            if isinstance(value, str) and len(value) >= 16
            and any(word in key.lower() for word in ("token", "secret", "password", "api_key"))]


def inspect_stream(stream, secrets: list[bytes]) -> tuple[str, int, bool]:
    digest = hashlib.sha256()
    count = 0
    previous = b""
    suspicious = False
    while block := stream.read(1024 * 1024):
        digest.update(block)
        count += len(block)
        window = previous + block
        if any(secret in window for secret in secrets) or any(p.search(window) for p in PATTERNS):
            suspicious = True
        previous = window[-8192:]
    return digest.hexdigest(), count, suspicious


def create_snapshot(root: Path, destination: Path) -> dict:
    root = root.resolve(strict=True)
    destination = destination.resolve()
    if destination == root or root in destination.parents:
        raise ValueError("Archive must be outside the source repository")
    manifest = {"schema_version": 1, "files": [], "excluded": [],
                "notes": ["Fresh Git history; original/nested Git metadata excluded.",
                          "Environments, generated outputs, runtime data, credentials and archives excluded.",
                          "Model/dataset/media files included when present and not excluded.",
                          "External E: datasets and symlink/junction targets are never followed."]}
    secrets = known_secrets(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    try:
        with tempfile.TemporaryDirectory(prefix="av-snapshot-stage-") as staging, tarfile.open(destination, "w") as archive:
            staged = Path(staging) / "file"
            for directory, dirs, files in os.walk(root, followlinks=False):
                base = Path(directory)
                for name in sorted(dirs[:]):
                    path = base / name
                    if excluded(path.relative_to(root)) or is_link(path):
                        dirs.remove(name)
                        manifest["excluded"].append(path.relative_to(root).as_posix() + "/")
                for name in sorted(files):
                    path = base / name
                    relative = path.relative_to(root)
                    if excluded(relative) or is_link(path) or not stat.S_ISREG(path.stat().st_mode):
                        manifest["excluded"].append(relative.as_posix())
                        continue
                    # Immutable in-memory small files avoid tens of thousands of
                    # temp-file writes/antivirus scans. Large files stage on disk.
                    if path.stat().st_size <= 8 * 1024 * 1024:
                        stream = io.BytesIO(path.read_bytes())
                    else:
                        with path.open("rb") as source, staged.open("wb") as target:
                            shutil_copy(source, target)
                        stream = staged.open("rb")
                    with stream:
                        digest, size, suspicious = inspect_stream(stream, secrets)
                        if suspicious:
                            raise ValueError(f"Potential credential in {relative.as_posix()}; review locally before retrying")
                        info = tarfile.TarInfo(relative.as_posix())
                        info.size, info.mode, info.uid, info.gid = size, 0o644, 1000, 1000
                        stream.seek(0)
                        archive.addfile(info, stream)
                    manifest["files"].append({"path": relative.as_posix(), "size": size, "sha256": digest})
                    if len(manifest["files"]) % 10000 == 0:
                        print(f"Scanned {len(manifest['files'])} files", flush=True)
            for name, payload in {
                ".sandbox/snapshot-manifest.json": json.dumps(manifest, indent=2).encode(),
                ".sandbox/READY": b"sanitized-baseline-v1\n",
            }.items():
                info = tarfile.TarInfo(name)
                info.size, info.mode, info.uid, info.gid = len(payload), 0o644, 1000, 1000
                archive.addfile(info, io.BytesIO(payload))
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return manifest


def shutil_copy(source, target):
    while block := source.read(1024 * 1024):
        target.write(block)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    result = create_snapshot(args.root, args.archive)
    print(json.dumps({"included_files": len(result["files"]),
                      "included_bytes": sum(item["size"] for item in result["files"]),
                      "excluded_entries": len(result["excluded"])}))