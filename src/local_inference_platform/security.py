"""Operational security helpers: bind policy, path checks, version probes."""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

# Hostnames treated as loopback without DNS.
_LOOPBACK_NAMES = frozenset({"localhost", "localhost."})

# Model ids must look like HF/org paths or simple names — not CLI flags.
_MODEL_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")


def env_flag(name: str, source: dict[str, str] | None = None) -> bool:
    raw = (source or os.environ).get(name, "")
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def allow_nonlocal_bind(source: dict[str, str] | None = None) -> bool:
    env = source or os.environ
    return env_flag("LOCAL_INFERENCE_ALLOW_NONLOCAL_BIND", env) or env_flag(
        "ALLOW_NONLOCAL_BIND", env
    )


def is_loopback_host(host: str) -> bool:
    value = host.strip().lower()
    if value in _LOOPBACK_NAMES:
        return True
    if value in {"::1", "0:0:0:0:0:0:0:1"}:
        return True
    try:
        return ipaddress.ip_address(value).is_loopback
    except ValueError:
        # Unresolved hostname: treat as non-loopback (requires opt-in).
        return False


def validate_bind_host(host: str, *, allow_nonlocal: bool) -> None:
    if not host.strip():
        raise ValueError("host must be a non-empty string")
    if host.lstrip().startswith("-"):
        raise ValueError("host must not start with '-'")
    if is_loopback_host(host):
        return
    if allow_nonlocal:
        return
    raise ValueError(
        f"Refusing to bind non-loopback host {host!r}. "
        "Set LOCAL_INFERENCE_ALLOW_NONLOCAL_BIND=1 (or ALLOW_NONLOCAL_BIND=1) "
        "to opt in. Default is loopback-only for safety."
    )


def warn_nonlocal_bind(host: str) -> None:
    print(
        f"WARNING: Binding inference server to non-loopback address {host!r}. "
        "This may expose an unauthenticated OpenAI-compatible API on the network. "
        "Opt-in via LOCAL_INFERENCE_ALLOW_NONLOCAL_BIND=1.",
        file=sys.stderr,
    )


def validate_model_id(model: str) -> None:
    if not model.strip():
        raise ValueError("model must be a non-empty string")
    if model.lstrip().startswith("-"):
        raise ValueError("model must not start with '-' (refusing flag-like model ids)")
    if not _MODEL_SAFE.match(model):
        raise ValueError(
            "model contains unsupported characters (allowed: letters, digits, . _ / -)"
        )


def validate_model_file_path(model: str) -> None:
    """Validate a local weight path (llama.cpp). Does not require the file to exist."""
    if not model.strip():
        raise ValueError("model must be a non-empty string")
    if model.lstrip().startswith("-"):
        raise ValueError("model must not start with '-' (refusing flag-like model paths)")
    path = Path(model)
    if "\x00" in model:
        raise ValueError("model must not contain NUL bytes")
    if ".." in path.parts:
        raise ValueError("model must not contain '..' path segments")


def validate_http_url(url: str, *, field: str = "url") -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{field} must be an http(s) URL with a host")
    if parsed.username or parsed.password:
        raise ValueError(f"{field} must not embed credentials")


def validate_managed_path(path: Path, *, field: str) -> None:
    if "\x00" in str(path):
        raise ValueError(f"{field} must not contain NUL bytes")
    if ".." in path.parts:
        raise ValueError(f"{field} must not contain '..' path segments")


def rotate_log_file(path: Path, *, max_bytes: int, backup_count: int) -> None:
    """Rotate ``path`` if oversized, then leave a fresh file for append.

    Active writers keep their existing FD; rotation applies before a new open.
    """
    if max_bytes <= 0 or backup_count < 0:
        return
    try:
        if not path.exists() or path.stat().st_size < max_bytes:
            return
    except OSError:
        return

    for index in range(backup_count, 0, -1):
        src = path if index == 1 else Path(f"{path}.{index - 1}")
        dest = Path(f"{path}.{index}")
        try:
            if dest.exists():
                if index == backup_count:
                    dest.unlink(missing_ok=True)
                else:
                    continue
            if src.exists():
                src.replace(dest)
        except OSError:
            continue


def discover_installed_vllm_version(*, timeout_seconds: float = 3.0) -> str | None:
    """Best-effort installed CLI version. Never logs command output as secrets."""
    candidates = (
        ["vllm", "--version"],
        [sys.executable, "-m", "vllm", "--version"],
    )
    for command in candidates:
        try:
            proc = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        text = (proc.stdout or proc.stderr or "").strip()
        if proc.returncode == 0 and text:
            # Keep a single line; drop anything that looks like a path with home secrets.
            line = text.splitlines()[0].strip()
            if line:
                return line[:200]
    return None


def resolve_host_family(host: str) -> socket.AddressFamily:
    """Prefer IPv4 for dotted quads; otherwise let getaddrinfo decide."""
    try:
        ipaddress.IPv4Address(host)
        return socket.AF_INET
    except ValueError:
        pass
    try:
        ipaddress.IPv6Address(host)
        return socket.AF_INET6
    except ValueError:
        return socket.AF_UNSPEC
