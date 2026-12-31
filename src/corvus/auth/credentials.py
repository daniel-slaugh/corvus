"""Private, atomic local credentials for a single Corvus installation."""

import fcntl
import json
import math
import os
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from ..providers.base import ProviderError


def directory() -> Path:
    return Path.home() / ".local/state/corvus/auth"


def _check(info: os.stat_result, *, folder: bool = False) -> None:
    expected = stat.S_ISDIR if folder else stat.S_ISREG
    if not expected(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ProviderError("Corvus credential storage must be private and owned by this user.")


def _validate(record: dict) -> None:
    if not isinstance(record, dict) or not isinstance(record.get("ext_agent_host_id"), str):
        raise ValueError
    if "session" not in record:
        return
    if not all(isinstance(record.get(k), str) and record[k] for k in ("client_id", "subject")):
        raise ValueError
    session = record["session"]
    if not isinstance(session, dict) or not isinstance(session.get("scope"), str):
        raise ValueError
    for name in ("access_token", "id_token", "nonce", "login_id"):
        if not isinstance(session.get(name), str) or not session[name]:
            raise ValueError
    if session["refresh_token"] is not None and not isinstance(session["refresh_token"], str):
        raise ValueError
    for field in ("expires_at", "refresh_expires_at", "earliest_refresh_at"):
        if not math.isfinite(session[field]) or not 0 <= session[field] < 253402300800:
            raise ValueError


@contextmanager
def locked() -> Iterator[dict]:
    """Lock a separate inode so replacing the credential file never drops the lock."""
    root = directory()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    _check(root.lstat(), folder=True)
    fd = os.open(root / "openai.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as lock:
        _check(os.fstat(fd))
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            fd = os.open(root / "openai.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            record = {}
        else:
            with os.fdopen(fd, encoding="utf-8") as file:
                _check(os.fstat(fd))
                try:
                    record = json.load(file)
                    _validate(record)
                except (ValueError, KeyError, TypeError, OverflowError):
                    raise ProviderError("Invalid Corvus credential record. Check local storage.") from None
        yield record


def save(record: dict) -> None:
    """Call only while holding locked(). The temporary file is also private."""
    root = directory()
    fd, name = tempfile.mkstemp(dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(record, file, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(name, root / "openai.json")
    finally:
        Path(name).unlink(missing_ok=True)
