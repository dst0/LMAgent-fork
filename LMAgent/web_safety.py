"""Small, dependency-free helpers for the web UI: path confinement and safe errors."""

import logging
import os
import re
from typing import Optional

_log = logging.getLogger("lmagent.web")

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,128}$")


def resolve_within(root, user_path: str) -> Optional[str]:
    """Resolve ``user_path`` against ``root`` and confine it there.

    Returns the real (symlink-resolved) absolute path as a string, or ``None`` when the
    path is empty, contains a NUL byte, or escapes ``root`` (via ``..``, an absolute
    path, or a symlink). The check is done on fully normalised paths.
    """
    if not isinstance(user_path, str) or "\x00" in user_path:
        return None
    base = os.path.realpath(str(root))
    full = os.path.realpath(os.path.join(base, user_path))
    if full.startswith(base + os.sep):
        return full
    if full == base:
        return base
    return None


def safe_session_id(session_id) -> str:
    """Return ``session_id`` if it is a plain identifier, else raise ValueError."""
    sid = str(session_id)
    if not _SESSION_ID_RE.match(sid):
        raise ValueError("invalid session id")
    return sid


def session_file(directory, session_id, suffix: str = ".json") -> str:
    """Path of ``<directory>/<session_id><suffix>`` guaranteed to stay inside ``directory``."""
    name = safe_session_id(session_id) + suffix
    full = resolve_within(directory, name)
    if full is None:
        raise ValueError("invalid session id")
    return full


def log_exception(context: str, exc: BaseException) -> None:
    """Record full exception details server-side only."""
    _log.error("%s: %s", context, exc, exc_info=exc)
