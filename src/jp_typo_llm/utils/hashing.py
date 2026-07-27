"""Stable ID generation via canonical content hashing."""

from __future__ import annotations

import hashlib


def stable_id(**fields: str) -> str:
    """Generate a deterministic 12-char hex ID from sorted key-value pairs.

    Keys are sorted lexicographically, then joined as "key=value\\n".
    The resulting string is SHA-256 hashed and truncated to 12 hex chars.
    """
    parts = [f"{k}={v}" for k, v in sorted(fields.items())]
    canonical = "\n".join(parts)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
