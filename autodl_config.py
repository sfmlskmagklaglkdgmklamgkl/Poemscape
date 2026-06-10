"""Shared AutoDL connection configuration."""

import os
import re
import shlex
from typing import Tuple


def get_ssh_config() -> Tuple[str, int, str, str]:
    """Read an AutoDL SSH command or the equivalent split environment values."""
    command = os.getenv("AUTODL_SSH_COMMAND", "").strip()
    host = os.getenv("AUTODL_SSH_HOST", "").strip()
    port = int(os.getenv("AUTODL_SSH_PORT", "22"))
    user = os.getenv("AUTODL_SSH_USER", "root").strip() or "root"

    if command:
        parts = shlex.split(command)
        for index, part in enumerate(parts):
            if part == "-p" and index + 1 < len(parts):
                port = int(parts[index + 1])
        destination = next(
            (part for part in reversed(parts) if re.fullmatch(r"[^@\s]+@[^@\s]+", part)),
            "",
        )
        if destination:
            user, host = destination.split("@", 1)

    return host, port, user, os.getenv("AUTODL_SSH_PASSWORD", "")
