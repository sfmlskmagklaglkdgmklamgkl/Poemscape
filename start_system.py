"""Start the AutoDL model service and the local Poemscape backend."""

import os
import shlex
import sys

import paramiko
from dotenv import load_dotenv
from autodl_config import get_ssh_config


load_dotenv()


def required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing {name}. Copy .env.example to .env and fill it in.")
    return value


def start_remote_model() -> None:
    host, port, user, password = get_ssh_config()
    if not host or not password:
        raise RuntimeError(
            "Set AUTODL_SSH_COMMAND and AUTODL_SSH_PASSWORD in your .env file."
        )
    project_root = os.getenv("AUTODL_PROJECT_ROOT", "/root/autodl-tmp/project_root")

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(host, port=port, username=user, password=password, timeout=30)
    command = f"bash {shlex.quote(project_root)}/start_model.sh"
    _, stdout, stderr = client.exec_command(command, timeout=240)
    output = stdout.read().decode("utf-8", "replace").strip()
    error = stderr.read().decode("utf-8", "replace").strip()
    client.close()

    if output:
        print(output)
    if error:
        print(error, file=sys.stderr)


if __name__ == "__main__":
    start_remote_model()

    from behind import app

    app.run(
        host=os.getenv("BACKEND_HOST", "0.0.0.0"),
        port=int(os.getenv("BACKEND_PORT", "5000")),
        debug=os.getenv("FLASK_DEBUG", "0") == "1",
    )
