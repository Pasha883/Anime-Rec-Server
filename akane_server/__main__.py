"""CLI entry point: `python -X utf8 -m akane_server --host 127.0.0.1 --port 8002`."""
from __future__ import annotations

from .server import run_server

if __name__ == "__main__":
    run_server()
