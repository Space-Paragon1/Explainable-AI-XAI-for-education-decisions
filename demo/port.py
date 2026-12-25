"""
Can the demonstration start on this port? `make demo` asks before it builds anything.

Exit codes: 0 when the port is free, 3 when the demonstration already runs there, and 1 when
another program holds it.
"""

from __future__ import annotations

import json
import socket
import sys
import urllib.request

HOST = "127.0.0.1"
FREE, TAKEN, RUNNING = 0, 1, 3


def is_free(port: int) -> bool:
    """Whether a server could listen there, tried the way the server itself does it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((HOST, port))
        except OSError:
            return False
    return True


def is_demo(port: int) -> bool:
    """Whether what answers there is XAI-ED in its demonstration mode."""
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with direct.open(f"http://{HOST}:{port}/v1/me", timeout=5) as answer:
            me = json.load(answer)
    except (OSError, ValueError):  # nothing answers in time, an error page, or no JSON
        return False
    return isinstance(me, dict) and me.get("demo") is True


def main(port: int) -> int:
    if is_free(port):
        return FREE
    if is_demo(port):
        print(
            f"The demonstration is already running: open http://localhost:{port}\n"
            "To start it again, press Ctrl+C in the terminal where it runs, then `make demo`."
        )
        return RUNNING
    print(
        f"Another program uses port {port}. Stop it, or choose another port: "
        f"make demo DEMO_PORT={port + 1}",
        file=sys.stderr,
    )
    return TAKEN


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1])))
