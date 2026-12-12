"""Run the official collector with only the simulator child headless."""
import os

from stk_agent import engine
from stk_agent.cli import main


def _headless_server(conn, settings):
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "SDL_VIDEODRIVER", "SDL_AUDIODRIVER"):
        os.environ.pop(key, None)
    from stk_agent.engine import _server

    _server(conn, settings)


if __name__ == "__main__":
    # Importable target: spawn loads this module without applying the override.
    from mkagent.collect_local import _headless_server

    engine._server = _headless_server
    raise SystemExit(main(["collect", *os.sys.argv[1:]]))
