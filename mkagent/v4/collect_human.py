"""Run the vendor human recorder with a headless child and a visible pygame UI."""
import os


def server(conn, settings):
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "SDL_VIDEODRIVER", "SDL_AUDIODRIVER"):
        os.environ.pop(key, None)
    from stk_agent.engine import _server
    return _server(conn, settings)


if __name__ == "__main__":
    from stk_agent import engine
    from stk_agent.cli import main
    engine._server = server
    raise SystemExit(main())
