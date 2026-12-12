"""Package Relevo without overwriting the original competition submission."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def build(weights, adapter, out, device=None, student_only=False):
    for path in (weights, adapter):
        if not path.is_file():
            raise FileNotFoundError(path)
    out.mkdir(parents=True, exist_ok=False)
    modules = out / "mkagent"
    modules.mkdir()
    sources = ROOT / "mkagent"
    source_names = ("__init__.py", "features.py", "model.py", "student.py", "student2.py")
    visual = [] if student_only else sorted(sources.glob("minimap_*.py"))
    for path in [*(sources / name for name in source_names), *visual]:
        shutil.copy2(path, modules / path.name)
    if student_only:
        (out / "weights").mkdir()
        shutil.copy2(weights, out / "weights/student.pt")
        shutil.copy2(adapter, out / "agent.py")
        name, config = "student_guard_b", {"checkpoint": "weights/student.pt", "look_back": True}
    else:
        for kind in ("sin_fondo", "iconos_minimapa"):
            relative = Path("research_v4/kart_gallery") / kind
            shutil.copytree(ROOT / relative, out / relative)
        (out / "champion/weights").mkdir(parents=True)
        shutil.copy2(weights, out / "champion/weights/student.pt")
        shutil.copy2(adapter, out / "champion/agent.py")
        (out / "agent.py").write_text(
            "from pathlib import Path\n"
            "from mkagent.minimap_relay import Agent as Relay\n\n"
            "class Agent(Relay):\n"
            "    def __init__(self, config):\n"
            "        super().__init__(dict(config, champion_dir=Path(__file__).parent / 'champion'))\n"
        )
        name, config = "relevo", {"neural_start": True}
    if device:
        config["device"] = device
    manifest = {"name": name, "entry": "agent.py", "class": "Agent", "config": config}
    (out / "agent.json").write_text(json.dumps(manifest, indent=2) + "\n")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}\n"
        for p in files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--champion-dir", type=Path)
    inputs.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--student-only", action="store_true")
    args = parser.parse_args()
    if args.champion_dir:
        weights = args.champion_dir / "weights/student.pt"
        adapter = args.champion_dir / "agent.py"
    else:
        weights = args.weights
        adapter = ROOT / "agents/student/agent.py"
    build(weights, adapter, args.out, args.device, args.student_only)
