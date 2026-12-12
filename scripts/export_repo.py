"""Create a clean publication snapshot, without the local Git history."""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pt", "*.pth", "*.h5", "*.ckpt")


def export(out):
    out.mkdir(parents=True, exist_ok=False)
    for name in ("README.md", ".gitignore", "requirements-project.txt", "pytest.ini"):
        shutil.copy2(ROOT / name, out / name)
    for name in ("agents", "configs", "docs", "media", "mkagent", "results", "tests",
                 "research_v4/kart_gallery/iconos_minimapa",
                 "research_v4/kart_gallery/sin_fondo"):
        shutil.copytree(ROOT / name, out / name, ignore=IGNORE)
    (out / "scripts").mkdir()
    for name in ("build_relevo.py", "export_repo.py"):
        shutil.copy2(ROOT / "scripts" / name, out / "scripts" / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    export(parser.parse_args().out)
