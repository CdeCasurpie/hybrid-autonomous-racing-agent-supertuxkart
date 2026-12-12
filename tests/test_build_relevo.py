import hashlib
import json

import pytest

from scripts.build_relevo import ROOT, build


@pytest.mark.parametrize("student_only", [False, True])
def test_build_keeps_weights_and_hashes_every_file(tmp_path, student_only):
    weights = tmp_path / "source.pt"
    weights.write_bytes(b"test checkpoint bytes")
    adapter = ROOT / "agents/student/agent.py"
    out = tmp_path / "agent"

    build(weights, adapter, out, "cpu", student_only)

    manifest = json.loads((out / "agent.json").read_text())
    assert manifest["config"]["device"] == "cpu"
    weight_path = "weights/student.pt" if student_only else "champion/weights/student.pt"
    assert (out / weight_path).read_bytes() == weights.read_bytes()
    if not student_only:
        assert manifest["config"]["neural_start"]
        assert (out / "research_v4/kart_gallery/sin_fondo").is_dir()
        assert not (out / "mkagent/known_route").exists()
    records = (out / "SHA256SUMS").read_text().splitlines()
    assert len(records) == sum(p.is_file() for p in out.rglob("*")) - 1
    for record in records:
        digest, relative = record.split("  ", 1)
        assert hashlib.sha256((out / relative).read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        build(weights, adapter, out)
