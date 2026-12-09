import json

import pytest

from gradientclimb.research import EVIDENCE, verify


def test_frozen_evidence_reconstructs_and_records_failed_generalization():
    result = verify(EVIDENCE)
    assert result["valid"]
    assert result["criteria"]["rolling_competence"]
    assert not result["criteria"]["generalization"]


def test_raw_episode_tampering_is_detected(tmp_path):
    record = json.loads((EVIDENCE / "qualification.json").read_text(encoding="utf-8"))
    record["results"]["rolling"]["model"]["rows"][0]["score"] += 1
    (tmp_path / "qualification.json").write_text(json.dumps(record), encoding="utf-8")
    (tmp_path / "source-lock.json").write_bytes((EVIDENCE / "source-lock.json").read_bytes())
    with pytest.raises(ValueError, match="Statistics mismatch"):
        verify(tmp_path)
