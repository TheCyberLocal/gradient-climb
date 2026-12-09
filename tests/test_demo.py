import numpy as np
from fastapi.testclient import TestClient

from gradientclimb.demo import create_app
from gradientclimb.policy import LinearPolicy
from gradientclimb.simulation import FEATURE_NAMES


def test_browser_api_uses_same_course_physics_and_scoring(tmp_path):
    model = LinearPolicy(np.zeros((len(FEATURE_NAMES) + 1, 4), dtype=np.float32))
    path = tmp_path / "model.json"
    model.save(path)
    client = TestClient(create_app(path))
    assert client.get("/").status_code == 200
    assert client.get("/style.css").status_code == 200
    assert client.get("/app.js").status_code == 200
    assert client.get("/research").status_code == 200
    start = client.post("/api/start", json={"course_id": "sunrise"}).json()
    assert start["model"]["frames"][0] == start["human"]
    assert start["model"]["result"]["termination"] == "stalled"
    session = start["session_id"]
    for _ in range(1000):
        step = client.post("/api/step", json={"session_id": session, "action": 0})
        assert step.status_code == 200
        result = step.json()
        if result["result"]:
            break
    assert result["result"]["score"] == start["model"]["result"]["score"]
    assert result["result"]["distance"] == start["model"]["result"]["distance"]
    repeated = client.post("/api/step", json={"session_id": session, "action": 1}).json()
    assert repeated["human"] == result["human"]
    assert client.post("/api/start", json={"course_id": "invalid"}).status_code == 404
