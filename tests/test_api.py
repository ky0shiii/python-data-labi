import pytest
from fastapi.testclient import TestClient
from src.api.main import app
from conftest import VALID


@pytest.fixture
def client(api_env):
    with TestClient(app) as c:
        yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200 and response.json()["model_loaded"]
    assert response.json()["rows"] == 80


def test_group_stats(client):
    response = client.get("/groups/hail/stats")
    assert response.status_code == 200
    assert response.json() == {"count": 80, "mean": 4, "median": 4, "missing_share": 0}


def test_group_unknown(client):
    assert client.get("/groups/unknown/stats").status_code == 404


def test_top_limit(client):
    assert len(client.get("/features/top?limit=5").json()) == 5
    for limit in [0, 11, "abc"]:
        assert client.get(f"/features/top?limit={limit}").status_code == 422


def test_predict_ok(client):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    assert isinstance(response.json()["prediction"], int)
    assert sum(response.json()["probabilities"].values()) == pytest.approx(1)


@pytest.mark.parametrize("bad", [{"wind_speed_100m": -1}, {"extra": True}, {"date": "bad"},
                                {"latitude": 99}, {"text": " "}, {"event_type": "bad"}])
def test_predict_invalid(client, bad):
    response = client.post("/predict", json={**VALID, **bad})
    assert response.status_code == 422


def test_predict_no_model(api_env, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(api_env / "absent.joblib"))
    with TestClient(app) as c:
        assert not c.get("/health").json()["model_loaded"]
        assert c.post("/predict", json=VALID).status_code == 503
