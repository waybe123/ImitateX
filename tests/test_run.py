from imitatex.app import app
from imitatex.engine import check


def test_math():
    check()


def test_gui():
    c = app.test_client()
    assert b"ImitateX" in c.get("/").data
    assert c.post("/run", json={"size": 2}).json["rows"]
    assert c.post("/run", json={"size": 0}).status_code == 400
