"""Recipe file upload: PDF and text files become text for the parser."""

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("pypdf")

from test_app import make_client  # noqa: E402

SAMPLES = Path(__file__).resolve().parents[1] / "samples" / "recipes"


def test_pdf_upload_gives_text_that_parses(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)
    pdf = (SAMPLES / "honey_ginger_lemon_tea.pdf").read_bytes()
    r = client.post("/api/recipe_text", files={"file": ("tea.pdf", pdf, "application/pdf")})
    assert r.status_code == 200
    text = r.json()["text"]
    assert "Fill the kettle" in text
    steps = client.post("/api/parse", json={"name": "tea", "text": text}).json()["steps"]
    assert steps[0]["name"] == "Fill the kettle with water and switch it on"
    assert steps[1]["any_order"]  # "Meanwhile, peel the ginger"
    assert len(steps) == 8


def test_text_upload_and_bad_files(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)
    txt = (SAMPLES / "garlic_butter_pasta.txt").read_bytes()
    r = client.post("/api/recipe_text", files={"file": ("pasta.txt", txt, "text/plain")})
    assert "Melt the butter" in r.json()["text"]
    bad = client.post("/api/recipe_text", files={"file": ("x.pdf", b"%PDF-1.4 broken", "application/pdf")})
    assert bad.status_code == 400
    empty = client.post("/api/recipe_text", files={"file": ("e.txt", b"   ", "text/plain")})
    assert empty.status_code == 400


def test_recovery_fields_survive_edit_and_reorder(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path)
    recipe = {"steps": [{"id": 1, "name": "Boil water"},
                        {"id": 2, "name": "Salt the water", "if_skipped": "pasta tastes flat",
                         "fix": "salt the sauce more", "fixable_until": 3},
                        {"id": 3, "name": "Add pasta"}],
              "edges": [[1, 2], [2, 3]]}
    steps = client.post("/api/parse", json={"name": "p", "recipe": recipe}).json()["steps"]
    assert steps[1]["if_skipped"] == "pasta tastes flat" and steps[1]["fixable_until"] == 3
    # the cook deletes "Boil water" and keeps the rest: ids shift down by one
    key = client.post("/api/recipes", json={"name": "p", "steps": steps[1:]}).json()["key"]
    g = client.get(f"/api/recipes/{key}").json()
    salt = g["steps"][0]
    assert (salt["if_skipped"], salt["fix"], salt["fixable_until"]) == \
        ("pasta tastes flat", "salt the sauce more", 2)
