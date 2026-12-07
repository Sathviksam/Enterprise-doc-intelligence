import pytest
from fastapi.testclient import TestClient

from app import create_app
from conftest import FakeEmbeddings, FakeLLM, OverlapReranker
from docintel.config import Settings
from docintel.workspace import WorkspaceManager, safe_filename
from test_pipeline import make_pdf

LEAVE = ("Every employee receives 24 days of paid annual leave per year. "
         "Employees may carry over up to 5 days of unused leave.")


def make_client(tmp_path, llm=None, **overrides):
    settings = Settings(workspaces_dir=tmp_path / "ws", min_rerank_score=1.0, **overrides)
    manager = WorkspaceManager(settings, embeddings=FakeEmbeddings(), reranker=OverlapReranker(),
                               llm=llm or FakeLLM("Employees get 24 days [1]."))
    return TestClient(create_app(manager)), manager


def upload(client, name, content, mime="text/plain"):
    data = content.encode() if isinstance(content, str) else content
    return client.post("/api/files", files=[("files", (name, data, mime))])


@pytest.fixture
def client(tmp_path):
    return make_client(tmp_path)[0]


def test_home_page_and_security_headers(client):
    response = client.get("/")
    assert response.status_code == 200 and "Document Intelligence" in response.text
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'self'" in response.headers["content-security-policy"]
    assert client.get("/static/app.js").status_code == 200


def test_upload_then_list(client):
    body = upload(client, "leave.txt", LEAVE).json()
    assert body["results"][0]["ok"] is True
    assert [f["name"] for f in body["files"]] == ["leave.txt"]
    assert client.get("/api/files").json()["files"][0]["chunks"] >= 1


def test_ask_returns_answer_with_cited_sources(client):
    upload(client, "leave.txt", LEAVE)
    data = client.post("/api/ask", json={"question": "How many days of annual leave?"}).json()
    assert data["answered"] and data["cited"] == [1]
    assert data["sources"][0]["source"] == "leave.txt" and data["sources"][0]["cited"] is True


def test_ask_before_upload_is_rejected(client):
    response = client.post("/api/ask", json={"question": "anything"})
    assert response.status_code == 400 and "Upload" in response.json()["detail"]


def test_empty_question_is_rejected(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 422


def test_workspaces_are_isolated(tmp_path):
    alice, manager = make_client(tmp_path)
    bob = TestClient(alice.app)
    upload(alice, "secret.txt", LEAVE)
    assert [f["name"] for f in alice.get("/api/files").json()["files"]] == ["secret.txt"]
    assert bob.get("/api/files").json()["files"] == []
    assert bob.post("/api/ask", json={"question": "annual leave"}).status_code == 400


def test_tampered_cookie_is_replaced(client):
    client.cookies.set("docintel_ws", "../../etc")
    response = client.get("/api/files")
    assert response.status_code == 200
    new_cookie = response.headers["set-cookie"]
    assert "docintel_ws=" in new_cookie and "etc" not in new_cookie and "HttpOnly" in new_cookie


def test_unsupported_file_type_is_refused(client):
    result = upload(client, "virus.exe", "MZ").json()["results"][0]
    assert result["ok"] is False and "Unsupported" in result["error"]


def test_path_traversal_name_is_neutralised(tmp_path):
    client, manager = make_client(tmp_path)
    result = upload(client, "../../evil.md", LEAVE).json()["results"][0]
    assert result["ok"] and result["name"] == "evil.md"
    assert not (tmp_path / "evil.md").exists()
    assert list((tmp_path / "ws").rglob("evil.md"))


def test_safe_filename_cases():
    assert safe_filename("C:\\Users\\me\\Report v2.pdf") == "Report v2.pdf"
    assert safe_filename("a<b>c?.txt") == "a_b_c_.txt"
    with pytest.raises(ValueError):
        safe_filename("noextension")


def test_oversized_file_is_refused(tmp_path):
    client, _ = make_client(tmp_path, max_upload_mb=1)
    result = upload(client, "big.txt", "x" * (1024 * 1024 + 10)).json()["results"][0]
    assert result["ok"] is False and "larger than 1 MB" in result["error"]


def test_empty_file_and_fake_pdf_are_refused(client):
    assert "empty" in upload(client, "a.txt", "").json()["results"][0]["error"]
    assert "real PDF" in upload(client, "b.pdf", "not a pdf").json()["results"][0]["error"]


def test_real_pdf_is_indexed_with_pages(tmp_path):
    client, _ = make_client(tmp_path)
    pdf = tmp_path / "r.pdf"
    make_pdf(pdf, ["Revenue grew in the north region", "Costs fell in the south region"])
    assert upload(client, "r.pdf", pdf.read_bytes(), "application/pdf").json()["results"][0]["ok"]
    data = client.post("/api/ask", json={"question": "Costs fell south"}).json()
    assert data["sources"][0]["page"] in (1, 2)


def test_same_name_replaces_instead_of_duplicating(client):
    upload(client, "leave.txt", LEAVE)
    first = client.get("/api/files").json()["files"]
    upload(client, "leave.txt", LEAVE + " Sick leave is 10 days.")
    second = client.get("/api/files").json()["files"]
    assert len(second) == 1 and second[0]["name"] == "leave.txt"
    assert second[0]["chunks"] >= first[0]["chunks"]


def test_file_limit(tmp_path):
    client, _ = make_client(tmp_path, max_files=1)
    upload(client, "a.txt", LEAVE)
    result = upload(client, "b.txt", LEAVE).json()["results"][0]
    assert result["ok"] is False and "Limit reached" in result["error"]


def test_one_bad_file_does_not_block_others(client):
    response = client.post("/api/files", files=[
        ("files", ("bad.exe", b"x", "application/octet-stream")),
        ("files", ("good.txt", LEAVE.encode(), "text/plain")),
    ])
    oks = [r["ok"] for r in response.json()["results"]]
    assert oks == [False, True]


def test_delete_file(client):
    upload(client, "leave.txt", LEAVE)
    assert client.delete("/api/files/leave.txt").json()["files"] == []
    assert client.delete("/api/files/leave.txt").status_code == 404
    assert client.post("/api/ask", json={"question": "leave"}).status_code == 400


def test_rate_limit(tmp_path):
    client, _ = make_client(tmp_path, questions_per_minute=2)
    upload(client, "leave.txt", LEAVE)
    codes = [client.post("/api/ask", json={"question": "annual leave"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


@pytest.mark.parametrize("error,status", [("429 RESOURCE_EXHAUSTED", 429), ("API key not valid", 502)])
def test_gemini_errors_map_to_http_status(tmp_path, error, status):
    class Broken:
        def invoke(self, messages):
            raise RuntimeError(error)

    client, _ = make_client(tmp_path, llm=Broken())
    upload(client, "leave.txt", LEAVE)
    response = client.post("/api/ask", json={"question": "annual leave days"})
    assert response.status_code == status and response.json()["detail"]
