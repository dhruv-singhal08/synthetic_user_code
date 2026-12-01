from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from synthetic_user.adapters.auth import LoginRequest, LoginResult
from synthetic_user.adapters.http_json import HttpRequest, HttpResult
from synthetic_user.core.config import load_config
from synthetic_user.core.spreadsheet import read_rows
from synthetic_user.web.results_csv import columns_for
from synthetic_user.web.server import create_app
from synthetic_user.web.workspace import Workspace

REPO_ROOT = Path(__file__).resolve().parents[2]
PERSONA_YAML = (REPO_ROOT / "data" / "personas" / "finance_controller.yaml").read_bytes()
PRODUCT_YAML = (REPO_ROOT / "data" / "products" / "sample_product.yaml").read_bytes()
CHATBOT_YAML = (REPO_ROOT / "data" / "products" / "sample_chatbot.yaml").read_bytes()
REFERENCES = REPO_ROOT / "data" / "references"
REFERENCE_YAML = (REFERENCES / "sample_card_spend_catalog.yaml").read_bytes()
GUIDE_MD = (REFERENCES / "sample_card_spend_instructions.md").read_bytes()
POLICY_DOCS = (REFERENCES / "sample_travel_policy_docs.yaml").read_bytes()
# The same documents with the structured Agent context that Agent runs require.
POLICY_AGENT_CONTEXT = b"""
agent_context:
  data_sources:
    - name: policy_documents
      description: The approved travel policy corpus.
  tools:
    - name: search_policies
      description: Retrieves policy passages relevant to the question.
      data_sources: [policy_documents]
"""
POLICY_DOCS_AGENT = POLICY_DOCS + POLICY_AGENT_CONTEXT
CONTRACT_YAML = b"""
method: POST
headers: {Authorization: "Bearer ${PRODUCT_API_TOKEN}"}
request_template: {question: "{utterance}"}
response_mapping:
  text: data.answer
  artifacts: [{kind: sql, path: data.sql}]
  denied_when: "data.status == unsupported"
"""
TOKEN = "tok-very-secret-123"


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    data = yaml.safe_load((REPO_ROOT / "config" / "app.fake.yaml").read_text(encoding="utf-8"))
    data["llm"]["fake_script_path"] = str(REPO_ROOT / data["llm"]["fake_script_path"])
    data["product_adapter"] = {
        "type": "fixture",
        "options": {
            "path": str(REPO_ROOT / "data/fixtures/product_responses/sample_responses.json")
        },
    }
    data["inputs"] = {
        k: ([str(REPO_ROOT / x) for x in v] if isinstance(v, list) else str(REPO_ROOT / v))
        for k, v in data["inputs"].items()
        if v is not None
    }
    data["paths"]["artifacts_dir"] = str(tmp_path / "artifacts")
    # trace API retries are kept (exercised) but do not wait
    data.setdefault("evaluation", {}).setdefault("node_evaluation", {})[
        "api_retry_wait_seconds"
    ] = 0
    path = tmp_path / "app.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.fixture
def client(config_path: Path) -> TestClient:
    return TestClient(create_app(load_config(config_path, env={})))


def _run(client: TestClient, *, grounded: bool = True, product: bytes = PRODUCT_YAML) -> str:
    """New run: sample persona, uploaded product, reference + guide uploaded and switched on
    (grounded)."""
    files: dict[str, Any] = {"product": ("product.yaml", product)}
    if grounded:
        files["reference"] = ("catalog.yaml", REFERENCE_YAML)
        files["reference_guide"] = ("guide.md", GUIDE_MD)
    response = client.post(
        "/api/runs",
        files=files,
        data={"persona_queries": "", "use_reference": "true" if grounded else "false"},
    )
    assert response.status_code == 200, response.text
    run_id = str(response.json()["state"]["run_id"])
    _lock(client, run_id)
    return run_id


def _lock(client: TestClient, run_id: str, **data: Any) -> dict[str, Any]:
    """Lock the run's evaluation (the Evaluation tab's button); ``data`` = the form fields."""
    response = client.post(f"/api/runs/{run_id}/evaluation", data=data)
    assert response.status_code == 200, response.text
    return dict(response.json()["state"])


def _steps(client: TestClient, run_id: str, *steps: str) -> dict[str, Any]:
    body: dict[str, Any] = {}
    for step in steps:
        response = client.post(f"/api/runs/{run_id}/steps/{step}", json={})
        assert response.status_code == 200, (step, response.text)
        body = response.json()
    return body


# --- pages, config, samples, previews --------------------------------------------------------


def test_index_page_and_static(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200 and "Synthetic User" in page.text
    assert client.get("/static/app.js").status_code == 200


def test_ui_assets_served_and_old_ui_routes_gone(client: TestClient) -> None:
    page = client.get("/").text
    assert "/static/app.js" in page and "/static/app.css" in page and "classic" not in page
    for asset in ("/static/app.js", "/static/app.css", "/static/product_contract_template.yaml"):
        assert client.get(asset).status_code == 200, asset
    for gone in ("/classic", "/modern", "/static/style.css", "/static/modern/app.js"):
        assert client.get(gone).status_code == 404, gone


def test_recent_runs_newest_first_with_kpis(client: TestClient) -> None:
    assert client.get("/api/runs").json() == {"runs": []}
    first = _run(client, grounded=False)
    second = _run(client)
    _steps(client, second, "scenarios", "questions", "execute", "evaluate")
    runs = client.get("/api/runs").json()["runs"]
    assert [r["run_id"] for r in runs] == sorted([first, second], reverse=True)
    by_id = {r["run_id"]: r for r in runs}
    assert by_id[first]["steps_done"] == [] and by_id[first]["task_success_rate"] is None
    assert by_id[first]["sources"]["reference"] == "off"
    done = by_id[second]
    assert done["steps_done"][-1] == "evaluate" and done["product_id"] == "sample_nl2sql"
    assert done["judged"] is not None


def test_config_and_samples(client: TestClient) -> None:
    config = client.get("/api/config").json()
    assert config["llm_provider"] == "fake"
    assert config["steps"] == ["reference", "scenarios", "questions", "execute", "evaluate"]
    assert config["reference_max_chars"] == 200_000 and "sql_dialect" not in config
    assert "evaluation_profiles" not in config and "agent_metrics" not in config
    catalog = config["metric_catalog"]
    assert len(catalog) == 11 and len({m["id"] for m in catalog}) == 11
    assert {m["id"] for m in catalog if m["needs_context"]} == {
        "context_precision",
        "context_recall",
        "mrr",
        "faithfulness",
        "citation_correctness",
    }
    assert config["metric_categories"]["sql_quality"] == "SQL Quality"
    assert config["default_metrics"][:2] == ["relevance", "correctness"]
    assert "max_parallel_scenarios" not in json.dumps(config)  # internal, not a UI control
    assert config["web"]["max_step_count"] == 100 and config["execution_resume"] is True
    samples = client.get("/api/samples").json()
    # Persona, product and reference all default to the files configured under inputs.
    assert samples["product"]["parsed"]["product_id"] == "sample_nl2sql"
    assert samples["reference"]["parsed"]["kind"] == "data_catalog"
    assert samples["persona"]["parsed"]["id"] == "finance_controller"
    assert "finance_controller" in samples["persona"]["raw"]


def test_preview_valid_and_invalid_upload(client: TestClient) -> None:
    ok = client.post("/api/preview/persona", files={"file": ("p.yaml", PERSONA_YAML)})
    assert ok.status_code == 200 and ok.json()["parsed"]["id"] == "finance_controller"
    bad = client.post("/api/preview/persona", files={"file": ("p.yaml", b"id: x\nversion: 1\n")})
    assert bad.status_code == 400
    assert "Persona" in bad.json()["detail"] and "identity" in bad.json()["detail"]
    wrong_kind = client.post("/api/preview/nope", files={"file": ("p.yaml", PERSONA_YAML)})
    assert wrong_kind.status_code == 400


def test_preview_both_reference_formats_and_instructions(client: TestClient) -> None:
    catalog = client.post("/api/preview/reference", files={"file": ("c.yaml", REFERENCE_YAML)})
    assert catalog.status_code == 200, catalog.text
    parsed = catalog.json()["parsed"]
    assert parsed["kind"] == "data_catalog"
    assert (parsed["tables"], parsed["relationships"], parsed["rules"]) == (4, 2, 1)
    docs = client.post("/api/preview/reference", files={"file": ("d.yaml", POLICY_DOCS)})
    assert docs.status_code == 200 and docs.json()["parsed"]["documents"] == 4
    free_text = client.post("/api/preview/reference", files={"file": ("r.md", b"# notes")})
    assert free_text.status_code == 400 and "YAML or JSON" in free_text.json()["detail"]
    no_kind = client.post("/api/preview/reference", files={"file": ("r.yaml", b"name: x")})
    assert no_kind.status_code == 400 and "'kind' must be one of" in no_kind.json()["detail"]
    for kind in ("data_catalog", "document_collection"):
        template = client.get(f"/api/reference-template/{kind}")
        assert template.status_code == 200 and f"kind: {kind}" in template.text
        again = client.post("/api/preview/reference", files={"file": ("t.yaml", template.content)})
        assert again.status_code == 200, again.text  # templates are valid references
    assert client.get("/api/reference-template/pdf").status_code == 422
    guide = client.post("/api/preview/reference_guide", files={"file": ("g.md", GUIDE_MD)})
    assert guide.status_code == 200 and guide.json()["parsed"]["name"] == "g.md"


# --- runs and inputs -------------------------------------------------------------------------


def test_create_run_with_upload_and_queries(client: TestClient, config_path: Path) -> None:
    queries = "How much did we spend on travel?\n\nHow much did we spend on travel?\nTop vendors?"
    response = client.post(
        "/api/runs",
        files={
            "persona": ("my_persona.yaml", PERSONA_YAML),
            "product": ("my_product.yaml", PRODUCT_YAML),
            "reference": ("ignored.yaml", REFERENCE_YAML),
        },
        data={"persona_queries": queries},  # use_reference defaults to off
    )
    assert response.status_code == 200, response.text
    state = response.json()["state"]
    assert state["sources"] == {
        "persona": "uploaded: my_persona.yaml",
        "product": "uploaded: my_product.yaml",
        "reference": "off",
        "reference_guide": "off",
        "custom_metrics": "none",
    }
    # no metric named in the request -> the configured defaults (the user's choice wins)
    settings_defaults = load_config(config_path, env={}).evaluation.default_metrics
    assert state["metric_selection"]["selected_metrics"] == settings_defaults
    assert "evaluation_profile" not in state
    assert state["persona_queries"] == ["How much did we spend on travel?", "Top vendors?"]

    settings = load_config(config_path, env={})
    from synthetic_user.storage.json_store import JsonArtifactStore

    inputs = Workspace(settings, JsonArtifactStore(settings.paths.artifacts_dir)).load_inputs(
        state["run_id"]
    )
    assert inputs.persona.example_utterances[-2:] == [
        "How much did we spend on travel?",
        "Top vendors?",
    ]
    assert inputs.reference is None  # switched off -> ungrounded


def test_create_run_rejects_bad_upload_and_too_many_queries(client: TestClient) -> None:
    product = {"product": ("p.yaml", PRODUCT_YAML)}
    bad = client.post(
        "/api/runs",
        files={**product, "reference": ("i.json", b"{oops")},
        data={"use_reference": "true"},
    )
    assert bad.status_code == 400 and "not valid json" in bad.json()["detail"]
    many = client.post(
        "/api/runs",
        files=product,
        data={"persona_queries": "\n".join(f"q{i}" for i in range(60))},
    )
    assert many.status_code == 400 and "At most 50" in many.json()["detail"]


def test_create_run_needs_uploaded_product_and_reference_when_switched_on(
    client: TestClient,
) -> None:
    # With nothing uploaded the configured persona, product and reference are used.
    defaults = client.post("/api/runs", data={"use_reference": "true"})
    assert defaults.status_code == 200, defaults.text
    assert defaults.json()["state"]["sources"] == {
        "persona": "sample",
        "product": "sample",
        "reference": "sample",
        "reference_guide": "default",
        "custom_metrics": "none",
    }


def test_document_reference_with_default_or_typed_instructions(
    client: TestClient, config_path: Path
) -> None:
    # tool definitions are optional reference content: no profile demands them
    without_context = client.post(
        "/api/runs",
        files={"product": ("p.yaml", CHATBOT_YAML), "reference": ("policy.yaml", POLICY_DOCS)},
        data={"use_reference": "true"},
    )
    assert without_context.status_code == 200, without_context.text
    files = {"product": ("p.yaml", CHATBOT_YAML), "reference": ("policy.yaml", POLICY_DOCS_AGENT)}
    response = client.post("/api/runs", files=files, data={"use_reference": "true"})
    assert response.status_code == 200, response.text
    state = response.json()["state"]
    assert state["sources"]["reference"] == "uploaded: policy.yaml"
    assert state["sources"]["reference_guide"] == "default"
    settings = load_config(config_path, env={})
    from synthetic_user.storage.json_store import JsonArtifactStore

    workspace = Workspace(settings, JsonArtifactStore(settings.paths.artifacts_dir))
    inputs = workspace.load_inputs(state["run_id"])
    assert inputs.reference is not None and inputs.reference.kind == "document_collection"
    assert inputs.reference.instructions is None

    typed = client.post(
        "/api/runs",
        files=files,
        data={"use_reference": "true", "reference_instructions": "  Amounts are exact.  "},
    )
    assert typed.status_code == 200, typed.text
    typed_state = typed.json()["state"]
    assert typed_state["sources"]["reference_guide"] == "typed in the UI"
    typed_inputs = workspace.load_inputs(typed_state["run_id"])
    assert typed_inputs.reference is not None
    assert typed_inputs.reference.instructions_text() == "Amounts are exact."
    assert typed_inputs.reference.reference_id != inputs.reference.reference_id
    both = client.post(
        "/api/runs",
        files={**files, "reference_guide": ("g.md", GUIDE_MD)},
        data={"use_reference": "true", "reference_instructions": "typed"},
    )
    assert both.status_code == 400 and "not both" in both.json()["detail"]


# --- contract ---------------------------------------------------------------------------------


def test_contract_request(client: TestClient) -> None:
    run_id = _run(client)
    bad = client.post(f"/api/runs/{run_id}/contract", json={"url": "ftp://x"})
    assert bad.status_code == 400 and "http(s)" in bad.json()["detail"]
    ok = client.post(f"/api/runs/{run_id}/contract", json={"url": "https://nl2sql.example.com"})
    assert ok.status_code == 200
    contract = ok.json()["contract"]
    assert contract["mock"] is True
    assert contract["product_id"] == "sample_nl2sql"
    assert contract["ask"]["path"] == "/v1/ask"
    assert ok.json()["state"]["contract"]["product_url"] == "https://nl2sql.example.com"
    assert ok.json()["state"]["connection"] is None


# --- real product connection: URL + uploaded contract ----------------------------------------


def _connect(client: TestClient, run_id: str, contract: bytes, url: str) -> Any:
    return client.post(
        f"/api/runs/{run_id}/connection",
        files={"contract": ("contract.yaml", contract)},
        data={"url": url},
    )


def test_product_template_is_a_valid_product(client: TestClient) -> None:
    template = client.get("/api/product-template")
    assert template.status_code == 200 and "typical_user_questions" in template.text
    preview = client.post("/api/preview/product", files={"file": ("p.yaml", template.content)})
    assert preview.status_code == 200, preview.text
    assert preview.json()["parsed"]["data_sources"][0]["name"] == "Complaints"


def test_contract_template_is_a_valid_contract(client: TestClient) -> None:
    template = client.get("/api/contract-template")
    assert template.status_code == 200 and "response_mapping" in template.text
    run_id = _run(client)
    ok = _connect(client, run_id, template.content, "https://product.example.com/v1/ask")
    assert ok.status_code == 200, ok.text


def test_connection_validates_and_hides_header_values(client: TestClient) -> None:
    run_id = _run(client)
    client.post(f"/api/runs/{run_id}/contract", json={"url": "https://mock.example.com"})

    no_url = _connect(client, run_id, CONTRACT_YAML, "")
    assert no_url.status_code == 400 and "product URL" in no_url.json()["detail"]
    bad_url = _connect(client, run_id, CONTRACT_YAML, "ftp://x")
    assert bad_url.status_code == 400 and "http(s)" in bad_url.json()["detail"]
    no_mapping = _connect(client, run_id, b"method: POST\n", "https://p.example.com")
    assert no_mapping.status_code == 400 and "response_mapping" in no_mapping.json()["detail"]

    literal = CONTRACT_YAML.replace(b"${PRODUCT_API_TOKEN}", TOKEN.encode())
    ok = _connect(client, run_id, literal, "https://p.example.com/ask")
    assert ok.status_code == 200, ok.text
    state = ok.json()["state"]
    assert state["contract"] is None  # the mock contract is replaced
    assert state["connection"]["product_url"] == "https://p.example.com/ask"
    assert state["connection"]["header_names"] == ["Authorization"]
    assert TOKEN not in ok.text and TOKEN not in client.get(f"/api/runs/{run_id}").text

    off = client.delete(f"/api/runs/{run_id}/connection")
    assert off.status_code == 200 and off.json()["state"]["connection"] is None


def test_execute_through_connected_product(config_path: Path) -> None:
    sent: list[HttpRequest] = []

    async def transport(request: HttpRequest) -> HttpResult:
        sent.append(request)
        body = {"data": {"answer": "Travel spend was 1.2M USD.", "sql": "SELECT 1"}}
        return HttpResult(200, json.dumps(body).encode())

    app = create_app(
        load_config(config_path, env={}), env={"PRODUCT_API_TOKEN": TOKEN}, transport=transport
    )
    client = TestClient(app)
    run_id = _run(client)
    assert _connect(client, run_id, CONTRACT_YAML, "https://p.example.com/ask").status_code == 200
    body = _steps(client, run_id, "reference", "scenarios", "questions", "execute")

    assert body["detail"]["product"] == "http_json (https://p.example.com/ask)"
    assert sent and all(r.url == "https://p.example.com/ask" for r in sent)
    assert sent[0].headers["Authorization"] == f"Bearer {TOKEN}"
    asked = [json.loads(r.body or b"{}")["question"] for r in sent]
    rows = [r for r in body["rows"] if r["question_id"]]
    # clarification_policy "assume": the product receives the question plus a hidden
    # single-turn instruction; stored rows and the run log show only the question.
    assert {a.split("\n\nInternal execution instruction", 1)[0] for a in asked} == {
        r["question"] for r in rows
    }
    assert all("Internal execution instruction" in a for a in asked)
    assert all("Internal execution instruction" not in r["question"] for r in rows)
    assert all(r["product_outcome"] == "answered" for r in rows)
    assert all(r["artifacts"] == "sql:\nSELECT 1" for r in rows)
    assert TOKEN not in json.dumps(body)

    # run log (D202): the exact request body + reply per question, never header values
    artifacts_dir = load_config(config_path, env={}).paths.artifacts_dir
    log = (artifacts_dir / "runs" / run_id / "run.log").read_text(encoding="utf-8")
    assert TOKEN not in log
    assert "Internal execution instruction" not in log
    assert log.count("PRODUCT HTTP") == len(rows)
    assert "POST https://p.example.com/ask · headers: Accept, Authorization, Content-Type" in log
    assert ">>> RESPONSE (HTTP 200)" in log and "Travel spend was 1.2M USD." in log
    for row in rows:
        assert f'"question": "{row["question"]}"' in log  # the request body as sent


LOGIN_CONTRACT_YAML = CONTRACT_YAML.replace(
    b'headers: {Authorization: "Bearer ${PRODUCT_API_TOKEN}"}',
    b'auth: {url: "https://login.example.com/ssoi/signin"}\n'
    b'headers: {Authorization: "Bearer ${BLUE_TOKEN}"}',
)
PASSWORD = "pa55-very-secret"


def test_product_login_is_checked_kept_in_memory_and_used_for_execute(
    config_path: Path,
) -> None:
    """D263: wrong credentials are reported at login; the right ones are never written to the
    run folder or the log, and execute sends the token from the login."""
    sent: list[HttpRequest] = []

    async def transport(request: HttpRequest) -> HttpResult:
        sent.append(request)
        body = {"data": {"answer": "Travel spend was 1.2M USD.", "sql": "SELECT 1"}}
        return HttpResult(200, json.dumps(body).encode())

    async def login(request: LoginRequest) -> LoginResult:
        ok = dict(request.form) == {"userid": "tester", "pwd": PASSWORD}
        return LoginResult(200 if ok else 401, {"bluetoken": "LOGIN-TOKEN"} if ok else {})

    app = create_app(
        load_config(config_path, env={}), env={}, transport=transport, login_transport=login
    )
    client = TestClient(app)
    run_id = _run(client)
    connected = _connect(client, run_id, LOGIN_CONTRACT_YAML, "https://p.example.com/ask")
    assert connected.status_code == 200, connected.text
    assert connected.json()["state"]["connection"]["auth_url"] == (
        "https://login.example.com/ssoi/signin"
    )
    _steps(client, run_id, "reference", "scenarios", "questions")
    no_login = client.post(f"/api/runs/{run_id}/steps/execute", json={})
    assert no_login.status_code == 400 and "user ID and password" in no_login.json()["detail"]

    wrong = client.post(
        f"/api/runs/{run_id}/product-login", json={"user": "tester", "password": "nope"}
    )
    assert wrong.status_code == 400 and "check the user ID and password" in wrong.text
    assert client.get(f"/api/runs/{run_id}").json()["product_login"] is None

    right = client.post(
        f"/api/runs/{run_id}/product-login", json={"user": "tester", "password": PASSWORD}
    )
    assert right.status_code == 200, right.text
    assert right.json()["product_login"]["user"] == "tester"
    assert client.get(f"/api/runs/{run_id}").json()["product_login"] == {
        "user": "tester",
        "url": "https://login.example.com/ssoi/signin",
    }
    body = _steps(client, run_id, "execute")
    assert sent and all(r.headers["Authorization"] == "Bearer LOGIN-TOKEN" for r in sent)
    assert all(r["product_outcome"] == "answered" for r in body["rows"] if r["question_id"])

    run_dir = load_config(config_path, env={}).paths.artifacts_dir / "runs" / run_id
    for path in run_dir.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            assert PASSWORD not in text and "LOGIN-TOKEN" not in text, path
    assert PASSWORD not in client.get(f"/api/runs/{run_id}").text

    out = client.delete(f"/api/runs/{run_id}/product-login")
    assert out.status_code == 200
    assert client.get(f"/api/runs/{run_id}").json()["product_login"] is None


# --- pipeline through the API -------------------------------------------------------------------


def test_full_flow_with_mock_product_fills_one_csv(client: TestClient, tmp_path: Path) -> None:
    run_id = _run(client)
    client.post(f"/api/runs/{run_id}/contract", json={"url": "https://nl2sql.example.com"})

    after_scenarios = _steps(client, run_id, "reference", "scenarios")
    assert len(after_scenarios["rows"]) == 3
    assert all(r["scenario_id"] and not r["question_id"] for r in after_scenarios["rows"])
    sheet = json.loads(after_scenarios["rows"][0]["reference_spec"])
    assert "employees (full_name)" in sheet["items"]
    assert after_scenarios["detail"]["reference_packs"] == 3
    assert [p["pack_id"] for p in after_scenarios["reference_packs"]] == [
        "RP_SCN_001",
        "RP_SCN_002",
        "RP_SCN_003",
    ]

    after_questions = _steps(client, run_id, "questions")
    assert all(r["question"] for r in after_questions["rows"])

    after_execute = _steps(client, run_id, "execute")
    by_outcome = {r["product_outcome"]: r for r in after_execute["rows"]}
    assert set(by_outcome) == {"answered", "clarification", "denied"}
    assert "JOIN employees" in by_outcome["answered"]["artifacts"]
    assert by_outcome["denied"]["product_message"] == "Forecasting is not supported yet."
    assert after_execute["detail"]["product"] == "mock (contract)"

    final = _steps(client, run_id, "evaluate")
    verdicts = sorted(r["final_verdict"] or "-" for r in final["rows"])
    # the substantive denial is judged; the unresolved clarification is recorded only
    assert verdicts == ["fail", "pass", "recorded_only"]
    failed = next(r for r in final["rows"] if r["final_verdict"] == "fail")
    assert failed["bug_ids"] == "BUG_001"
    assert (failed["semantic_correctness"], failed["rules_adherence"]) == ("1", "0")
    assert failed["response_classification"] == "answered"
    denied = next(r for r in final["rows"] if r["product_outcome"] == "denied")
    assert denied["response_classification"] == "unable_to_answer"
    assert (denied["semantic_correctness"], denied["semantic_correctness_status"]) == (
        "",
        "not_applicable",
    )
    assert final["detail"]["accuracy"] == final["detail"]["task_success_rate"] == 0.5
    # app.fake.yaml turns categorisation off (its static script cannot know the bug ids)
    assert final["issue_summary"] is None and "issue_summary.json" not in final["artifacts"]
    stored = {
        "created_at": "2026-11-25T00:00:00Z",
        "status": "complete",
        "bugs": 1,
        "batches": 1,
        "categories": [
            {
                "category_id": "CAT_001",
                "name": "Wrong answers",
                "description": "Answers do not match the request.",
                "bug_ids": ["BUG_001"],
                "severity": "high",
                "question_ids": [failed["question_id"]],
            }
        ],
    }
    (tmp_path / "artifacts" / "runs" / run_id / "issue_summary.json").write_text(
        json.dumps(stored), encoding="utf-8"
    )
    shown = client.get(f"/api/runs/{run_id}").json()["issue_summary"]
    assert shown["categories"][0]["bug_ids"] == ["BUG_001"] and shown["status"] == "complete"
    assert final["kpis"]["judged"] == 2 and final["kpis"]["new_bugs"] == 1
    assert final["metric_config"]["selected_metric_ids"] == final["metric_ids"]
    assert {"kpis.json", "kpis.csv"} <= set(final["artifacts"])
    assert client.get(f"/api/runs/{run_id}/artifacts/kpis.csv").status_code == 200
    assert final["state"]["steps_done"] == [
        "reference",
        "scenarios",
        "questions",
        "execute",
        "evaluate",
    ]

    download = client.get(f"/api/runs/{run_id}/results.csv")
    assert download.status_code == 200
    rows = list(csv.DictReader(io.StringIO(download.text)))
    assert list(rows[0]) == columns_for(final["metric_ids"]) == final["columns"]
    assert [r["question_id"] for r in rows] == [r["question_id"] for r in final["rows"]]
    assert {"results.csv", "evaluations.json", "ui_state.json"} <= set(final["artifacts"])
    assert client.get(f"/api/runs/{run_id}/artifacts/evaluations.json").status_code == 200


def test_rerunning_a_step_resets_later_steps(client: TestClient) -> None:
    run_id = _run(client)
    _steps(client, run_id, "reference", "scenarios", "questions", "execute", "evaluate")
    body = _steps(client, run_id, "questions")
    assert body["state"]["steps_done"] == ["reference", "scenarios", "questions"]
    assert all(not r["product_outcome"] for r in body["rows"])


def test_execute_without_contract_uses_fixture_product(client: TestClient) -> None:
    run_id = _run(client)
    body = _steps(client, run_id, "reference", "scenarios", "questions", "execute")
    assert body["detail"]["product"] == "fixture"
    assert {r["product_outcome"] for r in body["rows"]} == {
        "answered",
        "clarification",
        "denied",
    }


def test_any_product_runs_without_reference(client: TestClient) -> None:
    """No profile: a non-SQL product without reference data is a normal ungrounded run."""
    response = client.post(
        "/api/runs",
        files={"product": ("p.yaml", CHATBOT_YAML)},
        data={"use_reference": "false", "selected_metrics": ["relevance", "faithfulness"]},
    )
    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    ("data", "files"),
    [
        ({"evaluation_profile": "agent"}, {}),
        ({"agent_metrics": ["relevance"]}, {}),
        ({}, {"golden_set": ("g.csv", b"Question\nq\n")}),
    ],
)
def test_profile_era_fields_are_refused_with_a_migration_message(
    client: TestClient, data: dict[str, Any], files: dict[str, Any]
) -> None:
    response = client.post(
        "/api/runs", files={"product": ("p.yaml", PRODUCT_YAML), **files}, data=data
    )
    assert response.status_code == 400
    assert "Evaluation profiles were removed" in response.json()["detail"]


def test_evaluation_tab_payload_is_frozen_and_drives_the_steps(client: TestClient) -> None:
    response = client.post(
        "/api/runs",
        files={
            "product": ("p.yaml", PRODUCT_YAML),
            "custom_metrics": ("metrics.csv", b"Metric,Definition\nTone,Polite and brief\n"),
        },
        data={
            "selected_metrics": ["relevance", "context_recall", "schema_faithfulness"],
            "custom_metrics_text": "- Workflow adherence: follows the documented steps",
            "scenario_count": "2",
            "questions_per_scenario": "1",
            "question_complexity": "simple",
        },
    )
    assert response.status_code == 200, response.text
    state = response.json()["state"]
    selection = state["metric_selection"]
    assert selection["selected_metrics"] == ["relevance", "context_recall", "schema_faithfulness"]
    assert [(c["text"], c["provenance"]) for c in selection["custom_inputs"]] == [
        ("Workflow adherence: follows the documented steps", "free text item 1"),
        ("Metric: Tone; Definition: Polite and brief", "metrics.csv: row 2"),
    ]
    assert (state["scenario_count"], state["question_count"]) == (2, 1)
    assert state["sources"]["custom_metrics"] == "uploaded: metrics.csv"
    # counts are run selections: a step request may not override them
    early = client.post(f"/api/runs/{state['run_id']}/steps/scenarios", json={"count": 5})
    assert early.status_code == 422


def test_evaluation_is_a_draft_until_locked_and_editable_until_scenarios(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/runs",
        files={
            "product": ("p.yaml", PRODUCT_YAML),
            "custom_metrics": ("metrics.csv", b"Metric,Definition\nTone,Polite and brief\n"),
        },
        data={"selected_metrics": ["relevance"], "use_reference": "false"},
    )
    state = response.json()["state"]
    run_id = state["run_id"]
    assert state["evaluation_locked"] is False
    refused = client.post(f"/api/runs/{run_id}/steps/scenarios", json={})
    assert refused.status_code == 400 and "Lock the evaluation" in refused.json()["detail"]

    # a draft save replaces the selection; the saved workbook is kept without a new upload
    draft = _lock(
        client,
        run_id,
        selected_metrics=["relevance", "correctness"],
        custom_metrics_text="- Brevity: answers in at most three sentences",
        scenario_count="1",
        questions_per_scenario="1",
        question_complexity="simple",
        lock="false",
    )
    assert draft["evaluation_locked"] is False
    assert draft["metric_selection"]["selected_metrics"] == [
        "relevance",
        "correctness",
    ]
    assert [c["provenance"] for c in draft["metric_selection"]["custom_inputs"]] == [
        "free text item 1",
        "metrics.csv: row 2",
    ]
    assert (draft["scenario_count"], draft["question_count"]) == (1, 1)
    assert draft["question_complexity"] == "simple"

    # remove the workbook and lock
    locked = _lock(client, run_id, selected_metrics=["relevance"], remove_custom_metrics="true")
    assert locked["evaluation_locked"] is True
    assert locked["metric_selection"]["custom_inputs"] == []
    assert locked["sources"]["custom_metrics"] == "none"
    again = client.post(f"/api/runs/{run_id}/evaluation", data={"selected_metrics": ["mrr"]})
    assert again.status_code == 400 and "evaluation is locked" in again.json()["detail"]

    # unlock is allowed before scenarios, refused after (the metric config is frozen)
    unlocked = client.delete(f"/api/runs/{run_id}/evaluation/lock")
    assert unlocked.status_code == 200 and unlocked.json()["state"]["evaluation_locked"] is False
    _lock(client, run_id, selected_metrics=["relevance"])
    _steps(client, run_id, "scenarios")
    late = client.delete(f"/api/runs/{run_id}/evaluation/lock")
    assert late.status_code == 400 and "start a new run" in late.json()["detail"]


def test_runs_saved_before_the_lock_button_stay_locked(
    client: TestClient, config_path: Path
) -> None:
    run_id = _run(client, grounded=False)
    path = load_config(config_path).paths.artifacts_dir / "runs" / run_id / "ui_state.json"
    data = json.loads(path.read_text())
    data.pop("evaluation_locked")
    path.write_text(json.dumps(data))
    assert client.get(f"/api/runs/{run_id}").json()["state"]["evaluation_locked"] is True


@pytest.mark.parametrize(
    ("metric", "message"),
    [
        ("completion", "'completion' was replaced by correctness"),
        ("tool_selection", "'tool_selection' was replaced by tool_correctness"),
        ("bleu", "unknown built-in metric 'bleu'"),
    ],
)
def test_unknown_or_legacy_metric_ids_are_refused(
    client: TestClient, metric: str, message: str
) -> None:
    response = client.post(
        "/api/runs",
        files={"product": ("p.yaml", PRODUCT_YAML)},
        data={"selected_metrics": [metric]},
    )
    assert response.status_code == 400 and message in response.json()["detail"]


def test_custom_metric_workbook_preview_reports_bad_rows(client: TestClient) -> None:
    content = b"Name,Definition\nTone,Polite\n,\n\nGrounding,Uses only sources\n"
    preview = client.post("/api/preview/custom_metrics", files={"file": ("m.csv", content)})
    assert preview.status_code == 200, preview.text
    parsed = preview.json()["parsed"]
    assert [m["provenance"] for m in parsed["metrics"]] == [
        "m.csv: row 2",
        "m.csv: row 5",
    ]
    assert parsed["errors"][0]["reason"] == "blank row(s) inside the metric table were skipped"


CONTEXT_CONTRACT = (
    CONTRACT_YAML
    + b"""  context: {path: data.chunks, chunk_id: id, text: text, rank: rank}
"""
)


def test_context_source_must_match_the_contract(client: TestClient) -> None:
    response = client.post(
        "/api/runs",
        files={"product": ("p.yaml", PRODUCT_YAML)},
        data={"selected_metrics": ["context_precision"]},
    )
    run_id = response.json()["state"]["run_id"]

    def connect(contract: bytes, source: str) -> Any:
        return client.post(
            f"/api/runs/{run_id}/connection",
            files={"contract": ("c.yaml", contract)},
            data={"url": "https://p.example.com/ask", "context_source": source},
        )

    mismatch = connect(CONTRACT_YAML, "response_field")
    assert mismatch.status_code == 400 and "response_mapping.context" in mismatch.json()["detail"]
    api = connect(CONTEXT_CONTRACT, "context_api")
    assert api.status_code == 400 and "context_api section" in api.json()["detail"]
    ok = connect(CONTEXT_CONTRACT, "response_field")
    assert ok.status_code == 200, ok.text
    assert ok.json()["state"]["connection"]["context_source"] == "response_field"
    both = (
        CONTEXT_CONTRACT
        + b"""context_api:
  url: https://p.example.com/context/{correlation_id}
  context: {path: chunks, text: text}
"""
    )
    refused = connect(both, "context_api")
    assert refused.status_code == 400 and "choose ONE context source" in refused.json()["detail"]


def test_ungrounded_run_has_no_reference_pack(client: TestClient) -> None:
    run_id = _run(client, grounded=False)
    state = client.get(f"/api/runs/{run_id}").json()["state"]
    assert state["sources"]["reference"] == "off"
    body = _steps(client, run_id, "scenarios", "questions")
    assert body["rows"] and all(r["mode"] == "ungrounded" for r in body["rows"])
    assert body["reference_packs"] == []
    assert all(r["reference_spec"] == "" for r in body["rows"])
    assert all("C1 (" in r["success_criteria"] for r in body["rows"] if r["question_id"])
    assert all(r["question"] for r in body["rows"])


def test_step_order_and_bad_ids(client: TestClient) -> None:
    run_id = _run(client)
    early = client.post(f"/api/runs/{run_id}/steps/questions", json={})
    assert early.status_code == 400
    assert early.json()["detail"] == "Run the 'scenarios' step before 'questions'"
    assert client.post(f"/api/runs/{run_id}/steps/bogus", json={}).status_code == 422
    assert client.get("/api/runs/not-a-run").status_code == 400
    assert client.get("/api/runs/RUN_20200101_000000_abcd").status_code == 404
    assert client.get(f"/api/runs/{run_id}/artifacts/..%2Fsecret").status_code in (400, 404)
    assert client.get(f"/api/runs/{run_id}/artifacts/nope.json").status_code == 400


def test_edit_reference_pack(client: TestClient) -> None:
    run_id = _run(client)
    url = f"/api/runs/{run_id}/reference_packs/RP_SCN_001"
    draft = {"tables": [{"table": "employees", "columns": ["full_name"], "why": "ranking"}]}
    early = client.put(url, json=draft)
    assert early.status_code == 400 and "before editing" in early.json()["detail"]

    _steps(client, run_id, "reference", "scenarios", "questions")
    bad = client.put(url, json={"tables": [{"table": "ghost", "why": "y"}]})
    assert bad.status_code == 400 and "unknown table 'ghost'" in bad.json()["detail"]
    empty = client.put(url, json={"tables": []})
    assert empty.status_code == 422
    wrong_kind = client.put(url, json={"documents": [{"name": "Hotel policy", "why": "y"}]})
    assert wrong_kind.status_code == 400 and "does not fit" in wrong_kind.json()["detail"]

    ok = client.put(url, json=draft)
    assert ok.status_code == 200, ok.text
    body = ok.json()
    assert body["pack"]["edited"] is True
    assert body["state"]["steps_done"] == ["reference", "scenarios"]  # questions are stale
    assert all(not r["question_id"] for r in body["rows"])
    sheet = json.loads(body["rows"][0]["reference_spec"])
    assert sheet["items"] == ["employees (full_name)"]
    missing = client.put(f"/api/runs/{run_id}/reference_packs/RP_SCN_009", json=draft)
    assert missing.status_code == 404


def test_evaluation_guidance_is_editable_any_time_and_used_by_evaluate(
    client: TestClient,
) -> None:
    run_id = _run(client)  # evaluation already locked
    url = f"/api/runs/{run_id}/evaluation-guidance"
    typed = client.post(url, data={"guidance_text": "  Approved: tenant filters.  "})
    assert typed.status_code == 200, typed.text
    body = typed.json()
    assert body["evaluation_guidance"]["text"] == "Approved: tenant filters."
    # structured by ONE call when saved: verbatim items with ids, shown back to the UI
    assert body["evaluation_guidance"]["items"] == [
        {
            "guidance_id": "G1",
            "type": "exception",
            "metrics": [],
            "text": "Approved: tenant filters.",
            "location": "typed in the UI line 1",
        }
    ]
    assert body["state"]["sources"]["evaluation_guidance"] == "typed in the UI"
    both = client.post(url, data={"guidance_text": "x"}, files={"guidance_file": ("g.md", b"y")})
    assert both.status_code == 400 and "not more" in both.text
    bad = client.post(url, files={"guidance_file": ("g.yaml", b"a: [b")})
    assert bad.status_code == 400 and "not valid YAML" in bad.text
    yaml_file = client.post(url, files={"guidance_file": ("g.yaml", b"exceptions: [tenant]\n")})
    guidance = yaml_file.json()["evaluation_guidance"]
    assert guidance["source"] == "g.yaml" and guidance["text"] == "exceptions: [tenant]"
    final = _steps(client, run_id, "scenarios", "questions", "execute", "evaluate")
    assert {e["evaluation_guidance_sha256"] for e in final["evaluations"]} == {guidance["sha256"]}
    removed = client.post(url, data={"remove": "true"}).json()
    assert removed["evaluation_guidance"] is None
    assert removed["state"]["sources"]["evaluation_guidance"] == "none"


def test_ui_has_the_evaluation_guidance_controls(client: TestClient) -> None:
    page = client.get("/").text
    script = client.get("/static/app.js").text
    for element in ("guidance-text", "guidance-file", "guidance-status", "save-guidance"):
        assert f'id="{element}"' in page and f"#{element}" in script, element
    assert "/evaluation-guidance" in script


# --- node-level evaluation + RCA (D266) ---------------------------------------------------------

NODE_INFO = """
product: sample
trace_api:
  eval_url: "http://127.0.0.1:9/sessions/{session_id}/eval"
  raw_url: "http://127.0.0.1:9/sessions/{session_id}?view=raw"
  timeout_seconds: 5
nodes:
  - id: sql_generation
    name: SQL generation
    purpose: writes SQL
    final_answer_metrics: [semantic_correctness]
"""


def test_node_evaluation_is_optional_and_never_changes_answer_results(client: TestClient) -> None:
    run_id = _run(client)
    client.post(f"/api/runs/{run_id}/contract", json={"url": "https://nl2sql.example.com"})
    before = _steps(client, run_id, "reference", "scenarios", "questions", "execute", "evaluate")
    # off by default: nothing extra is produced or shown
    assert before["state"]["node_evaluation"] is False
    assert before["node_evaluation"] is None and before["rca"] is None
    assert client.post(f"/api/runs/{run_id}/node-evaluation").status_code == 400
    # turning it on needs valid node information
    refused = client.post(f"/api/runs/{run_id}/nodes", data={"enabled": "true"})
    assert refused.status_code == 400 and "node information" in refused.text
    bad = client.post(f"/api/runs/{run_id}/nodes", data={"enabled": "true", "node_text": "x: ["})
    assert bad.status_code >= 400
    on = client.post(f"/api/runs/{run_id}/nodes", data={"enabled": "true", "node_text": NODE_INFO})
    assert on.status_code == 200 and on.json()["state"]["node_evaluation"] is True
    assert "sql_generation" in on.json()["node_catalog_text"]

    # the trace API is unreachable here: recorded per question, the call still succeeds
    nodes = client.post(f"/api/runs/{run_id}/node-evaluation").json()
    report = nodes["node_evaluation"]
    assert report["questions"] and all(
        q["trace_status"] == "unavailable" for q in report["questions"]
    )
    assert nodes["rows"] == before["rows"] and nodes["kpis"] == before["kpis"]
    rca = client.post(f"/api/runs/{run_id}/rca").json()["rca"]
    assert rca["results"] and all(r["status"] == "failed" for r in rca["results"])
    # run.log covers node evaluation and RCA like the other steps
    log = client.get(f"/api/runs/{run_id}/artifacts/run.log").text
    assert "step node_evaluation STARTED" in log and "step rca STARTED" in log
    assert "NODE API" in log and "GET http://127.0.0.1:9/sessions/" in log  # the failed fetch
    assert "NODE EVALUATION TRACE" in log and "NO NODE TRACE - not judged" in log
    # the node contract is fixed (and logged) before any trace is fetched (D274)
    assert "NODE CONTRACT" in log and log.index("NODE CONTRACT") < log.index("NODE API")
    progress = client.get(f"/api/runs/{run_id}/artifacts/node_evaluation.progress.json")
    assert progress.status_code == 400 and "No artifact" in progress.text  # removed when done
    assert client.get(f"/api/runs/{run_id}/artifacts/node_evaluation.json").status_code == 200
    assert "(attempt 3)" in log  # a refused connection is retried (api_retries: 2)
    assert "RCA TRACE" in log and "not analysed: raw log unavailable" in log

    # the Evaluate step (and so Run all) never runs node evaluation, even with the toggle on;
    # a new evaluation drops the node results and RCA of the previous one
    again = _steps(client, run_id, "evaluate")
    assert "node_evaluation_questions" not in again["detail"]
    assert again["rca"] is None and again["node_evaluation"] is None
    # off again: the information is kept, results stay as they are
    off = client.post(f"/api/runs/{run_id}/nodes", data={"enabled": "false"}).json()
    assert off["state"]["node_evaluation"] is False and off["node_catalog_text"]
    assert client.get("/api/node-template").status_code == 200


def test_node_information_file_upload(client: TestClient) -> None:
    """The shipped file next to the product adapter uploads as the run's node information."""
    run_id = _run(client)
    shipped = (REPO_ROOT / "config" / "products" / "generate_sql.nodes.yaml").read_bytes()
    body = client.post(
        f"/api/runs/{run_id}/nodes",
        data={"enabled": "true"},
        files={"node_file": ("generate_sql.nodes.yaml", shipped)},
    ).json()
    assert body["state"]["node_evaluation"] is True
    assert body["node_catalog_text"] == shipped.decode("utf-8")


NODE_INSTRUCTIONS = """
product: sample
nodes:
  - id: sql_generation
    name: SQL generation
    purpose: writes SQL
"""


def test_node_api_is_connected_like_the_product_and_node_columns_are_opt_in(
    client: TestClient,
) -> None:
    run_id = _run(client)
    client.post(f"/api/runs/{run_id}/contract", json={"url": "https://nl2sql.example.com"})
    _steps(client, run_id, "reference", "scenarios", "questions", "execute", "evaluate")
    on = client.post(
        f"/api/runs/{run_id}/nodes", data={"enabled": "true", "node_text": NODE_INSTRUCTIONS}
    )
    assert on.status_code == 200
    # instructions alone are not enough: the node API must be connected
    refused = client.post(f"/api/runs/{run_id}/node-evaluation")
    assert refused.status_code == 400 and "Product connection" in refused.text
    # the example contract has paths: the URL field is required
    assert client.post(f"/api/runs/{run_id}/node-connection", data={"url": ""}).status_code == 400
    connected = client.post(
        f"/api/runs/{run_id}/node-connection", data={"url": "http://127.0.0.1:9"}
    ).json()["state"]["node_connection"]
    assert connected["eval_url"].startswith("http://127.0.0.1:9/sessions/{session_id}/eval")
    # the example contract fetches traces in batches (POST, several session ids per call)
    assert connected["batch_url"] == "http://127.0.0.1:9/sessions/eval/batch"
    assert connected["batch_size"] == 5
    client.post(f"/api/runs/{run_id}/node-evaluation")
    log = client.get(f"/api/runs/{run_id}/artifacts/run.log").text
    assert "POST http://127.0.0.1:9/sessions/eval/batch" in log and '"session_ids"' in log
    custom = b'eval_url: "http://x:1/t/{session_id}"\n'
    state = client.post(
        f"/api/runs/{run_id}/node-connection",
        data={"url": "http://127.0.0.1:9"},
        files={"contract": ("api.yaml", custom)},
    ).json()["state"]
    assert state["node_connection"]["eval_url"] == "http://127.0.0.1:9/t/{session_id}"
    assert state["node_connection"]["raw_url"] is None

    body = client.post(f"/api/runs/{run_id}/node-evaluation").json()
    assert [k for k, _ in body["node_columns"]][:2] == ["node_trace", "root_cause_node"]
    assert all(r["node_trace"].startswith("unavailable") for r in body["node_rows"].values())
    # no raw_url in this contract: RCA explains itself
    assert "raw_url" in client.post(f"/api/runs/{run_id}/rca").text
    # results.csv is unchanged by default; node columns only with nodes=true
    plain = client.get(f"/api/runs/{run_id}/results.csv").text
    with_nodes = client.get(f"/api/runs/{run_id}/results.csv?nodes=true").text
    assert "node_trace" not in plain.splitlines()[0]
    assert with_nodes.splitlines()[0].startswith(plain.splitlines()[0])
    assert with_nodes.splitlines()[0].endswith("node_sql_generation_reason")
    assert len(with_nodes.splitlines()) == len(plain.splitlines())
    gone = client.delete(f"/api/runs/{run_id}/node-connection").json()["state"]
    assert gone["node_connection"] is None
    assert client.get("/api/node-api-template").status_code == 200


def test_results_download_as_excel_with_and_without_node_details(client: TestClient) -> None:
    run_id = _run(client)
    client.post(f"/api/runs/{run_id}/contract", json={"url": "https://nl2sql.example.com"})
    _steps(client, run_id, "reference", "scenarios", "questions", "execute", "evaluate")
    plain = client.get(f"/api/runs/{run_id}/results.xlsx")
    assert plain.status_code == 200 and plain.content[:2] == b"PK"
    assert "spreadsheetml" in plain.headers["content-type"]
    rows = read_rows(
        plain.content, source_name="r.xlsx", max_rows=500, max_uncompressed_bytes=10**7
    )
    csv_header = client.get(f"/api/runs/{run_id}/results.csv").text.splitlines()[0].split(",")
    assert list(rows[0].cells) == csv_header and {r.sheet for r in rows} == {"Results"}
    # node details: refused until node evaluation ran, then node columns + a Node accuracy sheet
    assert client.get(f"/api/runs/{run_id}/results.xlsx?nodes=true").status_code == 400
    client.post(f"/api/runs/{run_id}/nodes", data={"enabled": "true", "node_text": NODE_INFO})
    client.post(f"/api/runs/{run_id}/node-evaluation")
    nodes = client.get(f"/api/runs/{run_id}/results.xlsx?nodes=true")
    rows = read_rows(
        nodes.content, source_name="r.xlsx", max_rows=500, max_uncompressed_bytes=10**7
    )
    header = next(r.cells for r in rows if r.sheet == "Results" and r.row_number == 1)
    assert header[: len(csv_header)] == tuple(csv_header) and "node_trace" in header
    assert any(r.sheet == "Node accuracy" and "sql_generation" in r.cells for r in rows)
    sheets = {r.sheet for r in rows}
    assert {"Node requirements", "Node checks", "Node review"} <= sheets  # node score audit trail
