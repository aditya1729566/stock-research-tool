import importlib
import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("NEWS_EMAIL_ENABLED", "false")
    import main

    main = importlib.reload(main)
    main.DATABASE_PATH = tmp_path / "test.db"
    main.GROQ_API_KEY = "test-key"
    main.FINNHUB_API_KEY = ""
    main.init_database()
    return TestClient(main.app), main


def register(client):
    response = client.post("/api/auth/register", json={"email": "a@example.com", "password": "password123"})
    assert response.status_code == 200
    return response


def test_auth_watchlist_and_reports(client, monkeypatch):
    api, main = client

    async def fake_cik(ticker):
        return "0000000001"

    async def fake_submissions(cik):
        return {"entityName": "Example Corp", "sicDescription": "Testing", "filings": {"recent": {"form": [], "filingDate": [], "accessionNumber": [], "primaryDocument": []}}}

    monkeypatch.setattr(main, "get_cik", fake_cik)
    monkeypatch.setattr(main, "get_submissions", fake_submissions)

    register(api)
    response = api.post("/api/watchlist", json={"ticker": "EXM"})
    assert response.status_code == 200
    assert api.get("/api/watchlist").json()["items"][0]["ticker"] == "EXM"

    report = {
        "companyName": "Example Corp",
        "ticker": "EXM",
        "docType": "10-K",
        "filingDate": "2026-01-01",
        "sourceMetadata": {"accessionNumber": "1"},
    }
    saved = api.post("/api/reports", json={"report": report})
    assert saved.status_code == 200
    report_id = saved.json()["id"]
    assert api.get(f"/api/reports/{report_id}").json()["report"]["ticker"] == "EXM"
    assert api.delete(f"/api/reports/{report_id}").status_code == 200


def test_analyze_selects_requested_doc_type(client, monkeypatch):
    api, main = client

    async def fake_cik(ticker):
        return "0000000001"

    async def fake_submissions(cik):
        return {
            "entityName": "Example Corp",
            "sicDescription": "Testing",
            "filings": {
                "recent": {
                    "form": ["10-K", "10-Q"],
                    "filingDate": ["2025-12-31", "2026-03-31"],
                    "accessionNumber": ["0001", "0002"],
                    "primaryDocument": ["k.htm", "q.htm"],
                }
            },
        }

    async def fake_filing_text(cik, acc_num, primary_doc):
        assert acc_num == "0002"
        return "quarterly filing text"

    async def fake_groq(prompt):
        assert "10-Q" in prompt
        assert "SEC-DERIVED KEY METRICS" in prompt
        return json.dumps({"companyName": "Example Corp", "ticker": "EXM", "docType": "10-Q", "headline": "Quarterly update"})

    async def fake_metrics(cik):
        return {"Revenue": "$10.0M", "Total Assets": "$20.0M", "Net Income": "$1.0M", "Debt/Equity": "2.00x"}

    monkeypatch.setattr(main, "get_cik", fake_cik)
    monkeypatch.setattr(main, "get_submissions", fake_submissions)
    monkeypatch.setattr(main, "get_filing_text", fake_filing_text)
    monkeypatch.setattr(main, "call_groq", fake_groq)
    monkeypatch.setattr(main, "sec_key_metrics", fake_metrics)

    response = api.get("/api/analyze/EXM?doc_type=10-Q")
    assert response.status_code == 200
    body = response.json()
    assert body["docType"] == "10-Q"
    assert body["sourceMetadata"]["accessionNumber"] == "0002"


def test_analyze_retries_smaller_prompt_on_groq_413(client, monkeypatch):
    api, main = client
    calls = []

    async def fake_cik(ticker):
        return "0000000001"

    async def fake_submissions(cik):
        return {
            "entityName": "Example Corp",
            "sicDescription": "Testing",
            "filings": {
                "recent": {
                    "form": ["10-K"],
                    "filingDate": ["2026-01-01"],
                    "accessionNumber": ["0001"],
                    "primaryDocument": ["k.htm"],
                }
            },
        }

    async def fake_filing_text(cik, acc_num, primary_doc):
        return "x" * 12000

    async def fake_metrics(cik):
        return {"Revenue": "$10.0M", "Total Assets": "$20.0M", "Net Income": "$1.0M", "Debt/Equity": "2.00x"}

    async def fake_groq(prompt):
        calls.append(len(prompt))
        if len(calls) == 1:
            raise main.HTTPException(413, "Groq request was too large.")
        return json.dumps({"companyName": "Example Corp", "ticker": "EXM", "docType": "10-K", "headline": "Retried"})

    monkeypatch.setattr(main, "get_cik", fake_cik)
    monkeypatch.setattr(main, "get_submissions", fake_submissions)
    monkeypatch.setattr(main, "get_filing_text", fake_filing_text)
    monkeypatch.setattr(main, "sec_key_metrics", fake_metrics)
    monkeypatch.setattr(main, "call_groq", fake_groq)

    response = api.get("/api/analyze/EXM")
    assert response.status_code == 200
    assert response.json()["headline"] == "Retried"
    assert len(calls) == 2
    assert calls[1] < calls[0]


def test_invalid_doc_type_and_ticker(client):
    api, _ = client
    assert api.get("/api/analyze/bad$ticker").status_code == 400
    assert api.get("/api/analyze/AAPL?doc_type=S-1").status_code == 400


def test_missing_filing_returns_404(client, monkeypatch):
    api, main = client

    async def fake_cik(ticker):
        return "0000000001"

    async def fake_submissions(cik):
        return {"entityName": "Example Corp", "filings": {"recent": {"form": ["10-K"], "filingDate": ["2025-01-01"], "accessionNumber": ["1"], "primaryDocument": ["k.htm"]}}}

    monkeypatch.setattr(main, "get_cik", fake_cik)
    monkeypatch.setattr(main, "get_submissions", fake_submissions)

    response = api.get("/api/analyze/EXM?doc_type=10-Q")
    assert response.status_code == 404
    assert response.json()["detail"] == "No 10-Q filing found."


def test_missing_groq_key_returns_configuration_error(client, monkeypatch):
    api, main = client
    main.GROQ_API_KEY = ""

    async def fake_cik(ticker):
        return "0000000001"

    async def fake_submissions(cik):
        return {"entityName": "Example Corp", "filings": {"recent": {"form": ["10-K"], "filingDate": ["2025-01-01"], "accessionNumber": ["1"], "primaryDocument": ["k.htm"]}}}

    async def fake_filing_text(cik, acc_num, primary_doc):
        return "filing text"

    async def fake_metrics(cik):
        return {"Revenue": "Not available", "Total Assets": "Not available", "Net Income": "Not available", "Debt/Equity": "Not available"}

    monkeypatch.setattr(main, "get_cik", fake_cik)
    monkeypatch.setattr(main, "get_submissions", fake_submissions)
    monkeypatch.setattr(main, "get_filing_text", fake_filing_text)
    monkeypatch.setattr(main, "sec_key_metrics", fake_metrics)

    response = api.get("/api/analyze/EXM")
    assert response.status_code == 500
    assert "GROQ_API_KEY" in response.json()["detail"]


def test_invalid_ai_json_returns_friendly_error(client, monkeypatch):
    api, main = client

    async def fake_cik(ticker):
        return "0000000001"

    async def fake_submissions(cik):
        return {"entityName": "Example Corp", "filings": {"recent": {"form": ["10-K"], "filingDate": ["2025-01-01"], "accessionNumber": ["1"], "primaryDocument": ["k.htm"]}}}

    async def fake_filing_text(cik, acc_num, primary_doc):
        return "filing text"

    async def fake_groq(prompt):
        return "not json"

    async def fake_metrics(cik):
        return {"Revenue": "Not available", "Total Assets": "Not available", "Net Income": "Not available", "Debt/Equity": "Not available"}

    monkeypatch.setattr(main, "get_cik", fake_cik)
    monkeypatch.setattr(main, "get_submissions", fake_submissions)
    monkeypatch.setattr(main, "get_filing_text", fake_filing_text)
    monkeypatch.setattr(main, "call_groq", fake_groq)
    monkeypatch.setattr(main, "sec_key_metrics", fake_metrics)

    response = api.get("/api/analyze/EXM")
    assert response.status_code == 500
    assert response.json()["detail"] == "AI returned invalid response. Try again."


def test_chart_unavailable_without_price_data(client, monkeypatch):
    api, main = client

    async def fake_prices(ticker):
        return []

    monkeypatch.setattr(main, "price_series", fake_prices)
    response = api.get("/api/charts/price/EXM")
    assert response.status_code == 200
    assert response.json()["status"] == "unavailable"


def test_yahoo_news_fallback_parses_items(client, monkeypatch):
    api, main = client

    async def fake_text(url, timeout=20, headers=None):
        return """<?xml version="1.0"?><rss><channel><item><title>Example headline</title><link>https://example.com/a</link><description>Summary</description><pubDate>Thu, 18 Jun 2026 00:00:00 GMT</pubDate></item></channel></rss>"""

    monkeypatch.setattr(main, "fetch_text", fake_text)
    response = api.get("/api/news/EXM")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["items"][0]["headline"] == "Example headline"


def test_email_digest_requires_smtp_config(client):
    api, _ = client
    register(api)
    response = api.post("/api/news/send-digest")
    assert response.status_code == 400
    assert "SMTP_HOST" in response.json()["detail"]
