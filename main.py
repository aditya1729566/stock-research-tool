from __future__ import annotations

import asyncio
import csv
import hashlib
import hmac
import json
import os
import re
import secrets
import smtplib
import sqlite3
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from email.message import EmailMessage
from html import unescape
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", BASE_DIR / "stock_research.db"))
STATIC_INDEX = BASE_DIR / "static" / "index.html"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY", "")
SESSION_COOKIE = "stock_research_session"
SESSION_TTL_SECONDS = 60 * 60 * 24 * 14
SUPPORTED_DOC_TYPES = {"10-K", "10-Q", "8-K", "DEF14A"}
TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
HEADERS = {"User-Agent": os.getenv("SEC_USER_AGENT", "DeepAssetResearch research@example.com")}
NOT_AVAILABLE = "Not available"
FILING_EXCERPT_CHARS = 12000
FILING_EXCERPT_RETRY_CHARS = 6500

app = FastAPI(title="Deep Asset Research API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Credentials(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=128)


class WatchlistCreate(BaseModel):
    ticker: str


class SavedReportCreate(BaseModel):
    report: dict[str, Any]


def db() -> sqlite3.Connection:
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_database() -> None:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS watchlist_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                ticker TEXT NOT NULL,
                company_name TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(user_id, ticker)
            );

            CREATE TABLE IF NOT EXISTS saved_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                ticker TEXT NOT NULL,
                company_name TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                filing_date TEXT,
                source_metadata TEXT NOT NULL,
                report_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analysis_cache (
                cache_key TEXT PRIMARY KEY,
                ticker TEXT NOT NULL,
                doc_type TEXT NOT NULL,
                accession_number TEXT NOT NULL,
                report_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS news_articles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                article_url TEXT NOT NULL,
                headline TEXT NOT NULL,
                summary TEXT,
                source TEXT,
                published_at TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(ticker, article_url)
            );

            CREATE TABLE IF NOT EXISTS sent_news (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                article_url TEXT NOT NULL,
                sent_at TEXT NOT NULL,
                UNIQUE(user_id, article_url)
            );
            """
        )


@app.on_event("startup")
async def on_startup() -> None:
    init_database()
    if os.getenv("NEWS_EMAIL_ENABLED", "true").lower() == "true":
        app.state.news_digest_task = asyncio.create_task(news_digest_loop())


@app.on_event("shutdown")
async def on_shutdown() -> None:
    task = getattr(app.state, "news_digest_task", None)
    if task:
        task.cancel()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_ticker(ticker: str) -> str:
    clean = ticker.upper().strip()
    if not TICKER_RE.fullmatch(clean):
        raise HTTPException(400, "Invalid ticker.")
    return clean


def validate_doc_type(doc_type: str) -> str:
    clean = doc_type.upper().strip()
    if clean not in SUPPORTED_DOC_TYPES:
        raise HTTPException(400, f"Unsupported doc_type. Use one of: {', '.join(sorted(SUPPORTED_DOC_TYPES))}.")
    return clean


def normalize_email(email: str) -> str:
    clean = email.strip().lower()
    if not EMAIL_RE.fullmatch(clean):
        raise HTTPException(400, "Invalid email address.")
    return clean


def hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000).hex()
    return f"pbkdf2_sha256${salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt, digest = stored.split("$", 2)
    except ValueError:
        return False
    expected = hash_password(password, salt).split("$", 2)[2]
    return hmac.compare_digest(expected, digest)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_session(response: Response, user_id: int) -> None:
    token = secrets.token_urlsafe(32)
    expires_at = int(time.time()) + SESSION_TTL_SECONDS
    with db() as conn:
        conn.execute(
            "INSERT INTO sessions (token_hash, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)",
            (hash_token(token), user_id, expires_at, now_iso()),
        )
    response.set_cookie(
        SESSION_COOKIE,
        token,
        httponly=True,
        samesite="lax",
        secure=os.getenv("COOKIE_SECURE", "false").lower() == "true",
        max_age=SESSION_TTL_SECONDS,
    )


def current_user(request: Request) -> sqlite3.Row:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        raise HTTPException(401, "Authentication required.")
    with db() as conn:
        row = conn.execute(
            """
            SELECT users.* FROM sessions
            JOIN users ON users.id = sessions.user_id
            WHERE sessions.token_hash = ? AND sessions.expires_at > ?
            """,
            (hash_token(token), int(time.time())),
        ).fetchone()
    if not row:
        raise HTTPException(401, "Authentication required.")
    return row


async def fetch_text(url: str, timeout: int = 20, headers: dict[str, str] | None = None) -> str:
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            response = await client.get(url, headers=headers or HEADERS)
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Upstream request failed: {exc}") from exc
    if response.status_code >= 400:
        raise HTTPException(502, f"Upstream request failed with status {response.status_code}.")
    return response.text


async def fetch_json(url: str, timeout: int = 20, headers: dict[str, str] | None = None) -> Any:
    text = await fetch_text(url, timeout=timeout, headers=headers)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise HTTPException(502, "Upstream returned invalid JSON.") from exc


async def get_cik(ticker: str) -> str:
    data = await fetch_json("https://www.sec.gov/files/company_tickers.json", timeout=15)
    for company in data.values():
        if str(company.get("ticker", "")).upper() == ticker:
            return str(company["cik_str"]).zfill(10)
    raise HTTPException(404, f"Ticker '{ticker}' not found on SEC EDGAR.")


async def get_submissions(cik: str) -> dict[str, Any]:
    return await fetch_json(f"https://data.sec.gov/submissions/CIK{cik}.json", timeout=15)


def latest_filing(submissions: dict[str, Any], doc_type: str) -> dict[str, str]:
    recent = submissions.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    idx = next((i for i, form in enumerate(forms) if form == doc_type), None)
    if idx is None:
        raise HTTPException(404, f"No {doc_type} filing found.")
    return {
        "filingDate": recent["filingDate"][idx],
        "accessionNumber": recent["accessionNumber"][idx],
        "primaryDocument": recent["primaryDocument"][idx],
    }


async def get_filing_text(cik: str, acc_num: str, primary_doc: str) -> str:
    acc_clean = acc_num.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_clean}/{primary_doc}"
    text = await fetch_text(url, timeout=30)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text[:FILING_EXCERPT_CHARS]


async def call_groq(prompt: str) -> str:
    if not GROQ_API_KEY:
        raise HTTPException(500, "GROQ_API_KEY is not configured on the backend.")
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    body = {
        "model": "llama-3.3-70b-versatile",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 3200,
        "temperature": 0.25,
    }
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=body)
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Groq request failed: {exc}") from exc
    if response.status_code == 413:
        raise HTTPException(413, "Groq request was too large.")
    if response.status_code >= 400:
        raise HTTPException(502, f"Groq request failed with status {response.status_code}.")
    try:
        data = response.json()
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(502, "Groq returned an unexpected response.") from exc


def default_report(ticker: str, doc_type: str, company_name: str, filing: dict[str, str]) -> dict[str, Any]:
    return {
        "companyName": company_name,
        "ticker": ticker,
        "docType": doc_type,
        "sector": NOT_AVAILABLE,
        "filingDate": filing["filingDate"],
        "headline": NOT_AVAILABLE,
        "metrics": [
            {"label": "Revenue", "value": NOT_AVAILABLE},
            {"label": "Total Assets", "value": NOT_AVAILABLE},
            {"label": "Net Income", "value": NOT_AVAILABLE},
            {"label": "Debt/Equity", "value": NOT_AVAILABLE},
        ],
        "sectorAnalysis": {"title": "Filing Summary", "points": []},
        "businessModel": NOT_AVAILABLE,
        "managementSignals": NOT_AVAILABLE,
        "bullCase": NOT_AVAILABLE,
        "bearCase": NOT_AVAILABLE,
        "hiddenFactors": NOT_AVAILABLE,
        "keyKPI": NOT_AVAILABLE,
        "flags": [],
        "verdict": NOT_AVAILABLE,
        "sourceMetadata": {
            "cik": "",
            "accessionNumber": filing["accessionNumber"],
            "primaryDocument": filing["primaryDocument"],
            "filingDate": filing["filingDate"],
        },
    }


def format_money(value: float | int | None) -> str:
    if value is None:
        return NOT_AVAILABLE
    abs_value = abs(float(value))
    if abs_value >= 1_000_000_000:
        return f"${value / 1_000_000_000:.2f}B"
    if abs_value >= 1_000_000:
        return f"${value / 1_000_000:.1f}M"
    return f"${value:,.0f}"


def format_ratio(value: float | None) -> str:
    if value is None:
        return NOT_AVAILABLE
    return f"{value:.2f}x"


def latest_fact_value(facts: dict[str, Any], concepts: list[str], unit: str = "USD") -> float | None:
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    best = None
    for concept in concepts:
        units = us_gaap.get(concept, {}).get("units", {})
        for item in units.get(unit, []):
            if item.get("form") not in {"10-K", "10-Q"} or "val" not in item:
                continue
            if best is None or str(item.get("end", "")) > str(best.get("end", "")):
                best = item
    return None if best is None else float(best["val"])


async def sec_key_metrics(cik: str) -> dict[str, str]:
    try:
        facts = await get_companyfacts(cik)
    except HTTPException:
        return {
            "Revenue": NOT_AVAILABLE,
            "Total Assets": NOT_AVAILABLE,
            "Net Income": NOT_AVAILABLE,
            "Debt/Equity": NOT_AVAILABLE,
        }
    revenue = latest_fact_value(facts, ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"])
    assets = latest_fact_value(facts, ["Assets"])
    net_income = latest_fact_value(facts, ["NetIncomeLoss"])
    liabilities = latest_fact_value(facts, ["Liabilities"])
    equity = latest_fact_value(facts, ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"])
    debt_equity = liabilities / equity if liabilities is not None and equity else None
    return {
        "Revenue": format_money(revenue),
        "Total Assets": format_money(assets),
        "Net Income": format_money(net_income),
        "Debt/Equity": format_ratio(debt_equity),
    }


def metric_list(metrics: dict[str, str]) -> list[dict[str, str]]:
    return [{"label": label, "value": value} for label, value in metrics.items()]


def merge_metrics(ai_metrics: Any, sec_metrics: dict[str, str]) -> list[dict[str, str]]:
    merged = dict(sec_metrics)
    if isinstance(ai_metrics, list):
        for metric in ai_metrics:
            label = str(metric.get("label", "")).strip() if isinstance(metric, dict) else ""
            value = str(metric.get("value", "")).strip() if isinstance(metric, dict) else ""
            if label and value and value != NOT_AVAILABLE and merged.get(label, NOT_AVAILABLE) == NOT_AVAILABLE:
                merged[label] = value
    return metric_list(merged)


def normalize_report(report: dict[str, Any], ticker: str, doc_type: str, company_name: str, filing: dict[str, str], cik: str, sec_metrics: dict[str, str]) -> dict[str, Any]:
    normalized = default_report(ticker, doc_type, company_name, filing)
    normalized.update({k: v for k, v in report.items() if k in normalized and v is not None})
    normalized["ticker"] = ticker
    normalized["docType"] = doc_type
    normalized["filingDate"] = filing["filingDate"]
    normalized["companyName"] = str(normalized.get("companyName") or company_name)
    normalized["metrics"] = merge_metrics(normalized.get("metrics"), sec_metrics)
    if not isinstance(normalized.get("sectorAnalysis"), dict):
        normalized["sectorAnalysis"] = {"title": "Filing Summary", "points": []}
    if not isinstance(normalized.get("flags"), list):
        normalized["flags"] = []
    normalized["sourceMetadata"] = {
        "cik": cik,
        "accessionNumber": filing["accessionNumber"],
        "primaryDocument": filing["primaryDocument"],
        "filingDate": filing["filingDate"],
    }
    return normalized


def parse_ai_json(raw: str) -> dict[str, Any]:
    clean = raw.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", clean, re.DOTALL)
        if not match:
            raise HTTPException(500, "AI returned invalid response. Try again.")
        try:
            return json.loads(match.group())
        except json.JSONDecodeError as exc:
            raise HTTPException(500, "AI returned invalid response. Try again.") from exc


def report_prompt(ticker: str, doc_type: str, company_name: str, sic_desc: str, filing_date: str, filing_text: str, sec_metrics: dict[str, str]) -> str:
    metrics_text = "\n".join(f"- {label}: {value}" for label, value in sec_metrics.items())
    return f"""You are a senior equity research analyst writing for an investor who wants a detailed but balanced filing summary. Do not give buy, sell, or guaranteed-profit advice.

Analyze this {doc_type} filing for {company_name} (ticker: {ticker}, SIC: {sic_desc}), filed {filing_date}.
Use only the filing excerpt and the SEC-derived metrics below. If a fact or metric is missing, write "Not available" instead of guessing.

SEC-DERIVED KEY METRICS:
{metrics_text}

FILING EXCERPT:
{filing_text}

Return ONLY valid JSON with this exact shape:
{{
  "companyName": "full legal name",
  "ticker": "{ticker}",
  "docType": "{doc_type}",
  "sector": "sector or Not available",
  "filingDate": "{filing_date}",
  "headline": "3-4 sentence executive summary of the filing, business, financial condition, and key investment debate",
  "metrics": [
    {{"label": "Revenue", "value": "value or Not available"}},
    {{"label": "Total Assets", "value": "value or Not available"}},
    {{"label": "Net Income", "value": "value or Not available"}},
    {{"label": "Debt/Equity", "value": "value or Not available"}}
  ],
  "sectorAnalysis": {{"title": "Detailed Filing Summary", "points": ["6-8 detailed source-grounded points about operations, assets, segments, financial trends, liquidity, risks, and catalysts"]}},
  "businessModel": "4-5 detailed sentences on how the company makes money, major assets or segments, cost drivers, and capital allocation",
  "managementSignals": "4-5 detailed sentences on management commentary, priorities, liquidity, capex, debt, guidance, or risk language",
  "bullCase": "3-4 source-grounded sentences describing the upside case without direct advice",
  "bearCase": "3-4 source-grounded sentences describing the downside case",
  "hiddenFactors": "3-4 sentences on underappreciated details, accounting items, constraints, or operating leverage, or Not available",
  "keyKPI": "one KPI to monitor, or Not available",
  "flags": [
    {{"type": "red", "text": "specific risk"}},
    {{"type": "amber", "text": "something to watch"}},
    {{"type": "green", "text": "positive signal"}}
  ],
  "verdict": "balanced research thesis, not direct financial advice"
}}"""


@app.post("/api/auth/register")
async def register(credentials: Credentials, response: Response):
    email = normalize_email(credentials.email)
    try:
        with db() as conn:
            cur = conn.execute(
                "INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?)",
                (email, hash_password(credentials.password), now_iso()),
            )
            user_id = cur.lastrowid
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, "Email is already registered.") from exc
    create_session(response, int(user_id))
    return {"email": email}


@app.post("/api/auth/login")
async def login(credentials: Credentials, response: Response):
    email = normalize_email(credentials.email)
    with db() as conn:
        user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    if not user or not verify_password(credentials.password, user["password_hash"]):
        raise HTTPException(401, "Invalid email or password.")
    create_session(response, int(user["id"]))
    return {"email": email}


@app.post("/api/auth/logout")
async def logout(request: Request, response: Response):
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        with db() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (hash_token(token),))
    response.delete_cookie(SESSION_COOKIE)
    return {"status": "ok"}


@app.get("/api/auth/me")
async def me(user: sqlite3.Row = Depends(current_user)):
    return {"email": user["email"]}


@app.get("/api/analyze/{ticker}")
async def analyze(ticker: str, doc_type: str = Query("10-K")):
    ticker = validate_ticker(ticker)
    doc_type = validate_doc_type(doc_type)
    cik = await get_cik(ticker)
    submissions = await get_submissions(cik)
    company_name = submissions.get("entityName", ticker)
    sic_desc = submissions.get("sicDescription", "")
    filing = latest_filing(submissions, doc_type)
    cache_key = f"v2:{ticker}:{doc_type}:{filing['accessionNumber']}"

    with db() as conn:
        cached = conn.execute("SELECT report_json FROM analysis_cache WHERE cache_key = ?", (cache_key,)).fetchone()
    if cached:
        return json.loads(cached["report_json"])

    filing_text = await get_filing_text(cik, filing["accessionNumber"], filing["primaryDocument"])
    sec_metrics = await sec_key_metrics(cik)
    prompt = report_prompt(ticker, doc_type, company_name, sic_desc, filing["filingDate"], filing_text, sec_metrics)
    try:
        raw = await call_groq(prompt)
    except HTTPException as exc:
        if exc.status_code != 413:
            raise
        retry_text = filing_text[:FILING_EXCERPT_RETRY_CHARS]
        retry_prompt = report_prompt(ticker, doc_type, company_name, sic_desc, filing["filingDate"], retry_text, sec_metrics)
        raw = await call_groq(retry_prompt)
    report = normalize_report(parse_ai_json(raw), ticker, doc_type, company_name, filing, cik, sec_metrics)

    with db() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO analysis_cache
            (cache_key, ticker, doc_type, accession_number, report_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (cache_key, ticker, doc_type, filing["accessionNumber"], json.dumps(report), now_iso()),
        )
    return report


@app.get("/api/watchlist")
async def list_watchlist(user: sqlite3.Row = Depends(current_user)):
    with db() as conn:
        rows = conn.execute(
            "SELECT ticker, company_name, created_at FROM watchlist_items WHERE user_id = ? ORDER BY ticker",
            (user["id"],),
        ).fetchall()
    return {"items": [dict(row) for row in rows]}


@app.post("/api/watchlist")
async def add_watchlist(payload: WatchlistCreate, user: sqlite3.Row = Depends(current_user)):
    ticker = validate_ticker(payload.ticker)
    company_name = None
    try:
        cik = await get_cik(ticker)
        submissions = await get_submissions(cik)
        company_name = submissions.get("entityName")
    except HTTPException:
        company_name = None
    with db() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO watchlist_items (user_id, ticker, company_name, created_at) VALUES (?, ?, ?, ?)",
            (user["id"], ticker, company_name, now_iso()),
        )
    return {"ticker": ticker, "company_name": company_name}


@app.delete("/api/watchlist/{ticker}")
async def remove_watchlist(ticker: str, user: sqlite3.Row = Depends(current_user)):
    ticker = validate_ticker(ticker)
    with db() as conn:
        conn.execute("DELETE FROM watchlist_items WHERE user_id = ? AND ticker = ?", (user["id"], ticker))
    return {"status": "ok"}


@app.get("/api/reports")
async def list_reports(user: sqlite3.Row = Depends(current_user)):
    with db() as conn:
        rows = conn.execute(
            """
            SELECT id, ticker, company_name, doc_type, filing_date, created_at
            FROM saved_reports WHERE user_id = ? ORDER BY created_at DESC
            """,
            (user["id"],),
        ).fetchall()
    return {"items": [dict(row) for row in rows]}


@app.post("/api/reports")
async def save_report(payload: SavedReportCreate, user: sqlite3.Row = Depends(current_user)):
    report = payload.report
    ticker = validate_ticker(str(report.get("ticker", "")))
    doc_type = validate_doc_type(str(report.get("docType", "10-K")))
    company_name = str(report.get("companyName") or ticker)
    source_metadata = report.get("sourceMetadata") or {}
    with db() as conn:
        cur = conn.execute(
            """
            INSERT INTO saved_reports
            (user_id, ticker, company_name, doc_type, filing_date, source_metadata, report_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user["id"],
                ticker,
                company_name,
                doc_type,
                report.get("filingDate"),
                json.dumps(source_metadata),
                json.dumps(report),
                now_iso(),
            ),
        )
    return {"id": cur.lastrowid}


@app.get("/api/reports/{report_id}")
async def get_report(report_id: int, user: sqlite3.Row = Depends(current_user)):
    with db() as conn:
        row = conn.execute(
            "SELECT * FROM saved_reports WHERE id = ? AND user_id = ?",
            (report_id, user["id"]),
        ).fetchone()
    if not row:
        raise HTTPException(404, "Saved report not found.")
    return {"id": row["id"], "report": json.loads(row["report_json"]), "created_at": row["created_at"]}


@app.delete("/api/reports/{report_id}")
async def delete_report(report_id: int, user: sqlite3.Row = Depends(current_user)):
    with db() as conn:
        conn.execute("DELETE FROM saved_reports WHERE id = ? AND user_id = ?", (report_id, user["id"]))
    return {"status": "ok"}


async def stooq_price_series(ticker: str) -> list[dict[str, Any]]:
    symbol = ticker.lower().replace(".", "-") + ".us"
    query = urlencode({"s": symbol, "i": "d"})
    text = await fetch_text(f"https://stooq.com/q/d/l/?{query}", timeout=20, headers={"User-Agent": HEADERS["User-Agent"]})
    rows = list(csv.DictReader(text.splitlines()))
    series = []
    cutoff = date.today() - timedelta(days=370)
    for row in rows:
        if not row.get("Date") or row.get("Close") in {"", "0", "N/D"}:
            continue
        day = date.fromisoformat(row["Date"])
        if day < cutoff:
            continue
        series.append({"date": row["Date"], "close": float(row["Close"])})
    return series


async def yahoo_price_series(ticker: str) -> list[dict[str, Any]]:
    query = urlencode({"range": "1y", "interval": "1d"})
    data = await fetch_json(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?{query}",
        timeout=20,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    result = (data.get("chart", {}).get("result") or [None])[0]
    if not result:
        return []
    timestamps = result.get("timestamp") or []
    quote = ((result.get("indicators", {}).get("quote") or [None])[0]) or {}
    closes = quote.get("close") or []
    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    volumes = quote.get("volume") or []
    series = []
    for index, timestamp in enumerate(timestamps):
        close = closes[index] if index < len(closes) else None
        if close is None:
            continue
        day = datetime.fromtimestamp(timestamp, timezone.utc).date().isoformat()
        series.append(
            {
                "date": day,
                "open": opens[index] if index < len(opens) else None,
                "high": highs[index] if index < len(highs) else None,
                "low": lows[index] if index < len(lows) else None,
                "close": round(float(close), 4),
                "volume": volumes[index] if index < len(volumes) else None,
            }
        )
    return series


async def price_series(ticker: str) -> list[dict[str, Any]]:
    try:
        series = await yahoo_price_series(ticker)
        if series:
            return series
    except HTTPException:
        pass
    try:
        return await stooq_price_series(ticker)
    except HTTPException:
        return []


def chart_response(status: str, series: list[dict[str, Any]] | None = None, message: str = NOT_AVAILABLE) -> dict[str, Any]:
    return {"status": status, "message": message, "series": series or []}


@app.get("/api/charts/price/{ticker}")
async def price_chart(ticker: str):
    ticker = validate_ticker(ticker)
    series = await price_series(ticker)
    if not series:
        return chart_response("unavailable")
    return chart_response("ok", series, "")


async def get_companyfacts(cik: str) -> dict[str, Any]:
    return await fetch_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json", timeout=20)


def extract_fact_series(facts: dict[str, Any], concepts: list[str]) -> list[dict[str, Any]]:
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    for concept in concepts:
        units = us_gaap.get(concept, {}).get("units", {})
        values = units.get("USD") or units.get("shares") or []
        rows = []
        for item in values:
            if item.get("form") not in {"10-K", "10-Q"} or "val" not in item or "fy" not in item:
                continue
            rows.append({"date": item.get("end"), "value": item["val"], "form": item.get("form"), "fy": item.get("fy")})
        if rows:
            return rows[-12:]
    return []


@app.get("/api/charts/fundamentals/{ticker}")
async def fundamentals_chart(ticker: str):
    ticker = validate_ticker(ticker)
    try:
        cik = await get_cik(ticker)
        facts = await get_companyfacts(cik)
    except HTTPException:
        return {"status": "unavailable", "message": NOT_AVAILABLE, "charts": {}}
    charts = {
        "revenue": extract_fact_series(facts, ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"]),
        "earnings": extract_fact_series(facts, ["NetIncomeLoss"]),
        "freeCashFlow": [],
        "margins": [],
    }
    status = "ok" if any(charts.values()) else "unavailable"
    return {"status": status, "message": "" if status == "ok" else NOT_AVAILABLE, "charts": charts}


@app.get("/api/charts/drawdown/{ticker}")
async def drawdown_chart(ticker: str):
    ticker = validate_ticker(ticker)
    prices = await price_series(ticker)
    peak = None
    series = []
    max_drawdown = 0.0
    for point in prices:
        close = point["close"]
        peak = close if peak is None else max(peak, close)
        drawdown = 0.0 if not peak else (close - peak) / peak
        max_drawdown = min(max_drawdown, drawdown)
        series.append({"date": point["date"], "drawdown": round(drawdown * 100, 2)})
    if not series:
        return chart_response("unavailable")
    return {"status": "ok", "message": "", "series": series, "maxDrawdown": round(max_drawdown * 100, 2)}


@app.get("/api/charts/valuation/{ticker}")
async def valuation_chart(ticker: str):
    validate_ticker(ticker)
    return {"status": "unavailable", "message": NOT_AVAILABLE, "series": []}


async def fetch_news_for_ticker(ticker: str) -> list[dict[str, Any]]:
    if not FINNHUB_API_KEY:
        return await fetch_yahoo_news(ticker)
    end = date.today()
    start = end - timedelta(days=7)
    query = urlencode({"symbol": ticker, "from": start.isoformat(), "to": end.isoformat(), "token": FINNHUB_API_KEY})
    try:
        data = await fetch_json(f"https://finnhub.io/api/v1/company-news?{query}", timeout=20, headers={"User-Agent": HEADERS["User-Agent"]})
    except HTTPException:
        return await fetch_yahoo_news(ticker)
    articles = []
    for item in data[:10]:
        url = item.get("url")
        headline = item.get("headline")
        if not url or not headline:
            continue
        published_at = None
        if item.get("datetime"):
            published_at = datetime.fromtimestamp(item["datetime"], timezone.utc).isoformat()
        articles.append(
            {
                "ticker": ticker,
                "headline": headline,
                "summary": item.get("summary") or "",
                "source": item.get("source") or "",
                "url": url,
                "publishedAt": published_at,
            }
        )
    return articles or await fetch_yahoo_news(ticker)


async def fetch_yahoo_news(ticker: str) -> list[dict[str, Any]]:
    query = urlencode({"s": ticker, "region": "US", "lang": "en-US"})
    try:
        text = await fetch_text(f"https://feeds.finance.yahoo.com/rss/2.0/headline?{query}", timeout=20, headers={"User-Agent": HEADERS["User-Agent"]})
    except HTTPException:
        return []
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return []
    articles = []
    for item in root.findall(".//item")[:12]:
        headline = item.findtext("title") or ""
        url = item.findtext("link") or ""
        summary = item.findtext("description") or ""
        published = item.findtext("pubDate") or ""
        if not headline or not url:
            continue
        articles.append(
            {
                "ticker": ticker,
                "headline": unescape(headline.strip()),
                "summary": re.sub(r"<[^>]+>", " ", unescape(summary)).strip(),
                "source": "Yahoo Finance",
                "url": url.strip(),
                "publishedAt": published.strip(),
            }
        )
    return articles


async def store_news(ticker: str) -> list[dict[str, Any]]:
    ticker = validate_ticker(ticker)
    articles = await fetch_news_for_ticker(ticker)
    if not articles:
        return stored_news(ticker)
    with db() as conn:
        for article in articles:
            conn.execute(
                """
                INSERT OR IGNORE INTO news_articles
                (ticker, article_url, headline, summary, source, published_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticker,
                    article["url"],
                    article["headline"],
                    article["summary"],
                    article["source"],
                    article["publishedAt"],
                    now_iso(),
                ),
            )
    return articles


def stored_news(ticker: str, limit: int = 12) -> list[dict[str, Any]]:
    with db() as conn:
        rows = conn.execute(
            """
            SELECT ticker, headline, summary, source, article_url, published_at
            FROM news_articles
            WHERE ticker = ?
            ORDER BY COALESCE(published_at, created_at) DESC
            LIMIT ?
            """,
            (ticker, limit),
        ).fetchall()
    return [
        {
            "ticker": row["ticker"],
            "headline": row["headline"],
            "summary": row["summary"] or "",
            "source": row["source"] or "",
            "url": row["article_url"],
            "publishedAt": row["published_at"] or "",
        }
        for row in rows
    ]


@app.get("/api/news/{ticker}")
async def ticker_news(ticker: str):
    ticker = validate_ticker(ticker)
    articles = await store_news(ticker)
    if not articles:
        return {"status": "unavailable", "message": "No recent news was found.", "items": []}
    return {"status": "ok", "items": articles}


@app.get("/api/news/watchlist")
async def watchlist_news(user: sqlite3.Row = Depends(current_user)):
    with db() as conn:
        tickers = [row["ticker"] for row in conn.execute("SELECT ticker FROM watchlist_items WHERE user_id = ?", (user["id"],))]
    items = []
    for ticker in tickers:
        items.extend(await store_news(ticker))
    return {"status": "ok" if items else "unavailable", "items": items, "message": "" if items else NOT_AVAILABLE}


def smtp_configured() -> bool:
    return bool(os.getenv("SMTP_HOST") and os.getenv("SMTP_USER") and os.getenv("SMTP_PASSWORD") and os.getenv("SMTP_FROM"))


def send_email(to_email: str, subject: str, body: str) -> bool:
    if not smtp_configured():
        return False
    message = EmailMessage()
    message["From"] = os.getenv("SMTP_FROM", "")
    message["To"] = to_email
    message["Subject"] = subject
    message.set_content(body)
    host = os.getenv("SMTP_HOST", "")
    port = int(os.getenv("SMTP_PORT", "587"))
    with smtplib.SMTP(host, port) as smtp:
        smtp.starttls()
        smtp.login(os.getenv("SMTP_USER", ""), os.getenv("SMTP_PASSWORD", ""))
        smtp.send_message(message)
    return True


async def send_news_digest_for_user(user_id: int, email: str) -> int:
    with db() as conn:
        tickers = [row["ticker"] for row in conn.execute("SELECT ticker FROM watchlist_items WHERE user_id = ?", (user_id,))]
    if not tickers:
        return 0

    new_articles = []
    for ticker in tickers:
        await store_news(ticker)
        with db() as conn:
            rows = conn.execute(
                """
                SELECT * FROM news_articles
                WHERE ticker = ?
                AND article_url NOT IN (SELECT article_url FROM sent_news WHERE user_id = ?)
                ORDER BY COALESCE(published_at, created_at) DESC
                LIMIT 5
                """,
                (ticker, user_id),
            ).fetchall()
        new_articles.extend(rows)

    if not new_articles:
        return 0

    lines = ["Latest watchlist news", ""]
    for row in new_articles:
        lines.extend([f"{row['ticker']}: {row['headline']}", row["article_url"], ""])
    if not send_email(email, "Latest watchlist stock news", "\n".join(lines)):
        return -1
    with db() as conn:
        for row in new_articles:
            conn.execute(
                "INSERT OR IGNORE INTO sent_news (user_id, article_url, sent_at) VALUES (?, ?, ?)",
                (user_id, row["article_url"], now_iso()),
            )
    return len(new_articles)


async def news_digest_loop() -> None:
    while True:
        try:
            await asyncio.sleep(int(os.getenv("NEWS_DIGEST_INTERVAL_SECONDS", "86400")))
            with db() as conn:
                users = conn.execute("SELECT id, email FROM users ORDER BY id").fetchall()
            for user in users:
                await send_news_digest_for_user(int(user["id"]), user["email"])
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"News digest failed: {exc}")


@app.post("/api/news/send-digest")
async def send_my_digest(user: sqlite3.Row = Depends(current_user)):
    if not smtp_configured():
        raise HTTPException(
            400,
            "Email sender is not configured. Add SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, and SMTP_FROM to backend/.env.",
        )
    count = await send_news_digest_for_user(int(user["id"]), user["email"])
    return {"sentArticles": count}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/")
async def index():
    return FileResponse(STATIC_INDEX)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
