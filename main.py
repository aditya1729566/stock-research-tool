from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import httpx
import json
import os
import re
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Deep Asset Research API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
HEADERS = {"User-Agent": "DeepAssetResearch research@example.com"}


async def get_cik(ticker: str) -> str:
    url = f"https://www.sec.gov/cgi-bin/browse-edgar?company=&CIK={ticker}&type=10-K&dateb=&owner=include&count=5&search_text=&action=getcompany&output=atom"
    async with httpx.AsyncClient(timeout=15) as c:
        r = await c.get(url, headers=HEADERS)
    match = re.search(r"CIK=(\d+)", r.text)
    if not match:
        raise HTTPException(404, f"Ticker '{ticker}' not found on SEC EDGAR.")
    return match.group(1).zfill(10)


async def get_submissions(cik: str) -> dict:
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    async with httpx.AsyncClient(timeout=15) as c:
        r = await c.get(url, headers=HEADERS)
    return r.json()


async def get_filing_text(cik: str, acc_num: str, primary_doc: str) -> str:
    acc_clean = acc_num.replace("-", "")
    cik_int = int(cik)
    url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_clean}/{primary_doc}"
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as c:
        r = await c.get(url, headers=HEADERS)
    text = re.sub(r"<[^>]+>", " ", r.text)
    text = re.sub(r"\s+", " ", text)
    return text[:12000]


async def call_groq(prompt: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    body = {
        "model": "llama-3.3-70b-versatile",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1500,
        "temperature": 0.3
    }
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(url, headers=headers, json=body)
    data = r.json()
    return data["choices"][0]["message"]["content"]


@app.get("/api/analyze/{ticker}")
async def analyze(ticker: str):
    ticker = ticker.upper().strip()

    cik = await get_cik(ticker)
    sub = await get_submissions(cik)

    company_name = sub.get("entityName", ticker)
    sic_desc = sub.get("sicDescription", "")

    forms = sub["filings"]["recent"]["form"]
    idx = next((i for i, f in enumerate(forms) if f == "10-K"), None)
    if idx is None:
        raise HTTPException(404, "No 10-K filing found.")

    filing_date = sub["filings"]["recent"]["filingDate"][idx]
    acc_num = sub["filings"]["recent"]["accessionNumber"][idx]
    primary_doc = sub["filings"]["recent"]["primaryDocument"][idx]

    filing_text = await get_filing_text(cik, acc_num, primary_doc)

    prompt = f"""You are a senior equity research analyst specializing in asset-heavy industries: mining, real estate, energy, infrastructure.

Analyze this 10-K filing for {company_name} (ticker: {ticker}, SIC: {sic_desc}), filed {filing_date}.

10-K EXCERPT:
{filing_text}

Return ONLY a valid JSON object, no markdown, no backticks, no explanation:
{{
  "companyName": "full legal name",
  "ticker": "{ticker}",
  "sector": "Mining / Real Estate / Energy / Infrastructure / Other",
  "filingDate": "{filing_date}",
  "headline": "one sentence on what this company does and its core asset base",
  "metrics": [
    {{"label": "Revenue", "value": "e.g. $2.3B"}},
    {{"label": "Total Assets", "value": "e.g. $8.1B"}},
    {{"label": "Net Income", "value": "e.g. $340M"}},
    {{"label": "Debt/Equity", "value": "e.g. 1.2x"}}
  ],
  "assetQuality": "2-3 sentences on physical asset quality, reserves, or property portfolio",
  "businessModel": "2-3 sentences on how they make money and capital allocation",
  "managementSignals": "2-3 sentences on what management signals in the MD&A",
  "keyRisks": "2-3 sentences on top risks specific to this company",
  "flags": [
    {{"type": "red", "text": "a specific concern"}},
    {{"type": "amber", "text": "something to watch"}},
    {{"type": "green", "text": "a positive signal"}}
  ],
  "verdict": "2-3 sentence overall research verdict"
}}"""

    raw = await call_groq(prompt)
    clean = raw.replace("```json", "").replace("```", "").strip()

    try:
        analysis = json.loads(clean)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", clean, re.DOTALL)
        if match:
            analysis = json.loads(match.group())
        else:
            raise HTTPException(500, "AI returned invalid response. Try again.")

    return analysis


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
