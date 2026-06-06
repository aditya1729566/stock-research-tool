from fastapi import FastAPI, HTTPException, Query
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

# --- SEC form type mappings ---
FORM_TYPES = {
    "10-K":    {"label": "Annual Report (10-K)",        "forms": ["10-K"]},
    "10-Q":    {"label": "Quarterly Report (10-Q)",     "forms": ["10-Q"]},
    "8-K":     {"label": "Current Report (8-K)",        "forms": ["8-K"]},
    "DEF14A":  {"label": "Shareholder Letter (DEF 14A)","forms": ["DEF 14A"]},
    "ARS":     {"label": "Annual Report to Shareholders","forms": ["ARS"]},
}

# --- Sector detection by SIC code ---
def detect_sector(sic: str) -> str:
    sic = str(sic)
    mining    = list(range(1000, 1500))
    oil_gas   = list(range(1300, 1400))
    reits     = [6500,6510,6512,6513,6514,6515,6519,6552,6726]
    homebuilders = [1520,1521,1522,1531]
    banks     = list(range(6000, 6300))
    insurance = list(range(6300, 6500))
    saas      = list(range(7370, 7380))
    try:
        s = int(sic)
        if s in oil_gas:      return "Oil & Gas"
        if s in mining:       return "Mining"
        if s in reits:        return "REIT"
        if s in homebuilders: return "Homebuilder"
        if s in banks:        return "Bank"
        if s in insurance:    return "Insurance"
        if s in saas:         return "SaaS"
    except:
        pass
    return "General"

# --- Sector-specific research questions ---
SECTOR_QUESTIONS = {
    "Mining": """
MINING-SPECIFIC RESEARCH QUESTIONS TO ANSWER:
- What mines does the company own and where are they located?
- What commodities are produced and what are proven/probable reserves?
- What is the reserve life and average ore grade?
- What is annual production and AISC (all-in sustaining cost)?
- What is the break-even commodity price?
- Are reserves increasing or decreasing?
- What expansion projects are underway and what permits are needed?
- What geopolitical and environmental risks exist?
- What is the exploration upside?
- What could permanently impair the assets?
""",
    "REIT": """
REIT-SPECIFIC RESEARCH QUESTIONS TO ANSWER:
- What property types are owned and what is the occupancy rate?
- What is same-store NOI growth?
- What is FFO and AFFO per share?
- What is the dividend payout ratio and is it sustainable?
- What is the weighted average lease term and tenant concentration?
- What is the debt maturity schedule and average interest rate?
- What is the estimated NAV?
- Are properties being acquired or sold?
""",
    "Homebuilder": """
HOMEBUILDER-SPECIFIC RESEARCH QUESTIONS TO ANSWER:
- How many lots are owned vs controlled and how many years of inventory?
- What are the key geographic markets and backlog value?
- Is backlog growing or shrinking and what is the cancellation rate?
- What is the average selling price and home gross margin?
- How sensitive are sales to mortgage rates?
- What is book value per share and is it growing?
- What is the debt-to-capital ratio?
""",
    "Oil & Gas": """
OIL & GAS-SPECIFIC RESEARCH QUESTIONS TO ANSWER:
- What are proven reserves and reserve life?
- What is annual production and production growth?
- What is the break-even oil and gas price?
- What are lifting costs and finding/development costs?
- What percentage of production is hedged?
- What are the major basins and decline rates?
- What environmental liabilities exist?
""",
    "Bank": """
BANK-SPECIFIC RESEARCH QUESTIONS TO ANSWER:
- What is the net interest margin and loan growth?
- What is deposit growth and loan-to-deposit ratio?
- What is the efficiency ratio and charge-off rate?
- What are non-performing assets?
- What is CET1 capital and tangible book value per share?
- What is the uninsured deposit and CRE exposure?
""",
    "Insurance": """
INSURANCE-SPECIFIC RESEARCH QUESTIONS TO ANSWER:
- What is the combined ratio, loss ratio, and expense ratio?
- Is underwriting profitable?
- How large is the float and how is it invested?
- What catastrophe exposure and reinsurance coverage exists?
- Are reserves adequate?
- Is book value per share growing?
""",
    "SaaS": """
SAAS-SPECIFIC RESEARCH QUESTIONS TO ANSWER:
- What is ARR and revenue growth?
- What is net revenue retention and gross retention?
- What is customer churn, gross margin, and operating margin?
- What is CAC and LTV?
- What is revenue concentration?
- What is AI disruption risk?
""",
    "General": """
GENERAL RESEARCH QUESTIONS TO ANSWER:
- How does the company make money and what are the main revenue drivers?
- What are the biggest expenses and key business segments?
- What is the competitive advantage and is the moat strengthening?
- Who are the main competitors and what market share does the company have?
- How strong is the balance sheet and what is free cash flow?
- What is ROIC and ROE?
- Has management created shareholder value?
"""
}

UNIVERSAL_QUESTIONS = """
UNIVERSAL QUESTIONS TO ALWAYS ANSWER:
- What are the biggest risks and growth opportunities?
- What is management's capital allocation strategy?
- Has the company diluted or repurchased shares?
- What does the market misunderstand about this company?
- What hidden assets or liabilities exist?
- What would cause 50% upside? What would cause 50% downside?
- What is the strongest bull and bear thesis?
- What KPI best predicts future performance?
"""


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
    return text[:15000]


async def call_groq(prompt: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    body = {
        "model": "llama-3.3-70b-versatile",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 2500,
        "temperature": 0.2
    }
    async with httpx.AsyncClient(timeout=90) as c:
        r = await c.post(url, headers=headers, json=body)
    data = r.json()
    if "choices" not in data:
        raise HTTPException(500, f"Groq error: {data.get('error', {}).get('message', 'Unknown error')}")
    return data["choices"][0]["message"]["content"]


@app.get("/api/analyze/{ticker}")
async def analyze(ticker: str, doc_type: str = Query(default="10-K")):
    ticker = ticker.upper().strip()
    form_config = FORM_TYPES.get(doc_type, FORM_TYPES["10-K"])
    form_names = form_config["forms"]

    cik = await get_cik(ticker)
    sub = await get_submissions(cik)

    company_name = sub.get("entityName", ticker)
    sic = sub.get("sic", "0")
    sic_desc = sub.get("sicDescription", "")
    sector = detect_sector(sic)

    forms = sub["filings"]["recent"]["form"]
    idx = next((i for i, f in enumerate(forms) if f in form_names), None)
    if idx is None:
        raise HTTPException(404, f"No {doc_type} filing found for {ticker}. Try a different document type.")

    filing_date = sub["filings"]["recent"]["filingDate"][idx]
    acc_num = sub["filings"]["recent"]["accessionNumber"][idx]
    primary_doc = sub["filings"]["recent"]["primaryDocument"][idx]

    filing_text = await get_filing_text(cik, acc_num, primary_doc)

    sector_questions = SECTOR_QUESTIONS.get(sector, SECTOR_QUESTIONS["General"])

    prompt = f"""You are a senior equity research analyst. Analyze this {doc_type} filing for {company_name} (ticker: {ticker}, sector: {sector}, SIC: {sic_desc}), filed {filing_date}.

{sector_questions}

{UNIVERSAL_QUESTIONS}

FILING EXCERPT:
{filing_text}

Return ONLY a valid JSON object, no markdown, no backticks, no preamble:
{{
  "companyName": "{company_name}",
  "ticker": "{ticker}",
  "sector": "{sector}",
  "docType": "{doc_type}",
  "filingDate": "{filing_date}",
  "headline": "one sharp sentence describing this company and its core asset base",
  "metrics": [
    {{"label": "Revenue", "value": "exact figure from filing"}},
    {{"label": "Total Assets", "value": "exact figure from filing"}},
    {{"label": "Net Income", "value": "exact figure from filing"}},
    {{"label": "Key Metric", "value": "most important sector-specific metric"}}
  ],
  "sectorAnalysis": {{
    "title": "sector-specific section title e.g. Reserve Analysis / Portfolio Quality / Loan Book",
    "points": [
      "specific answer to sector question 1 with actual data from filing",
      "specific answer to sector question 2 with actual data from filing",
      "specific answer to sector question 3 with actual data from filing",
      "specific answer to sector question 4 with actual data from filing",
      "specific answer to sector question 5 with actual data from filing"
    ]
  }},
  "businessModel": "2-3 sentences on how they make money and capital allocation with specific figures",
  "managementSignals": "2-3 sentences on what management is signaling with specific quotes or data points",
  "bullCase": "2-3 sentences — what would cause 50% upside, strongest bull thesis",
  "bearCase": "2-3 sentences — what would cause 50% downside, strongest bear thesis",
  "hiddenFactors": "1-2 sentences on what the market may be missing or hidden assets/liabilities",
  "keyKPI": "the single most important KPI to monitor for this company going forward",
  "flags": [
    {{"type": "red", "text": "specific concern with data"}},
    {{"type": "red", "text": "another specific concern"}},
    {{"type": "amber", "text": "something to watch"}},
    {{"type": "green", "text": "positive signal with data"}},
    {{"type": "green", "text": "another positive signal"}}
  ],
  "verdict": "2-3 sentence sharp research verdict — is this worth owning and why"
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
            raise HTTPException(500, "AI returned invalid JSON. Try again.")

    return analysis


@app.get("/api/doc-types")
async def doc_types():
    return FORM_TYPES


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
