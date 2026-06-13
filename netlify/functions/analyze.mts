const SEC_HEADERS = {
  "User-Agent": "DeepAssetResearch research@example.com",
};

const jsonHeaders = {
  "Content-Type": "application/json",
};

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: jsonHeaders,
  });
}

function stripHtml(value: string) {
  return value.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim();
}

async function getCik(ticker: string) {
  const response = await fetch("https://www.sec.gov/files/company_tickers.json", {
    headers: SEC_HEADERS,
  });

  if (!response.ok) {
    throw new Error("Unable to reach SEC ticker data.");
  }

  const companies = (await response.json()) as Record<string, { cik_str: number; ticker: string }>;
  const company = Object.values(companies).find((entry) => entry.ticker.toUpperCase() === ticker);

  if (!company) {
    return null;
  }

  return String(company.cik_str).padStart(10, "0");
}

async function getSubmissions(cik: string) {
  const response = await fetch(`https://data.sec.gov/submissions/CIK${cik}.json`, {
    headers: SEC_HEADERS,
  });

  if (!response.ok) {
    throw new Error("Unable to fetch SEC filing data.");
  }

  return response.json();
}

async function getFilingText(cik: string, accessionNumber: string, primaryDocument: string) {
  const accession = accessionNumber.replace(/-/g, "");
  const cikNumber = Number.parseInt(cik, 10);
  const response = await fetch(
    `https://www.sec.gov/Archives/edgar/data/${cikNumber}/${accession}/${primaryDocument}`,
    { headers: SEC_HEADERS },
  );

  if (!response.ok) {
    throw new Error("Unable to fetch the SEC filing document.");
  }

  return stripHtml(await response.text()).slice(0, 12000);
}

async function callGroq(prompt: string) {
  const apiKey = process.env.GROQ_API_KEY;

  if (!apiKey) {
    throw new Error("The analysis service is not configured.");
  }

  const response = await fetch("https://api.groq.com/openai/v1/chat/completions", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: "llama-3.3-70b-versatile",
      messages: [{ role: "user", content: prompt }],
      max_tokens: 1800,
      temperature: 0.3,
    }),
  });

  if (!response.ok) {
    throw new Error("The analysis service returned an error.");
  }

  const data = await response.json();
  const content = data?.choices?.[0]?.message?.content;

  if (typeof content !== "string") {
    throw new Error("The analysis service returned an empty response.");
  }

  return content;
}

function parseAnalysis(raw: string) {
  const clean = raw.replace(/```json/g, "").replace(/```/g, "").trim();

  try {
    return JSON.parse(clean);
  } catch {
    const match = clean.match(/\{[\s\S]*\}/);

    if (!match) {
      throw new Error("The analysis service returned invalid JSON.");
    }

    return JSON.parse(match[0]);
  }
}

export default async (request: Request, context: { params?: { ticker?: string } }) => {
  if (request.method !== "GET") {
    return jsonResponse({ detail: "Method not allowed." }, 405);
  }

  const url = new URL(request.url);
  const pathTicker = url.pathname.match(/\/api\/analyze\/([^/?#]+)/)?.[1];
  const ticker = (context.params?.ticker || pathTicker || "").trim().toUpperCase();
  const docType = (url.searchParams.get("doc_type") || "10-K").toUpperCase();

  if (!ticker) {
    return jsonResponse({ detail: "Ticker is required." }, 400);
  }

  try {
    const cik = await getCik(ticker);

    if (!cik) {
      return jsonResponse({ detail: `Ticker '${ticker}' was not found on SEC EDGAR.` }, 404);
    }

    const submissions = await getSubmissions(cik);
    const recent = submissions?.filings?.recent;
    const forms = recent?.form || [];
    const filingIndex = forms.findIndex((form: string) => form === docType);

    if (filingIndex === -1) {
      return jsonResponse({ detail: `No ${docType} filing was found for ${ticker}.` }, 404);
    }

    const companyName = submissions?.entityName || ticker;
    const sicDescription = submissions?.sicDescription || "";
    const filingDate = recent.filingDate[filingIndex];
    const accessionNumber = recent.accessionNumber[filingIndex];
    const primaryDocument = recent.primaryDocument[filingIndex];
    const filingText = await getFilingText(cik, accessionNumber, primaryDocument);

    const prompt = `You are a senior equity research analyst specializing in asset-heavy industries: mining, real estate, energy, infrastructure, banking, and homebuilding.

Analyze this ${docType} filing for ${companyName} (ticker: ${ticker}, SIC: ${sicDescription}), filed ${filingDate}.

FILING EXCERPT:
${filingText}

Return ONLY a valid JSON object, no markdown, no backticks, no explanation:
{
  "companyName": "full legal name",
  "ticker": "${ticker}",
  "docType": "${docType}",
  "sector": "Mining / Real Estate / Energy / Infrastructure / Banking / Homebuilding / Other",
  "filingDate": "${filingDate}",
  "headline": "one sentence on what this company does and its core asset base",
  "metrics": [
    {"label": "Revenue", "value": "e.g. $2.3B"},
    {"label": "Total Assets", "value": "e.g. $8.1B"},
    {"label": "Net Income", "value": "e.g. $340M"},
    {"label": "Debt/Equity", "value": "e.g. 1.2x"}
  ],
  "sectorAnalysis": {
    "title": "Sector-Specific Asset Read",
    "points": ["specific point", "specific point", "specific point"]
  },
  "businessModel": "2-3 sentences on how they make money and allocate capital",
  "managementSignals": "2-3 sentences on what management signals in the filing",
  "bullCase": "2-3 sentences on the strongest upside argument",
  "bearCase": "2-3 sentences on the strongest downside argument",
  "hiddenFactors": "2-3 sentences on what investors may underappreciate",
  "keyKPI": "one KPI investors should monitor",
  "flags": [
    {"type": "red", "text": "a specific concern"},
    {"type": "amber", "text": "something to watch"},
    {"type": "green", "text": "a positive signal"}
  ],
  "verdict": "2-3 sentence overall research verdict"
}`;

    const analysis = parseAnalysis(await callGroq(prompt));
    return jsonResponse(analysis);
  } catch (error) {
    const message = error instanceof Error ? error.message : "Analysis failed.";
    return jsonResponse({ detail: message }, 500);
  }
};

export const config = {
  path: "/api/analyze/:ticker",
};
