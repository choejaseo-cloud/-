import os, json, re
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional
import httpx
from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPBasic, HTTPBasicCredentials
import secrets
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
APP_USERNAME = os.getenv("APP_USERNAME", "owner")
APP_PASSWORD = os.getenv("APP_PASSWORD", "")
security = HTTPBasic()

def require_auth(credentials: HTTPBasicCredentials = Depends(security)):
    ok_user = secrets.compare_digest(credentials.username, APP_USERNAME)
    ok_pass = bool(APP_PASSWORD) and secrets.compare_digest(credentials.password, APP_PASSWORD)
    if not (ok_user and ok_pass):
        from fastapi import status
        from fastapi.responses import Response
        raise HTTPException(status_code=401, detail="로그인이 필요합니다.", headers={"WWW-Authenticate": "Basic"})
    return credentials.username
DATA_FILE = Path("data/cases.json")
DATA_FILE.parent.mkdir(exist_ok=True)
if not DATA_FILE.exists():
    DATA_FILE.write_text("[]", encoding="utf-8")

app = FastAPI(title="장기렌트 영업 AI", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory="static"), name="static")

FINANCE = [
    {"id":"hana","name":"하나캐피탈","official":"https://www.hanacarpay.co.kr/","status":"공개 상품조건 확인","note":"공개된 제휴 상품 안내: 개인·개인사업자·법인사업자, 12~60개월, 승용차(국산·수입) 안내. 실제 심사와 세부 취급은 공식 확인 필요."},
    {"id":"kb","name":"KB캐피탈","official":"https://www.kbcapital.co.kr/prdt/car/carFnnc.kbc?prdtCd=5010000015","status":"공식 장기렌터카 상품 확인","note":"공식 상품 안내: 개인·개인사업자·법인, 12~60개월, 국산차 및 국내 시판 수입차 일부, 운전자 연령·운전경력 조건 안내. 저신용·연체 등 취급 제한 가능."},
    {"id":"hyundai","name":"현대캐피탈","official":"https://www.hyundaicapital.com/nwcafn/ltmrtlc/CPNCLC0101.hc","status":"공식 장기렌터카 상품 확인","note":"공식 상품 안내: 국산 승용차 15인승 이하, 12~60개월, 연간 주행거리 선택, 반납·매입·연장. 공개 상품조건은 승인율을 뜻하지 않음."},
    {"id":"lotte","name":"롯데렌터카","official":"https://www.lotterentacar.net/hp/kor/sinchajang/longTermRent/personal.do","status":"공식 심사절차·보증조건 확인","note":"공식 안내: 개별 심사 진행, 신용조건 등에 따라 보증금·보증보험·연대보증 요청 가능. 낮은 신용점수만으로 승인/거절 단정 불가."},
    {"id":"jb","name":"JB우리캐피탈","official":"https://www.jbcapital.co.kr/","status":"공식 취급·심사조건 확인 필요","note":"제휴 상품 페이지에서 장기렌터카 상품조건이 노출되는 사례가 있으나, 공식 상품 페이지·현재 취급 여부·심사 기준은 JB 공식 채널에서 재확인 필요."},
]

class Customer(BaseModel):
    customer_type: str
    occupation: Optional[str] = ""
    industry: Optional[str] = ""
    employment_years: Optional[str] = ""
    business_years: Optional[str] = ""
    income_band: Optional[str] = ""
    income_proof: Optional[str] = ""
    credit_band: Optional[str] = ""
    delinquency: Optional[str] = ""
    debt_status: Optional[str] = ""
    restructuring: Optional[str] = ""
    vehicle: Optional[str] = ""
    vehicle_price: Optional[str] = ""
    budget: Optional[str] = ""
    term: Optional[str] = "48개월"
    deposit: Optional[str] = ""
    prepayment: Optional[str] = ""
    annual_km: Optional[str] = ""
    driver_age: Optional[str] = ""
    notes: Optional[str] = ""

class Case(BaseModel):
    customer_type: str
    finance: str
    result: str
    credit_band: Optional[str] = ""
    occupation: Optional[str] = ""
    income_proof: Optional[str] = ""
    business_years: Optional[str] = ""
    vehicle_price: Optional[str] = ""
    deposit: Optional[str] = ""
    conditions: Optional[str] = ""
    date: Optional[str] = ""
    source_note: Optional[str] = ""

async def ask_gemini(system: str, prompt: str):
    if not GEMINI_API_KEY:
        raise HTTPException(503, "서버에 GEMINI_API_KEY가 설정되지 않았습니다. 관리자 설정이 필요합니다.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.15, "responseMimeType": "application/json"}
    }
    async with httpx.AsyncClient(timeout=180) as c:
        try:
            r = await c.post(url, headers={"x-goog-api-key": GEMINI_API_KEY}, json=payload)
            r.raise_for_status()
            data = r.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except httpx.HTTPStatusError as e:
            detail = e.response.text[:600]
            raise HTTPException(502, f"Gemini API 오류: {detail}")
        except (httpx.TimeoutException, KeyError, IndexError) as e:
            raise HTTPException(504, f"Gemini 응답 오류 또는 시간 초과: {str(e)[:200]}")

def load_cases():
    try: return json.loads(DATA_FILE.read_text(encoding="utf-8"))
    except: return []

@app.get("/", response_class=HTMLResponse)
def home(_user: str = Depends(require_auth)):
    return Path("static/index.html").read_text(encoding="utf-8")

@app.get("/api/config")
def config(_user: str = Depends(require_auth)):
    return {"finances":FINANCE,"models":{"analyst":GEMINI_MODEL,"reviewer":GEMINI_MODEL,"judge":GEMINI_MODEL},"provider":"Google Gemini API"}

@app.get("/api/health")
def health():
    return {"ok": bool(GEMINI_API_KEY), "provider":"Google Gemini API", "model":GEMINI_MODEL, "error": None if GEMINI_API_KEY else "GEMINI_API_KEY 미설정"}

@app.get("/api/cases")
def cases(_user: str = Depends(require_auth)):
    return load_cases()

@app.post("/api/cases")
def add_case(c: Case, _user: str = Depends(require_auth)):
    rows=load_cases()
    row=c.model_dump()
    row["recorded_at"]=datetime.now(timezone.utc).isoformat()
    rows.append(row)
    DATA_FILE.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    return {"ok":True,"count":len(rows)}

@app.post("/api/analyze")
async def analyze(c: Customer, _user: str = Depends(require_auth)):
    finance_context=json.dumps(FINANCE,ensure_ascii=False,indent=2)
    cases_context=json.dumps(load_cases()[-300:],ensure_ascii=False,indent=2)
    customer=json.dumps(c.model_dump(),ensure_ascii=False,indent=2)
    system=("당신은 대한민국 장기렌터카 영업지원 분석가다. 고객에게 불리한 차별이나 추측을 하지 말고, "
      "확인된 사실·미확인 정보·가설을 구분하라. 금융사의 비공개 내부 심사기준, 승인율, 커트라인을 아는 척하지 말라. "
      "공개된 자료만으로 특정 금융사 승인확률을 숫자로 만들지 말라. 고객이 제공한 민감정보는 최소한으로 다루고 "
      "주민등록번호·계좌번호·신분증 등은 요구하지 말라. 반드시 JSON 형식으로 응답하라.")
    prompt=f"""
고객정보:
{customer}

금융사 공식 확인 링크와 현재 검증상태:
{finance_context}

사용자가 직접 기록한 과거 심사사례(출처·날짜·조건을 참고하고, 표본이 작으면 일반화 금지):
{cases_context}

고객정보를 분석해 다음 JSON 구조로 작성하라.
{{
 "customer_profile": "고객유형과 계약상황 요약",
 "missing_information": ["추가로 필요한 정보"],
 "risk_factors": [{{"item":"항목","impact":"왜 심사에 영향을 줄 수 있는지","confidence":"높음/중간/낮음"}}],
 "finance_assessment": [
  {{"finance":"하나캐피탈","fit":"조건 적합성: 적합/조건부/불명/부적합","approval_view":"승인 전망: 긍정 검토/조건부 검토/위험요소 확인/자료 부족","basis":"근거","unknowns":"확인되지 않은 기준","next_check":"담당자에게 확인할 질문"}}
 ],
 "route_comparison": {{"capital_route":"캐피탈 검토 방향","no_screening_route":"무심사 상품 검토 방향","recommendation":"캐피탈 우선 검토/무심사 우선 검토/양쪽 조건 비교/자료 부족","reason":"이유"}},
 "approval_priority": ["우선 확인할 금융사. 내부 승인율 순위가 아니라 공개 적합성 및 확인 가능성을 기준으로 하며 근거를 명시"],
 "conditions_to_compare": ["월 렌트료, 보증금, 선납금, 기간, 주행거리, 중도해지, 정비, 만기조건"],
 "vehicle_alternatives": ["동급·예산대 대체차량 후보와 추천 이유. 가격이나 재고를 확인하지 않았다면 단정 금지"],
 "sales_talk": "고객에게 사용할 상담 멘트",
 "sales_next_steps": ["다음 영업 행동"],
 "limitations": ["승인 보장 불가, 최신 내부 심사기준 미확인 등"]
}}
finance_assessment에는 금융사 5곳을 모두 포함하라. JB우리캐피탈은 장기렌트 공식 취급 여부가 확인되지 않으면 그 사실을 명시하라.
"""
    raw=await ask_gemini(system,prompt)
    review_system=("너는 엄격한 리스크 검토자다. 원 분석에서 근거 없는 승인 우위, 허위 승인확률, 금융사 내부 기준을 아는 척한 부분, "
      "개인정보 과다사용, 오래된 사례의 일반화를 찾아 수정하라. 반드시 수정된 JSON만 출력하라.")
    reviewed=await ask_gemini(review_system,f"고객정보:\n{customer}\n분석초안:\n{raw}\n금융사 정보:\n{finance_context}")
    judge_system=("너는 최종 심판이다. 이전 검토 결과를 종합하되 근거 없는 순위나 승인율은 만들지 않는다. "
      "확실하지 않은 내용은 '자료 부족'으로 표시하고, 반드시 유효한 JSON만 출력한다.")
    final=await ask_gemini(judge_system,f"고객정보:\n{customer}\n초안:\n{raw}\n비판 검토:\n{reviewed}\nJSON 구조를 유지한 최종 결과를 작성하라.")
    try:
        cleaned=re.sub(r"^```(?:json)?|```$","",final.strip(),flags=re.I|re.M).strip()
        parsed=json.loads(cleaned)
    except Exception:
        parsed={"raw_final":final,"draft":raw,"review":reviewed,"parse_warning":"모델 출력이 JSON 형식이 아니어서 원문으로 표시합니다."}
    return {"customer":c.model_dump(),"analysis":parsed,"models":{"analyst":GEMINI_MODEL,"reviewer":GEMINI_MODEL,"judge":GEMINI_MODEL},"case_count":len(load_cases())}

@app.get("/api/export")
def export(_user: str = Depends(require_auth)):
    return {"cases":load_cases()}
