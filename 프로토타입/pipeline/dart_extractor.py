"""
================================================================================
삼성전자 반도체 공급망 기업 리스트 추출기
- DART 공시 데이터 기반 -
================================================================================

[프로젝트 개요]
이 코드는 DART(전자공시시스템)의 사업보고서 원문에서 
"주요 매출처"로 삼성전자를 기재한 기업들을 자동으로 찾아내는 파이프라인입니다.

[핵심 아이디어]
OpenDART API에는 "매출처/거래처"를 직접 조회하는 API가 없습니다.
→ 따라서 사업보고서 원문(HTML)을 다운로드하여 텍스트를 파싱하는 방식을 사용합니다.

[전체 흐름]
  STEP 1: 사전 준비 (API KEY 발급, 라이브러리 설치)
  STEP 2: DART 고유번호 파일 다운로드 (전체 기업 목록)
  STEP 3: 반도체 관련 상장기업 필터링
  STEP 4: 각 기업의 사업보고서 접수번호(rcept_no) 조회
  STEP 5: 사업보고서 원문 HTML 다운로드
  STEP 6: HTML에서 "삼성전자" 매출처 언급 파싱
  STEP 7: 결과 정리 및 Tier 분류
  STEP 8: 결과를 CSV/Excel로 저장

[주의사항]
- OpenDART API KEY가 필요합니다 (https://opendart.fss.or.kr 에서 무료 발급)
- API 호출 제한: 일 20,000건 (rate limit 주의)
- 전체 상장사 대상으로 돌리면 수 시간 소요 → 반도체 섹터만 필터링하여 효율화
================================================================================
"""

import requests
import zipfile
import xml.etree.ElementTree as ET
import pandas as pd
import re
import time
import os
import json
from io import BytesIO
from bs4 import BeautifulSoup


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: 사전 준비
# ══════════════════════════════════════════════════════════════════════════════
"""
[API KEY 발급 방법]
1. https://opendart.fss.or.kr 접속
2. 회원가입 (개인 가능)
3. "인증키 신청/관리" → "인증키 신청" 클릭
4. 용도를 선택하고 신청하면 즉시 발급됨 (40자리 문자열)

[필요 라이브러리 설치]
pip install requests pandas beautifulsoup4 lxml openpyxl
"""

# ★★★ 여기에 본인의 DART API KEY를 입력하세요 ★★★
DART_API_KEY = "YOUR_API_KEY_HERE"

# 기본 설정
BASE_URL = "https://opendart.fss.or.kr/api"
SAVE_DIR = "./dart_data"
os.makedirs(SAVE_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: DART 고유번호 파일 다운로드 (전체 기업 목록)
# ══════════════════════════════════════════════════════════════════════════════
"""
[왜 이 단계가 필요한가?]
DART API는 기업을 식별할 때 "고유번호(corp_code)" 8자리를 사용합니다.
종목코드(예: 005930)와는 다른 별도의 번호입니다.
따라서 먼저 전체 기업의 고유번호 목록을 다운로드해야 합니다.

[API 엔드포인트]
GET https://opendart.fss.or.kr/api/corpCode.xml
→ ZIP 파일로 응답 → 안에 CORPCODE.xml 파일이 들어있음
→ XML 파싱하면 약 90,000개 이상의 기업 목록을 얻을 수 있음

[반환 데이터 구조]
<list>
  <corp_code>00126380</corp_code>   ← DART 고유번호
  <corp_name>삼성전자</corp_name>    ← 기업명
  <stock_code>005930</stock_code>   ← 종목코드 (비상장은 빈값)
  <modify_date>20230101</modify_date>
</list>
"""

def step2_download_corp_codes():
    """전체 기업의 DART 고유번호 목록을 다운로드합니다."""
    
    print("=" * 60)
    print("STEP 2: DART 고유번호 파일 다운로드")
    print("=" * 60)
    
    url = f"{BASE_URL}/corpCode.xml"
    params = {"crtfc_key": DART_API_KEY}
    
    print(f"  → API 호출: {url}")
    response = requests.get(url, params=params)
    
    if response.status_code != 200:
        raise Exception(f"API 호출 실패: {response.status_code}")
    
    # ZIP 파일 해제
    print("  → ZIP 파일 해제 중...")
    with zipfile.ZipFile(BytesIO(response.content)) as zf:
        xml_data = zf.read("CORPCODE.xml")
    
    # XML 파싱 → DataFrame 변환
    print("  → XML 파싱 중...")
    root = ET.fromstring(xml_data)
    
    corp_list = []
    for item in root.findall("list"):
        corp_code = item.findtext("corp_code", "")
        corp_name = item.findtext("corp_name", "")
        stock_code = item.findtext("stock_code", "")    # 빈값이면 비상장
        modify_date = item.findtext("modify_date", "")
        
        corp_list.append({
            "corp_code": corp_code,
            "corp_name": corp_name,
            "stock_code": stock_code.strip(),
            "modify_date": modify_date
        })
    
    df = pd.DataFrame(corp_list)
    
    # 상장기업만 필터링 (stock_code가 있는 기업)
    df_listed = df[df["stock_code"] != ""].copy()
    
    print(f"  → 전체 기업: {len(df):,}개")
    print(f"  → 상장 기업: {len(df_listed):,}개")
    print(f"  → 예시: 삼성전자 고유번호 = "
          f"{df_listed[df_listed['corp_name']=='삼성전자']['corp_code'].values}")
    
    # 저장
    save_path = os.path.join(SAVE_DIR, "corp_codes.csv")
    df_listed.to_csv(save_path, index=False, encoding="utf-8-sig")
    print(f"  → 저장 완료: {save_path}")
    
    return df_listed


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: 반도체 관련 상장기업 필터링
# ══════════════════════════════════════════════════════════════════════════════
"""
[왜 필터링이 필요한가?]
전체 상장사(약 2,600개)의 사업보고서를 모두 파싱하면 시간이 너무 오래 걸립니다.
→ 반도체 관련 기업만 먼저 선별하여 효율을 높입니다.

[필터링 전략]
방법 A: 키워드 기반 필터링 (기업명에 반도체 관련 키워드 포함)
방법 B: KRX 업종 분류 활용 (반도체 및 반도체장비 섹터)
방법 C: 직접 작성한 반도체 관련 기업 목록 사용 (가장 정확)

이 코드에서는 방법 A + 방법 C를 결합합니다.
"""

# 반도체 공급망에 포함될 가능성이 높은 기업명 키워드
SEMICONDUCTOR_KEYWORDS = [
    "반도체", "세미", "실리콘", "웨이퍼", "에칭", "증착",
    "패키징", "테스트", "소재", "장비", "전자", "디스플레이",
    "포토", "리소", "CMP", "CVD", "PVD", "ALD",
    "PCB", "기판", "칩", "메모리", "파운드리", "팹",
]

# 이미 알려진 삼성전자 반도체 주요 협력사 종목코드 (시드 리스트)
# → 이 기업들은 반드시 분석 대상에 포함
KNOWN_SAMSUNG_SUPPLIERS = {
    # 장비 기업
    "036930": "주성엔지니어링",
    "005290": "동진쎄미켐",
    "950170": "JTC",
    "357780": "솔브레인",
    "240810": "원익IPS",
    "104460": "디아이티",
    "131970": "테스나",
    "039030": "이오테크닉스",
    "140860": "파크시스템스",
    "950130": "엑시콘",
    "054450": "텔레칩스",
    "222160": "NPX",
    "025560": "미래산업",
    "335890": "비에이치",
    "166090": "하나머티리얼즈",
    "033640": "네패스",
    "089030": "테크윙",
    "272110": "케이엔제이",
    "347770": "핌스",
    "319660": "피에스케이",
    "069540": "라이트론",
    "357550": "석경에이티",
    "950110": "SFA반도체",
    "036540": "SFA",
    "123040": "엠에스오토텍",
    "322180": "티라유텍",
    "217190": "제너셈",
    "317870": "엔바이오니아",
    "195990": "에이비프로바이오",
    "336570": "원텍",
    "092070": "세원이앤씨",
    "404950": "DB하이텍",
    "000660": "SK하이닉스",          # 비교 대상
    "042700": "한미반도체",
    "016610": "DB금융투자",
    "058470": "리노공업",
    "095340": "ISC",
    "045970": "코아시아",
    "302920": "더블유에스아이",
    "263750": "펌텍코리아",
    "064760": "티씨케이",
    "086390": "유니테스트",
    "007810": "코리아써키트",
    "036810": "에프에스티",
    "109820": "실리콘투",
    "222670": "플레이위드",
}


def step3_filter_semiconductor_companies(df_corps):
    """반도체 관련 기업만 필터링합니다."""
    
    print("\n" + "=" * 60)
    print("STEP 3: 반도체 관련 기업 필터링")
    print("=" * 60)
    
    # 방법 A: 키워드 매칭
    keyword_pattern = "|".join(SEMICONDUCTOR_KEYWORDS)
    mask_keyword = df_corps["corp_name"].str.contains(
        keyword_pattern, case=False, na=False
    )
    
    # 방법 C: 알려진 협력사 리스트
    mask_known = df_corps["stock_code"].isin(KNOWN_SAMSUNG_SUPPLIERS.keys())
    
    # A + C 합집합
    df_filtered = df_corps[mask_keyword | mask_known].copy()
    
    # 삼성전자 자체는 분석 대상에서 제외 (원청이므로)
    df_filtered = df_filtered[df_filtered["corp_name"] != "삼성전자"]
    
    # 중복 제거
    df_filtered = df_filtered.drop_duplicates(subset=["corp_code"])
    
    print(f"  → 키워드 매칭: {mask_keyword.sum()}개")
    print(f"  → 알려진 협력사: {mask_known.sum()}개")
    print(f"  → 최종 분석 대상: {len(df_filtered)}개")
    print(f"  → 상위 10개 기업: {df_filtered['corp_name'].head(10).tolist()}")
    
    return df_filtered


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4: 각 기업의 사업보고서 접수번호(rcept_no) 조회
# ══════════════════════════════════════════════════════════════════════════════
"""
[왜 접수번호가 필요한가?]
사업보고서 원문을 다운로드하려면 "접수번호(rcept_no)"가 필요합니다.
접수번호는 공시 검색 API를 통해 조회할 수 있습니다.

[API 엔드포인트]
GET https://opendart.fss.or.kr/api/list.json
  ?crtfc_key={API_KEY}
  &corp_code={고유번호}
  &bgn_de={시작일}
  &end_de={종료일}
  &pblntf_ty=A          ← 정기공시만
  &pblntf_detail_ty=A001 ← 사업보고서만 (반기=A002, 분기=A003)
  &last_reprt_at=Y       ← 최종보고서만 (정정 제외)

[응답 예시]
{
  "list": [{
    "rcept_no": "20240315000798",   ← 이 번호를 사용
    "corp_name": "주성엔지니어링",
    "report_nm": "사업보고서 (2023.12)",
    "rcept_dt": "2024-03-15",
    ...
  }]
}
"""

def step4_get_report_numbers(df_companies, target_year="2023"):
    """각 기업의 최신 사업보고서 접수번호를 조회합니다."""
    
    print("\n" + "=" * 60)
    print(f"STEP 4: {target_year}년 사업보고서 접수번호 조회")
    print("=" * 60)
    
    url = f"{BASE_URL}/list.json"
    results = []
    total = len(df_companies)
    
    for idx, row in df_companies.iterrows():
        corp_code = row["corp_code"]
        corp_name = row["corp_name"]
        
        params = {
            "crtfc_key": DART_API_KEY,
            "corp_code": corp_code,
            "bgn_de": f"{target_year}0101",      # 해당 연도 시작
            "end_de": f"{int(target_year)+1}1231", # 다음 해 말까지 (보고서 제출 시차)
            "pblntf_ty": "A",                     # 정기공시
            "last_reprt_at": "Y",                 # 최종보고서만
        }
        
        try:
            resp = requests.get(url, params=params)
            data = resp.json()
            
            if data.get("status") == "000" and data.get("list"):
                # "사업보고서"만 필터링
                for item in data["list"]:
                    if "사업보고서" in item.get("report_nm", ""):
                        results.append({
                            "corp_code": corp_code,
                            "corp_name": corp_name,
                            "stock_code": row["stock_code"],
                            "rcept_no": item["rcept_no"],
                            "report_nm": item["report_nm"],
                            "rcept_dt": item["rcept_dt"],
                        })
                        break  # 가장 최근 사업보고서 1건만
            
            # 진행상황 출력
            current = len(results)
            print(f"  → [{current}/{total}] {corp_name}: "
                  f"{'발견' if results and results[-1]['corp_name']==corp_name else '없음'}")
            
        except Exception as e:
            print(f"  → [에러] {corp_name}: {e}")
        
        # ★ API 호출 제한 방지 (초당 약 2~3건)
        time.sleep(0.4)
    
    df_reports = pd.DataFrame(results)
    print(f"\n  → 사업보고서 확보: {len(df_reports)}개 기업")
    
    return df_reports


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5: 사업보고서 원문 HTML 다운로드
# ══════════════════════════════════════════════════════════════════════════════
"""
[사업보고서 원문 구조]
하나의 사업보고서는 여러 개의 "하위 문서(sub_docs)"로 구성됩니다.
예: "I. 회사의 개요", "II. 사업의 내용", "III. 재무에 관한 사항" 등

매출처 정보는 주로 다음 섹션에 있습니다:
  - "II. 사업의 내용" → "매출 및 수주상황" 또는 "매출에 관한 사항"
  - "주요 매출처" / "주요 거래처" 테이블

[2단계 접근]
  5-1. 접수번호로 하위 문서 목록 조회
  5-2. "사업의 내용" 관련 문서의 HTML 다운로드

[API 엔드포인트 - 하위 문서 목록]
GET https://opendart.fss.or.kr/api/document.xml
  ?crtfc_key={API_KEY}
  &rcept_no={접수번호}
→ ZIP 파일로 응답 → 안에 여러 HTML 파일이 들어있음
"""

def step5_download_report_html(rcept_no, corp_name):
    """
    사업보고서 원문(전체 HTML)을 다운로드합니다.
    
    DART의 document.xml API는 보고서 전체를 ZIP으로 제공합니다.
    ZIP 안에는 여러 HTML 파일이 들어있고,
    그 중 "사업의 내용" 관련 파일을 찾아 파싱합니다.
    """
    
    url = f"{BASE_URL}/document.xml"
    params = {
        "crtfc_key": DART_API_KEY,
        "rcept_no": rcept_no,
    }
    
    try:
        resp = requests.get(url, params=params)
        
        if resp.status_code != 200:
            return None
        
        # ZIP 해제 → 모든 HTML 파일의 텍스트를 합침
        html_contents = {}
        with zipfile.ZipFile(BytesIO(resp.content)) as zf:
            for filename in zf.namelist():
                if filename.endswith((".html", ".htm", ".xml")):
                    raw = zf.read(filename)
                    # 인코딩 처리 (EUC-KR 또는 UTF-8)
                    for encoding in ["utf-8", "euc-kr", "cp949"]:
                        try:
                            text = raw.decode(encoding)
                            html_contents[filename] = text
                            break
                        except UnicodeDecodeError:
                            continue
        
        return html_contents
    
    except Exception as e:
        print(f"    [다운로드 에러] {corp_name}: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6: HTML에서 "삼성전자" 매출처 언급 파싱
# ══════════════════════════════════════════════════════════════════════════════
"""
[핵심 로직]
사업보고서 HTML에서 다음을 탐색합니다:
  1. "삼성전자"라는 텍스트가 포함된 테이블을 찾음
  2. 해당 테이블 주변에 "매출", "거래처", "납품", "공급" 등의 키워드가 있는지 확인
  3. 테이블에서 매출 비중(%) 수치를 추출

[파싱이 어려운 이유]
- 각 기업마다 사업보고서의 HTML 구조가 다름 (표준화 안 됨)
- 테이블 형식, 항목명, 구조가 제각각
- 따라서 여러 패턴을 시도하는 유연한 파싱 로직 필요

[추출 대상 정보]
- 삼성전자가 매출처로 언급되었는지 (True/False)
- 매출 비중 (%) - 가능한 경우
- 언급된 섹션/문맥
"""

def step6_parse_samsung_mention(html_contents, corp_name):
    """
    사업보고서 HTML에서 삼성전자가 주요 매출처로 언급되었는지 분석합니다.
    
    Returns:
        dict: {
            "mentioned": True/False,        # 삼성전자 언급 여부
            "context": "매출처 테이블...",     # 언급된 문맥
            "revenue_pct": 45.2,             # 매출 비중 (%) - 추출 가능 시
            "section": "사업의 내용",         # 발견된 섹션명
            "confidence": "high/medium/low"  # 신뢰도
        }
    """
    
    if not html_contents:
        return {"mentioned": False, "context": "", "revenue_pct": None, 
                "section": "", "confidence": "none"}
    
    result = {
        "mentioned": False,
        "context": "",
        "revenue_pct": None,
        "section": "",
        "confidence": "none"
    }
    
    # 모든 HTML 파일을 순회
    for filename, html_text in html_contents.items():
        
        # BeautifulSoup으로 파싱
        soup = BeautifulSoup(html_text, "lxml")
        full_text = soup.get_text(separator=" ", strip=True)
        
        # ── 1차 필터: "삼성전자"가 아예 없으면 스킵 ──
        if "삼성전자" not in full_text and "삼성" not in full_text:
            continue
        
        # ── 2차: 매출 관련 문맥에서 삼성전자 언급 찾기 ──
        # 매출/거래처 관련 키워드 근처에 삼성전자가 있는지 확인
        revenue_keywords = [
            "매출", "거래처", "납품", "공급", "수주", "판매",
            "매출처", "거래선", "고객사", "수요처", "원청"
        ]
        
        # 테이블에서 삼성전자 찾기 (가장 정확한 방법)
        tables = soup.find_all("table")
        for table in tables:
            table_text = table.get_text(separator=" ", strip=True)
            
            if "삼성전자" not in table_text and "삼성" not in table_text:
                continue
            
            # 이 테이블 주변에 매출 관련 키워드가 있는지 확인
            has_revenue_context = any(kw in table_text for kw in revenue_keywords)
            
            # 테이블 바로 위의 제목/텍스트도 확인
            prev_sibling = table.find_previous(
                ["h1", "h2", "h3", "h4", "h5", "p", "span", "b", "strong"]
            )
            if prev_sibling:
                prev_text = prev_sibling.get_text(strip=True)
                has_revenue_context = has_revenue_context or any(
                    kw in prev_text for kw in revenue_keywords
                )
            
            if has_revenue_context:
                result["mentioned"] = True
                result["section"] = filename
                
                # 테이블에서 매출 비중(%) 추출 시도
                pct = _extract_revenue_percentage(table, "삼성전자")
                if pct is not None:
                    result["revenue_pct"] = pct
                    result["confidence"] = "high"
                else:
                    result["confidence"] = "medium"
                
                # 컨텍스트 저장 (테이블의 텍스트, 최대 500자)
                result["context"] = table_text[:500]
                
                return result  # 찾았으면 종료
        
        # ── 3차: 테이블 외에도 본문에서 매출 문맥 확인 ──
        # "삼성전자" 주변 ±200자를 확인
        for match in re.finditer(r"삼성전자|삼성", full_text):
            start = max(0, match.start() - 200)
            end = min(len(full_text), match.end() + 200)
            surrounding = full_text[start:end]
            
            if any(kw in surrounding for kw in revenue_keywords):
                result["mentioned"] = True
                result["context"] = surrounding
                result["section"] = filename
                result["confidence"] = "low"  # 테이블이 아닌 본문 언급
                return result
    
    return result


def _extract_revenue_percentage(table, company_name):
    """
    HTML 테이블에서 특정 회사의 매출 비중(%)을 추출합니다.
    
    [테이블 구조 예시]
    | 거래처명   | 매출액(백만원) | 비중(%) |
    |-----------|-------------|---------|
    | 삼성전자   | 150,000     | 45.2    |
    | A사       | 80,000      | 24.1    |
    """
    rows = table.find_all("tr")
    
    for row in rows:
        cells = row.find_all(["td", "th"])
        row_text = " ".join(cell.get_text(strip=True) for cell in cells)
        
        if company_name in row_text or "삼성" in row_text:
            # 숫자 + % 패턴 찾기
            pct_matches = re.findall(r"(\d+\.?\d*)\s*%", row_text)
            if pct_matches:
                return float(pct_matches[0])
            
            # % 기호 없이 소수점 숫자만 있는 경우 (0~100 범위)
            num_matches = re.findall(r"(\d+\.\d+)", row_text)
            for num in num_matches:
                val = float(num)
                if 0 < val <= 100:
                    return val
    
    return None


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7: 전체 파이프라인 실행 및 Tier 분류
# ══════════════════════════════════════════════════════════════════════════════
"""
[Tier 분류 기준]
Tier 1 (직접 협력사):
  - 삼성전자 매출 비중 20% 이상
  - 또는 사업보고서에서 삼성전자를 최대 매출처로 기재

Tier 2 (간접 협력사):
  - 삼성전자 매출 비중 5~20%
  - 또는 Tier 1 기업에 대한 매출이 높은 기업
  
Tier 3 (연관 기업):
  - 삼성전자 매출 비중 5% 미만
  - 또는 반도체 산업에 속하지만 직접 거래 관계가 약한 기업

[매출 비중을 추출하지 못한 경우]
  → "mentioned" 여부와 confidence 수준으로 분류
"""

def step7_classify_tiers(analysis_results):
    """분석 결과를 Tier별로 분류합니다."""
    
    print("\n" + "=" * 60)
    print("STEP 7: Tier 분류")
    print("=" * 60)
    
    for r in analysis_results:
        if not r["mentioned"]:
            r["tier"] = "unrelated"  # 삼성전자 매출처 언급 없음
            continue
        
        pct = r["revenue_pct"]
        conf = r["confidence"]
        
        if pct is not None:
            if pct >= 20:
                r["tier"] = "Tier 1"
            elif pct >= 5:
                r["tier"] = "Tier 2"
            else:
                r["tier"] = "Tier 3"
        else:
            # 비중을 추출하지 못한 경우, confidence로 판단
            if conf == "high" or conf == "medium":
                r["tier"] = "Tier 1 (추정)"
            else:
                r["tier"] = "Tier 2 (추정)"
    
    # 통계 출력
    df_result = pd.DataFrame(analysis_results)
    tier_counts = df_result["tier"].value_counts()
    print(f"\n  분류 결과:")
    for tier, count in tier_counts.items():
        print(f"    {tier}: {count}개")
    
    return analysis_results


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8: 결과 저장 (CSV & Excel)
# ══════════════════════════════════════════════════════════════════════════════

def step8_save_results(analysis_results):
    """분석 결과를 CSV와 Excel로 저장합니다."""
    
    print("\n" + "=" * 60)
    print("STEP 8: 결과 저장")
    print("=" * 60)
    
    df = pd.DataFrame(analysis_results)
    
    # 삼성전자 관련 기업만 필터링
    df_samsung = df[df["mentioned"] == True].copy()
    df_samsung = df_samsung.sort_values(
        by=["tier", "revenue_pct"], 
        ascending=[True, False],
        na_position="last"
    )
    
    # 출력 컬럼 정리
    output_columns = [
        "corp_name", "stock_code", "tier", "revenue_pct",
        "confidence", "context", "rcept_no", "corp_code"
    ]
    existing_cols = [c for c in output_columns if c in df_samsung.columns]
    df_output = df_samsung[existing_cols]
    
    # CSV 저장
    csv_path = os.path.join(SAVE_DIR, "samsung_semiconductor_suppliers.csv")
    df_output.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"  → CSV 저장: {csv_path}")
    
    # Excel 저장
    xlsx_path = os.path.join(SAVE_DIR, "samsung_semiconductor_suppliers.xlsx")
    df_output.to_excel(xlsx_path, index=False, sheet_name="삼성전자_협력사")
    print(f"  → Excel 저장: {xlsx_path}")
    
    # 전체 결과도 저장 (삼성 미관련 포함)
    all_path = os.path.join(SAVE_DIR, "all_analysis_results.csv")
    df.to_csv(all_path, index=False, encoding="utf-8-sig")
    print(f"  → 전체 결과 저장: {all_path}")
    
    # 요약 출력
    print(f"\n  ★ 삼성전자 반도체 관련 기업: {len(df_samsung)}개 발견")
    print(f"\n  상위 기업:")
    for _, row in df_output.head(10).iterrows():
        pct_str = f"{row['revenue_pct']:.1f}%" if pd.notna(row.get('revenue_pct')) else "미확인"
        print(f"    [{row['tier']}] {row['corp_name']} ({row['stock_code']}) - 매출비중: {pct_str}")
    
    return df_output


# ══════════════════════════════════════════════════════════════════════════════
# 메인 실행 함수
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(target_year="2023"):
    """
    전체 파이프라인을 실행합니다.
    
    Args:
        target_year: 분석할 사업보고서 연도 (기본: 2023)
    
    [예상 소요 시간]
    - STEP 2: ~10초
    - STEP 3: ~1초
    - STEP 4: 분석 대상 수 × 0.4초 (예: 200개 → ~80초)
    - STEP 5+6: 분석 대상 수 × 2~3초 (예: 200개 → ~8분)
    - 전체: 약 10~15분 (반도체 섹터만 필터링한 경우)
    """
    
    print("╔" + "═" * 58 + "╗")
    print("║  삼성전자 반도체 공급망 기업 추출 파이프라인 시작       ║")
    print("║  대상 연도: " + target_year + "                                      ║")
    print("╚" + "═" * 58 + "╝")
    
    if DART_API_KEY == "YOUR_API_KEY_HERE":
        print("\n⚠️  DART_API_KEY를 설정해주세요!")
        print("   https://opendart.fss.or.kr 에서 무료 발급 가능합니다.")
        return None
    
    # STEP 2: 기업 목록 다운로드
    df_corps = step2_download_corp_codes()
    
    # STEP 3: 반도체 기업 필터링
    df_semi = step3_filter_semiconductor_companies(df_corps)
    
    # STEP 4: 사업보고서 접수번호 조회
    df_reports = step4_get_report_numbers(df_semi, target_year)
    
    if len(df_reports) == 0:
        print("\n⚠️  사업보고서를 찾을 수 없습니다. 연도를 확인해주세요.")
        return None
    
    # STEP 5 + 6: 원문 다운로드 & 삼성전자 매출처 파싱
    print("\n" + "=" * 60)
    print("STEP 5+6: 사업보고서 원문 분석")
    print("=" * 60)
    
    analysis_results = []
    total = len(df_reports)
    
    for idx, row in df_reports.iterrows():
        print(f"\n  [{idx+1}/{total}] {row['corp_name']} 분석 중...")
        
        # 5. HTML 다운로드
        html_contents = step5_download_report_html(
            row["rcept_no"], row["corp_name"]
        )
        
        # 6. 삼성전자 매출처 파싱
        parse_result = step6_parse_samsung_mention(
            html_contents, row["corp_name"]
        )
        
        # 기업 정보 + 파싱 결과 합치기
        parse_result.update({
            "corp_code": row["corp_code"],
            "corp_name": row["corp_name"],
            "stock_code": row["stock_code"],
            "rcept_no": row["rcept_no"],
        })
        
        analysis_results.append(parse_result)
        
        status = "✓ 발견" if parse_result["mentioned"] else "✗ 미발견"
        pct = parse_result.get("revenue_pct")
        pct_str = f" ({pct:.1f}%)" if pct else ""
        print(f"    → 삼성전자 매출처: {status}{pct_str}")
        
        # API 호출 제한 방지
        time.sleep(1.0)
    
    # STEP 7: Tier 분류
    analysis_results = step7_classify_tiers(analysis_results)
    
    # STEP 8: 결과 저장
    df_output = step8_save_results(analysis_results)
    
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║  파이프라인 완료!                                     ║")
    print("╚" + "═" * 58 + "╝")
    
    return df_output


# ══════════════════════════════════════════════════════════════════════════════
# 실행
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    result = run_pipeline(target_year="2023")
