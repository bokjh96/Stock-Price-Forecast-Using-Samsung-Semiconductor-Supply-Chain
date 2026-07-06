import yfinance as yf
import pandas as pd

# 1. 티커 및 기간 설정
ticker = "MU"  # 마이크론 테크놀로지
start_date = "2019-01-01"
end_date = "2025-12-31"

print(f"{ticker} 데이터를 다운로드 중입니다... ({start_date} ~ {end_date})")

# 2. Yahoo Finance에서 데이터 다운로드
# auto_adjust=True를 설정하면 배당락/액면분할 등이 반영된 수정주가(Adj Close) 기준으로 Open/High/Low/Close가 맞춰집니다.
df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True)

# 3. 데이터 확인
if df.empty:
    print("데이터를 가져오지 못했습니다. 티커나 날짜를 확인해주세요.")
else:
    print("다운로드 성공! 데이터 미리보기:")
    print(df.head())
    
    # 4. CSV 파일로 저장 (앞서 논의한 대체 지표 파일명으로 저장)
    save_path = "C:\\apps\\ubion_5_lecture\\bts_project\\dram_proxy.csv"
    df.to_csv(save_path)
    print(f"\n파일이 성공적으로 저장되었습니다: {save_path}")