import os
import yfinance as yf

# KODEX 반도체 (코스피 반도체 업종 지수 추종 ETF)
ticker = "091160.KS"  
start_date = "2019-01-01"
end_date = "2025-12-31"

print("KOSPI 반도체 대리 변수 다운로드 중...")
df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True)

if not df.empty:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(base_dir, "kospi_semiconductor.csv")
    df.to_csv(save_path)
    print(f"다운로드 완료! '{save_path}' 파일이 생성되었습니다.")
else:
    print("다운로드 실패. 티커를 확인하세요.")