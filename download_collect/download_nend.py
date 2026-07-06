import yfinance as yf

# 1. 티커 및 기간 설정 (NAND 대리 변수: 웨스턴 디지털)
ticker = "WDC"  
start_date = "2019-01-01"
end_date = "2025-12-31"

print(f"NAND 대리 변수({ticker}) 데이터를 다운로드 중입니다...")

# 2. Yahoo Finance에서 데이터 다운로드
df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=True)

if not df.empty:
    # 3. CSV 파일로 저장
    save_path = "nand_proxy.csv"
    df.to_csv(save_path)
    print(f"다운로드 완료! 파일이 성공적으로 저장되었습니다: {save_path}")
else:
    print("데이터를 가져오지 못했습니다.")