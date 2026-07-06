import pandas as pd

# 1. 파일 불러오기
companies = pd.read_csv(r'C:\apps\ubion_5_lecture\supply_chain_companies.csv')
edges = pd.read_csv(r'C:\apps\ubion_5_lecture\supply_chain_edges.csv')

# 2. Edges 파일에 존재하는 모든 종목코드(Source & Target) 추출
edge_codes = set(edges['소스코드'].unique()) | set(edges['타겟코드'].unique())

# 3. Edges에 있는 코드만 남기고 Companies 데이터 필터링
# (Companies의 첫 번째 컬럼이 종목코드인 것으로 식별됨)
filtered_companies = companies[companies.iloc[:, 0].isin(edge_codes)]

# 4. 결과 저장
filtered_companies.to_csv('C:\\apps\\ubion_5_lecture\\merged_supply_chain_data.csv', index=False)