# SRR + PMC 시스템 리스크 조기경보 시스템 (EWS)

## 프로젝트 개요
금융 뉴스 이벤트와 거시경제 데이터를 활용해 시스템 위기를 사전 감지하는 AI 기반 조기경보 시스템.
논문 기반: SRR (arXiv:2512.17185) × PMC (PMC11432077)

## 파일 구조
```
├── pmc_crisis_training.py   # PMC 모델 학습 (SHAP + Borda Count)
├── srr_gnn_training.py      # SRR GNN 학습 루프 (SAGEConv 3-hop)
├── realtime_pipeline.py     # SRR+PMC 통합 실시간 파이프라인
├── ews_dashboard.jsx        # React 웹 대시보드 (Bloomberg 스타일)
└── CLAUDE.md                # 이 파일
```

## 설치
```bash
pip install torch torch-geometric scikit-learn shap joblib \
            yfinance fredapi numpy pandas matplotlib
```

## 실행 순서
```bash
# 1. PMC 모델 학습 (5개 위기 데이터)
python pmc_crisis_training.py

# 2. SRR GNN 학습
python srr_gnn_training.py

# 3. 실시간 파이프라인 (시뮬레이션)
python realtime_pipeline.py --ticks 10 --interval 60

# 4. 실제 API 연동
python realtime_pipeline.py --live --fred_key "YOUR_FRED_API_KEY"
```

## 아키텍처
- **SRR (50%)**: 가격·신용·감성 3층 그래프 → SAGEConv GNN → 취약성 지수
- **PMC (50%)**: RF+GBM+ExtraTrees → SHAP+Borda → Logistic Regression (14변수)
- **결합**: 가중 평균 → 4단계 경보 (NORMAL/CAUTION/WARNING/CRISIS)

## 커버 위기
1980s S&L · 1997 아시아 · 2008 GFC · 2010 유로 · 2023 SVB

## 모델 성능
| 모델 | AUC | 비고 |
|------|-----|------|
| PMC  | 0.9958 | 5-Fold CV |
| SRR  | 0.9532 | Val AUC @ Epoch 68 |

## FRED API 키 발급
https://fred.stlouisfed.org/docs/api/api_key.html (무료)

## 주요 변수 (PMC 선택 14개)
1. financial_stress_index (Borda=75)
2. credit_spread_hy (Borda=72)
3. vix_level (Borda=69)
4. yield_curve_2s10s (Borda=62)
5. bank_tier1_ratio (Borda=59)
... (총 14개)
