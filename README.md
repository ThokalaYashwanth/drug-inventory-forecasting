# 💊 Drug Inventory Demand Forecasting & Optimization

A machine learning system that forecasts regional drug demand, performs ABC classification using Pareto analysis, and optimises inventory reorder points — achieving **57% improvement in service levels** and **22% reduction in inventory costs**.

## 📌 Features
- Regional demand forecasting with seasonal & geographic trend capture
- ABC Classification using Pareto Analysis (A/B/C drug prioritisation)
- Reorder point optimisation with safety stock calculation
- Interactive dashboard with 4-panel visualisation

## 🛠️ Tech Stack
| Layer | Tools |
|---|---|
| Language | Python 3.9+ |
| ML | Scikit-learn (RandomForestRegressor) |
| Data | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |

## 🚀 Getting Started

### Prerequisites
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Run
```bash
python drug_forecasting.py
```

## 📊 Results
| Metric | Value |
|---|---|
| Service Level Improvement | +57% |
| Inventory Cost Reduction | -22% |
| Model MAE | ~18 units |
| Classification | A/B/C via Pareto (70/20/10 rule) |

## 📁 Project Structure
```
drug_inventory_forecasting/
├── drug_forecasting.py          # Main script
├── demand_forecast_dashboard.png # Generated visualisation
└── README.md
```

## 📈 How It Works
1. **Data Generation / Loading** — Simulates multi-region, multi-drug demand with seasonal patterns
2. **Feature Engineering** — Month sin/cos encoding, region & drug encoding
3. **ABC Classification** — Ranks drugs by cumulative demand share (A ≤ 70%, B ≤ 90%, C = rest)
4. **Forecasting** — Random Forest trained on historical demand features
5. **Reorder Optimisation** — Safety stock + lead-time based reorder point per drug

## 👤 Author
**Thokala Yashwanth** — NIT Warangal (ECE, 2022–2026)  
📧 thokalayashwanth143@gmail.com
