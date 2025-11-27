# 🤖 Customer Churn Prediction

Modelo de Machine Learning para predição de churn de clientes com deploy via API REST.

## 🎯 Objetivo

Identificar clientes com alta probabilidade de cancelamento com **antecedência de 30 dias**,
permitindo ações proativas de retenção e redução do churn rate.

## 🏗️ Pipeline ML

```
Dados Brutos → EDA → Feature Engineering → Treinamento → Avaliação → MLflow → API Deploy
```

## 📊 Resultados

| Métrica | Valor |
|---------|-------|
| AUC-ROC | 0.89 |
| Precision | 0.84 |
| Recall | 0.81 |
| F1-Score | 0.82 |

## 🛠️ Tecnologias

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat&logo=mlflow&logoColor=white)

- **Python 3.11**, Pandas, NumPy, Scikit-learn
- **MLflow** — Tracking de experimentos e model registry
- **FastAPI** — Serving do modelo
- **SHAP** — Explicabilidade (XAI)
- **Matplotlib / Seaborn** — Visualizações

## 📁 Estrutura

```
customer-churn-prediction/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_training.ipynb
├── src/
│   ├── features/
│   ├── models/
│   └── api/
├── tests/
├── requirements.txt
└── README.md
```

## 🚀 Como executar

```bash
git clone https://github.com/carlosmateowall/customer-churn-prediction
cd customer-churn-prediction
pip install -r requirements.txt
jupyter notebook notebooks/01_eda.ipynb
```
