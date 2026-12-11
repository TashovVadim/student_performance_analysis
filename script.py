"""
Анализ факторов успеваемости студентов.
Датасет: Student Performance Factors (Kaggle, CC0).
Запуск: python script.py
"""

from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120
Path("results").mkdir(exist_ok=True)

# ---------- 1. Загрузка ----------
DATA_PATH = Path("data/StudentPerformanceFactors.csv")
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Файл не найден: {DATA_PATH}. "
        "Скачайте датасет с Kaggle и положите CSV в папку data/."
    )

df = pd.read_csv(DATA_PATH)
print("Размер таблицы:", df.shape)
print(df.head())

# ---------- 2. Пропуски ----------
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print("\nСтолбцы с пропусками:\n", missing)

num_cols = df.select_dtypes(include=["int64", "float64"]).columns
for col in num_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].median())

cat_cols = df.select_dtypes(include=["object"]).columns
for col in cat_cols:
    if df[col].isnull().any():
        df[col] = df[col].fillna(df[col].mode()[0])

print("\nПропусков после обработки:", int(df.isnull().sum().sum()))

# ---------- 3. Матрица корреляций ----------
score_cols = ["Hours_Studied", "Attendance", "Previous_Scores",
              "Sleep_Hours", "Exam_Score"]
score_cols = [c for c in score_cols if c in df.columns]

corr = df[score_cols].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
plt.title("Матрица корреляций учебных показателей")
plt.tight_layout()
plt.savefig("results/correlation_heatmap.png", dpi=300)
plt.show()

# ---------- 4. Квантильная группировка ----------
df["Performance_Group"] = pd.qcut(
    df["Exam_Score"], q=4,
    labels=["Низкая", "Ниже средней", "Выше средней", "Высокая"]
)

group_stats = df.groupby("Performance_Group", observed=True).agg({
    "Hours_Studied": "mean",
    "Attendance": "mean",
    "Previous_Scores": "mean",
    "Exam_Score": ["mean", "min", "max", "count"]
}).round(2)

print("\nСредние показатели по квантильным группам:\n", group_stats)
group_stats.to_csv("results/group_stats.csv")

# ---------- 5. Дополнительные графики ----------
plt.figure(figsize=(8, 5))
plt.hist(df["Exam_Score"], bins=20, edgecolor="black")
plt.title("Распределение итогового балла")
plt.xlabel("Exam_Score")
plt.ylabel("Количество студентов")
plt.tight_layout()
plt.savefig("results/exam_score_hist.png", dpi=300)
plt.show()

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="Attendance", y="Exam_Score", alpha=0.4)
plt.title("Связь посещаемости и итогового балла")
plt.tight_layout()
plt.savefig("results/attendance_scatter.png", dpi=300)
plt.show()

print("\nГотово. Результаты в папке results/")