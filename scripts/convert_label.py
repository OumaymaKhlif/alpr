from pathlib import Path
import pandas as pd

csv_path = Path(r"C:\EasyOCR\trainer\all_data\en_train_extra\labels.csv")

df = pd.read_csv(csv_path, dtype=str).fillna("")
df["words"] = df["words"].str.replace("T", " ", regex=False)
df.to_csv(csv_path, index=False, encoding="utf-8")

print(df.head())