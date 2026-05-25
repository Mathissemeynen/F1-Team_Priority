import pandas as pd
df = pd.read_csv("calibration/base_table.csv")
fl = df[df["Type"] == "FASTEST_LAP"]
print(fl["ObservedAction"].value_counts())
print(f"\nTotal: {len(fl)}")