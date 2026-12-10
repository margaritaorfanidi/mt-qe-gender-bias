import pandas as pd

pd.set_option("display.max_columns", None)   # να μη κόβει στήλες με "..."
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 80)    # τα source/target κείμενα είναι μακριά

path = r"C:\Users\PGR0107O\OneDrive - AholdDelhaize.com\Desktop\project\data\train_data\gambit_plus_gendered_sources_all_targets_en-pt_cometkiwi.parquet"
df = pd.read_parquet(path)

print(df.shape)
print(df.dtypes)
print(df.head())
df.info()

print(df.shape)
print(pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "nulls": df.isna().sum(),
    "n_unique": df.nunique(),
    "example": df.iloc[0].astype(str).str[:60],
}))