import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.float_format", "{:.2f}".format)

df = pd.read_csv("gym_members.csv")

print(df.shape)
print(df.describe())
print(df.isna().sum())
