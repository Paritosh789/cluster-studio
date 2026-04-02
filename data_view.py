import sqlite3, pandas as pd
conn = sqlite3.connect("companies.db")
df = pd.read_sql("SELECT * FROM company_names", conn)
print(df.head(20))
