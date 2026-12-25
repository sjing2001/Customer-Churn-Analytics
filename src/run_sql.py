"""Run the 12 independent SQLite queries and export each result."""
import re
import sqlite3
from data import ROOT, load_data
import pandas as pd

def run():
    df,_=load_data()
    parts=re.split(r"^-- name:\s*([\w]+)\s*\n", (ROOT/"sql/analysis.sql").read_text(),flags=re.M)
    out=ROOT/"outputs/sql";out.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(":memory:") as con:
        df.to_sql("customers",con,index=False)
        for name,query in zip(parts[1::2],parts[2::2]):
            result=pd.read_sql_query(query,con)
            result.to_csv(out/(name+".csv"),index=False)
            print(name,len(result))
    assert len(parts[1::2])==12
if __name__=="__main__": run()
