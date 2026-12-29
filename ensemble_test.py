import pandas as pd
import numpy as np

df = pd.read_csv("da_sales_transactions.csv")
df["Date"] = pd.to_datetime(df["Date"])
weekly = df.groupby(pd.Grouper(key="Date", freq="W"))["Transaction_ID"].nunique()
weekly = weekly.asfreq("W-SUN", fill_value=0).astype(float)

def mape(a, p):
    return np.mean(np.abs((a-p)/a))*100

def predictions(history, horizon=12):
    h = np.array(history, dtype=float)
    seasonal = np.array([h[-52+i] for i in range(horizon)])
    recent = np.repeat(np.mean(h[-4:]), horizon)
    medium = np.repeat(np.mean(h[-12:]), horizon)
    return seasonal, recent, medium

folds = [(52,64), (64,76), (76,88)]
weights = []

for a in np.arange(0, 1.01, .1):
    for b in np.arange(0, 1.01-a, .1):
        c = 1-a-b
        errors = []
        for start,end in folds:
            s,r,m = predictions(weekly.iloc[:start])
            pred = a*s + b*r + c*m
            errors.append(mape(weekly.iloc[start:end].values,pred))
        weights.append((a,b,c,np.mean(errors)))

weights.sort(key=lambda x:x[3])
print("BEST ROLLING ENSEMBLE WEIGHTS")
for item in weights[:10]:
    print(item)

a,b,c,cv = weights[0]
s,r,m = predictions(weekly.iloc[:-12])
pred = a*s+b*r+c*m
actual = weekly.iloc[-12:].values

print("\nFINAL HOLDOUT")
print("Seasonal MAPE:",round(mape(actual,s),2))
print("Ensemble MAPE:",round(mape(actual,pred),2))
print("Rolling CV MAPE:",round(cv,2))
print("Weights:",a,b,c)

print("\nActual vs forecast")
print(pd.DataFrame({
    "Actual":actual,
    "Forecast":np.round(pred,2)
},index=weekly.index[-12:]).to_string())
