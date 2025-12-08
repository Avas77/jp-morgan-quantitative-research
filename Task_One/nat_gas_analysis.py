#!/usr/bin/env python
# coding: utf-8

# In[12]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from dateutil.parser import parse
from datetime import datetime


# In[2]:


df = pd.read_csv('Nat_Gas.csv')
df.head()


# In[3]:


df.info()


# In[4]:


# change the date type from object to datetime

df["Dates"] = pd.to_datetime(df["Dates"]) 


# In[5]:


# truncate the dates to month and then convert back to timestamp for month-end data

df["Dates"] = df["Dates"].dt.to_period("M").dt.to_timestamp('M')
df["Dates"]


# In[6]:


#group by month end and in case there are duplicates take the average price

df = df.groupby("Dates", as_index=False)["Prices"].mean()


# In[7]:


# set the index to Dates, sort the index from lowest to highest date and ensure there no gaps in the monthly dates 
# if there are dates that are missing, add them with NaN values for Prices 

df = df.set_index("Dates").sort_index().asfreq('ME')


# In[8]:


df.head()


# In[9]:


# plot the time series

plt.figure(figsize=(12,6))
plt.plot(df.index, df["Prices"], marker='o', linestyle='-')
plt.title('Natural Gas Prices Over Time')
plt.xlabel('Date')
plt.ylabel('Price')
plt.grid(True)
plt.tight_layout()
plt.show()


# The chart reveals that natural gas prices experienced significant volatility between 2021 and 2024. The general trend over the entire period is slightly upward, but the price movement is dominated by large swings, including sharp rallies (like the one leading to the 2024 high) and quick corrections (like the one immediately following the 2024 high).

# In[10]:


# STL decomposition
series = df['Prices'].interpolate(method='time')
stl = STL(series, period=12, robust=True)
res = stl.fit()


# In[11]:


fig = res.plot()
fig.set_size_inches(10, 8)
plt.tight_layout()
plt.show()


# # 📉 STL Decomposition Components
# 
# 1. **Prices (Original Series)**
# 
#    - **Top Panel:** This is the original, raw time series of the Natural Gas prices (the same data from the previous chart).
#    - **What it shows:** The combination of all price movement—the long-term direction, the recurring yearly patterns, and the unpredictable daily noise.
#    - **Observation:** The series shows increasing overall value (Trend) coupled with significant yearly cycles (Seasonality).
# 
# 2. **Trend Component**
# 
#    - **Second Panel:** This line shows the long-term, underlying direction of the natural gas prices, with all seasonal and random fluctuations smoothed out.
#    - **What it shows:** A clear, consistent upward trend from 2021 to mid-2024. The price level begins around 10.3 and rises steadily to around 12.5.
#    - **Interpretation:** This suggests that, regardless of the time of year, the overall market forces (like demand growth, supply constraints, or inflation) pushed natural gas prices higher over this three-year period.
# 
# 3. **Season Component**
# 
#    - **Third Panel:** This line shows the fixed, cyclical pattern that repeats regularly over the 12-month period (as defined in the period=12 setting).
#    - **What it shows:** A strong, annual cycle that is highly consistent:
#      - Prices tend to peak (the value goes up, around **+0.8**) around the beginning of each year (Winter/Heating Season).
#      - Prices tend to trough (the value goes down, around **-0.8**) during the middle of the year (Summer).
#    - **Interpretation:** This confirms that the demand for natural gas is highly seasonal, likely driven by residential and commercial heating needs in the winter, which causes prices to spike predictably every year.
# 
# 4. **Resid (Residual) Component**
# 
#    - **Bottom Panel:** This series shows the unexplained variation or noise left over after the trend and seasonal components have been removed.
#    - **Formula:** $\text{Residual} = \text{Original Price} - \text{Trend} - \text{Season}$
#    - **What it shows:** The random and irregular shocks to the market. Most of the points cluster closely around the zero line, indicating that the Trend and Seasonality components successfully explain most of the variation.
#    - **Interpretation:**
#      - The few points that spike high above or below zero (especially in late 2021 and early 2022) represent outliers or market shocks (e.g., unexpected weather events, geopolitical issues, or sudden inventory changes) that caused the actual price to deviate significantly from the expected value based on the underlying trend and normal seasonality.
# 
# # 🎯 Conclusion
# 
# The STL decomposition confirms that the natural gas price series is driven by two powerful, measurable forces:
# 
# 1. A long-term positive growth (Trend).
# 2. A strong annual cycle related to heating demand (Season).
# 
# The residual plot suggests the model is effective, as the remaining noise is mostly random, with only a few significant market events not accounted for by the systematic components.

# In[13]:


# Fitting the SARIMAX model
model = SARIMAX(series, order=(1,1,1), seasonal_order=(1,1,1,12), enforce_stationarity=False, 
                enforce_invertibility=False)
fitted = model.fit(disp=False)
print(fitted.summary())


# In[19]:


# Fitting the SARIMAX model
model = SARIMAX(series, order=(1,1,1), seasonal_order=(1,1,0,12), enforce_stationarity=False, 
                enforce_invertibility=False)
fitted = model.fit(disp=False)
print(fitted.summary())


# In[30]:


Forecast_Months = 12
last_obs = df.index.max()
start = df.index.min()
end = last_obs + pd.offsets.MonthEnd(Forecast_Months)
pred = fitted.get_prediction(start=start, end=end)
pred_mean = pred.predicted_mean
pred_mean.index = pred_mean.index.to_period('M').to_timestamp('M')
pred_mean.index


# In[31]:


plt.figure(figsize=(11,5))
plt.plot(df.index, df['Prices'], marker='o', label='Observed')
plt.plot(pred_mean.index, pred_mean.values, linestyle='--', marker='.', label='Model (in-sample + forecast)')
plt.axvline(df.index.max(), color='gray', linestyle=':', label='Last observed')
plt.title('Observed prices and SARIMAX forecast')
plt.xlabel('Date'); 
plt.ylabel('Price')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# In[44]:


def estimate_price(input_date):
  if isinstance(input_date, str):
    input_date = parse(input_date)
  input_date = pd.to_datetime(input_date).to_period('M').to_timestamp('M')
  if input_date <= df.index.max():
    return float(fitted.get_prediction(start=input_date, end=input_date).predicted_mean)
  else:
    months_ahead = (input_date.to_period('M') - df.index.max().to_period('M')).n
    forecast = fitted.get_forecast(steps=months_ahead)
    return forecast.predicted_mean.iloc[-1]


# In[45]:


print(estimate_price('2026-06-15'))


# In[ ]:




