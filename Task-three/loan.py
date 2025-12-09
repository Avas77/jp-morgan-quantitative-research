#!/usr/bin/env python
# coding: utf-8

# In[20]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


# In[21]:


df = pd.read_csv('Task-3.csv')
df.head()


# In[22]:


df.isna().sum()


# In[23]:


df.info()


# In[24]:


df.drop(columns=['customer_id'], inplace=True)


# In[25]:


df.describe()


# In[26]:


X = df.drop(columns=['default'])
y = df['default']


# In[27]:


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# In[28]:


# clf = DecisionTreeClassifier(random_state=42)
# clf.fit(X_train, y_train)
# y_pred = clf.predict(X_test)
# accuracy = accuracy_score(y_test, y_pred)
# print(f"Accuracy: {accuracy}")


# In[29]:


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model = LogisticRegression(solver="liblinear", random_state=0)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)


# In[30]:


accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")


# In[ ]:




