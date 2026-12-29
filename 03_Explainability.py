#!/usr/bin/env python
# coding: utf-8

# In[1]:


import joblib
import pandas as pd
import numpy as np
import shap

import os
import gc


# In[2]:


xgb_pipe = joblib.load("Models/xgb_tuned.joblib")
master = pd.read_parquet("Processed_Datasets/master_features.parquet")
split_ids = pd.read_parquet("Processed_Datasets/split_ids.parquet")

train_ids = split_ids[split_ids["split"] == "train"]["SK_ID_CURR"]
test_ids = split_ids[split_ids["split"] == "test"]["SK_ID_CURR"]

train_df = master[master["SK_ID_CURR"].isin(train_ids)]
test_df = master[master["SK_ID_CURR"].isin(test_ids)]

audit_df = test_df[["SK_ID_CURR", "TARGET"]].copy()


# In[3]:


X_test = test_df.drop(columns=["SK_ID_CURR", "TARGET"])


# In[4]:


prep = xgb_pipe.named_steps["prep"]
xgb_model = xgb_pipe.named_steps["model"]


X_trans = prep.transform(X_test)
feature_names = prep.get_feature_names_out()
X_trans = pd.DataFrame(X_trans, columns=feature_names)


# In[5]:


explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer(X_trans)

# Plot 1: Global importance (top 15 features overall)
shap.plots.bar(shap_values, max_display=15)

# Plot 2: Direction of impact (red = high feature value, blue = low)
shap.plots.beeswarm(shap_values, max_display=15)

# Plot 3: Why the highest-risk borrower in this sample was flagged
sample_probs = xgb_model.predict_proba(X_trans)[:, 1]
risky_idx = sample_probs.argmax()
shap.plots.waterfall(shap_values[risky_idx], max_display=12)


# ##### Gender code: Fairness audit

# In[6]:


from sklearn.metrics import roc_auc_score

gender_path = "Datasets/application_train.csv"  # update path if needed
gender_raw = pd.read_csv(gender_path, usecols=["SK_ID_CURR", "CODE_GENDER"])


# In[13]:


fair_df = audit_df.merge(gender_raw, on="SK_ID_CURR", how="left")

print("Skipped XNA / missing gender rows:", (~fair_df["CODE_GENDER"].isin(("F", "M"))).sum())

fair_df = fair_df[fair_df["CODE_GENDER"].isin(["F", "M"])]


# In[ ]:


get_ipython().system('jupyter nbconvert --to script 03_Explainability.ipynb')

