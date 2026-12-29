#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import gc


# In[2]:


datasets = ["application_train.csv", "bureau_balance.csv", "bureau.csv", "credit_card_balance.csv",
            "installments_payments.csv", "POS_CASH_balance.csv", "previous_application.csv"]


# In[3]:


app_data = pd.read_csv("Datasets/application_train.csv")
app_data.describe()


# In[4]:


valcts = app_data["TARGET"].value_counts()

print("Target 0 data share:", valcts[0]*100/(valcts[0]+valcts[1]))
print("Target 1 data share:", valcts[1]*100/(valcts[0]+valcts[1]))


# In[5]:


# ------------------------------------------------------------------
# 1. DEFINE YOUR GROUPS (Edit these lists to match your own grouping)
# ------------------------------------------------------------------
all_cols = list(app_data.columns)

FEATURE_GROUPS = {
    "PROFILE_STABILITY": [
        "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "CNT_CHILDREN",
        "CNT_FAM_MEMBERS", "NAME_TYPE_SUITE", "NAME_FAMILY_STATUS",
        "NAME_HOUSING_TYPE", "DAYS_BIRTH", "DAYS_EMPLOYED",
        "DAYS_REGISTRATION", "DAYS_ID_PUBLISH", "DAYS_LAST_PHONE_CHANGE",
        "OWN_CAR_AGE",
    ],
    "INCOME_OCCUPATION": [
        "AMT_INCOME_TOTAL", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
        "OCCUPATION_TYPE", "ORGANIZATION_TYPE",
    ],
    "LOAN_TERMS": [
        "NAME_CONTRACT_TYPE", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
        "WEEKDAY_APPR_PROCESS_START", "HOUR_APPR_PROCESS_START",
    ],
    "COMMS_REACHABILITY": [
        "FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE",
        "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL",
    ],
    "EXTERNAL_AND_BUREAU": [
        "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
        "AMT_REQ_CREDIT_BUREAU_HOUR", "AMT_REQ_CREDIT_BUREAU_DAY",
        "AMT_REQ_CREDIT_BUREAU_WEEK", "AMT_REQ_CREDIT_BUREAU_MON",
        "AMT_REQ_CREDIT_BUREAU_QRT", "AMT_REQ_CREDIT_BUREAU_YEAR",
    ],
    "LOCATION_REGION": [
        "REGION_POPULATION_RELATIVE", "REGION_RATING_CLIENT",
        "REGION_RATING_CLIENT_W_CITY", "REG_REGION_NOT_LIVE_REGION",
        "REG_REGION_NOT_WORK_REGION", "LIVE_REGION_NOT_WORK_REGION",
        "REG_CITY_NOT_LIVE_CITY", "REG_CITY_NOT_WORK_CITY",
        "LIVE_CITY_NOT_WORK_CITY",
    ],
    "SOCIAL_CIRCLE": [
        "OBS_30_CNT_SOCIAL_CIRCLE", "DEF_30_CNT_SOCIAL_CIRCLE",
        "OBS_60_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE",
    ],
    # Pattern-matched groups so you don't have to type 67 column names manually
    "HOUSING_METADATA": [c for c in all_cols if c.endswith(("_AVG", "_MODE", "_MEDI"))],
    "DOC_FLAGS": [c for c in all_cols if c.startswith("FLAG_DOCUMENT_")],
}


assigned = [c for cols in FEATURE_GROUPS.values() for c in cols]
colcntstore = {}
for i in assigned:
    if i in colcntstore:
        colcntstore[i] += 1
    else:
        colcntstore[i] = 1

duplicates=list({k:v for k,v in colcntstore.items() if v>1}.keys())
not_found = sorted(set(assigned)-set(all_cols))
unassigned = sorted(set(all_cols)-set(assigned)- {'SK_ID_CURR', 'TARGET'})

print("Duplicate cols:", duplicates if duplicates else 'None')
print("Cols not in CSV:", not_found if not_found else 'None')
print("Unassigned:", unassigned if unassigned else 'None')


# In[6]:


tmp_appdata = app_data.copy()


# In[7]:


for grp in FEATURE_GROUPS:

    print(grp)

    cols = FEATURE_GROUPS[grp]
    num_cols = [i for i in cols if tmp_appdata[i].dtype in ('int64', 'float64')]
    cat_cols = [i for i in cols if i not in num_cols]

    print(tmp_appdata[num_cols].agg(["min", "median", "max"]).T)


# In[8]:


## check the high value for the daysemployed column

tmp_appdata[tmp_appdata["DAYS_EMPLOYED"]== 365243]["NAME_INCOME_TYPE"].value_counts()


# In[9]:


## adjust the days employed column for missing vals
tmp_appdata["DAYS_EMPLOYED"] = tmp_appdata["DAYS_EMPLOYED"].replace(365243, np.nan)


# In[10]:


## check for any constant columns: these to be dropped as they dont provide info

const_cols = [c for c in tmp_appdata.columns if tmp_appdata[c].nunique(dropna=True) == 1]
const_cols


# In[11]:


## extracting numerical columns and categorical columns; define columns to be must-kept for training
num_cols = [c for c in tmp_appdata.columns if tmp_appdata[c].dtype in ('int64', 'float64') and c not in ["SK_ID_CURR", "TARGET"]]
cat_cols = [c for c in tmp_appdata.columns if c not in num_cols and c not in ["SK_ID_CURR", "TARGET"]]

mustkeep_cols = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "FLAG_PHONE", "FLAG_EMAIL", "FLAG_WORK_PHONE",
"DEF_30_CNT_SOCIAL_CIRCLE", "AMT_REQ_CREDIT_BUREAU_YEAR"]


# In[12]:


## numerical columns, check correlation with target

TARGET_THRESH = 0.04

target_corr = tmp_appdata[num_cols].corrwith(tmp_appdata["TARGET"], method="spearman").dropna()
target_corr = target_corr.sort_values(key=abs, ascending=False)

selected_cols = target_corr[target_corr.abs() >= TARGET_THRESH].index.tolist()
print("Selected columns:", selected_cols)

target_corr[selected_cols].plot(kind="bar")


## clustermap for correlation between features
corr_feat = tmp_appdata[selected_cols].corr(method = "spearman")
clustermap = sns.clustermap(corr_feat.fillna(0),cmap="coolwarm",center=0,vmin=-1,vmax=1,figsize=(16, 16))
clustermap.ax_heatmap.tick_params(labelsize=6)
plt.title("Clustermap of shortlist columns")
plt.show()


# In[13]:


# Check whether FLAG_EMP_PHONE == 0 just duplicates EMPLOYED_IS_ANOMALY (Pensioners)
## it correlates more with dob than with employment date, that's the giveaway

print(pd.crosstab(tmp_appdata["FLAG_EMP_PHONE"], tmp_appdata["NAME_INCOME_TYPE"]))


# In[14]:


housing_numcols = ['FLOORSMAX_AVG', 'FLOORSMAX_MEDI', 'FLOORSMAX_MODE', 'LIVINGAREA_AVG', 'LIVINGAREA_MEDI', 'TOTALAREA_MODE']  ##pca
selected_numcols = [c for c in selected_cols if c not in housing_numcols + ["FLAG_EMP_PHONE", "REGION_RATING_CLIENT"]]

print(housing_numcols)
print(selected_numcols)


# In[15]:


## text columns evaluation
for i in cat_cols:
    print(i)
    print("Unique categories:", tmp_appdata[i].nunique())
    # print(tmp_appdata[i].value_counts(normalize=True, dropna=False)*100)
    print("Missing data percentage:", tmp_appdata[i].isna().mean()*100)

    tmp_col = tmp_appdata[i].fillna("Unknown")
    totvals = tmp_col.value_counts().sum()
    summary = tmp_appdata.groupby(tmp_col)["TARGET"].agg(["count", "mean"])
    summary["data_share"] = summary["count"]*100/totvals
    summary["default_rate_pct"] = summary["mean"]*100
    summary = summary.sort_values("default_rate_pct", ascending=True)

    print(summary[["count", "data_share", "default_rate_pct"]].round(2))
    plt.bar(summary.index, summary["default_rate_pct"])
    plt.show()
    print("--------------")


# In[16]:


## missing data handling + grouping while ensuring default rate is maintained

tmp_appdata["ORGANIZATION_TYPE"] = tmp_appdata["ORGANIZATION_TYPE"].replace("XNA", np.nan)

tmp_appdata["NAME_INCOME_TYPE_temp"] = tmp_appdata["NAME_INCOME_TYPE"].replace(["Businessman", "Student", "Unemployed", "Maternity leave"], "Other")
tmp_appdata["NAME_INCOME_TYPE"] = tmp_appdata["NAME_INCOME_TYPE_temp"]


tmp_appdata["NAME_EDUCATION_TYPE_ordinal"] = tmp_appdata["NAME_EDUCATION_TYPE"].replace({"Lower secondary": 1, 
"Secondary / secondary special": 2, "Incomplete higher": 3, "Higher education": 4, "Academic degree": 4})
tmp_appdata["NAME_EDUCATION_TYPE"] = tmp_appdata["NAME_EDUCATION_TYPE_ordinal"]


occ_map = {
    "Accountants": "Accountants",
    "High skill tech staff": "White_Collar_Core",
    "Managers": "White_Collar_Core",
    "Core staff": "White_Collar_Core",
    "HR staff": "White_Collar_Core",
    "IT staff": "White_Collar_Core",
    "Private service staff": "White_Collar_Core",
    "Medicine staff": "White_Collar_Core",
    "Secretaries": "White_Collar_Core",
    "Realty agents": "White_Collar_Core",
    "Unknown": "Unknown",
    "Cleaning staff": "Sales_And_Cleaning",
    "Sales staff": "Sales_And_Cleaning",
    "Cooking staff": "Manual_Security_Drivers",
    "Laborers": "Manual_Security_Drivers",
    "Security staff": "Manual_Security_Drivers",
    "Waiters/barmen staff": "Manual_Security_Drivers",
    "Drivers": "Manual_Security_Drivers",
    "Low-skill Laborers": "Low_Skill_Laborers",
}

tmp_appdata["OCCUPATION_GROUP"] = tmp_appdata["OCCUPATION_TYPE"].fillna("Unknown").map(occ_map)

tmp_appdata["WALLSMATERIAL_MODE"] = tmp_appdata["WALLSMATERIAL_MODE"].fillna("Unknown").replace({
    "Block": "Block_Stone_Mix", "Stone, brick": "Block_Stone_Mix", "Mixed": "Block_Stone_Mix", "Others": "Wood_Oth", "Wooden": "Wood_Oth"
})


# In[17]:


## final cat_cols, dropping columns with equivalent default rate across groups and hence not providing any distinction 
## dropping gender as it is sensitive information for model training
## Dropping remaining housing columns as too much missing info without proper spread
cat_cols_fin = [c for c in cat_cols if c not in ["FLAG_OWN_CAR", "FLAG_OWN_REALTY", "CODE_GENDER","NAME_TYPE_SUITE", "WEEKDAY_APPR_PROCESS_START", 
"OCCUPATION_TYPE", "FONDKAPREMONT_MODE", "HOUSETYPE_MODE", "EMERGENCYSTATE_MODE"]] + ["OCCUPATION_GROUP"]


# In[18]:


print("Must-keep columns:", mustkeep_cols)
print("Numerical columns:", selected_numcols)
print("Categorical columns:", cat_cols_fin)
print("PCA columns:", housing_numcols)


# In[19]:


filt_collist = mustkeep_cols + selected_numcols + cat_cols_fin

filt_numcols = [c for c in filt_collist if tmp_appdata[c].dtype in ('int64', 'float64')]
filt_catcols = [c for c in filt_collist if c not in filt_numcols]

print(filt_numcols)
print(filt_catcols)


# In[20]:


#missing percentage for numerical columns
misspct_num = (tmp_appdata[filt_numcols].isna().mean()*100).sort_values(ascending=False)
misspct_num = misspct_num[misspct_num > 0]
misspct_num.round(2)

#for >1% data missing, check how default rate behaves
for col in misspct_num[misspct_num>1].index.tolist():
    print(col, "default rate")
    print(tmp_appdata.groupby(tmp_appdata[col].isna())["TARGET"].mean()*100)
    print()


# In[21]:


## great difference seen, hence we make helper columns

num_miss_helpercol = []

for col in misspct_num[misspct_num>1].index.tolist():
    tmp_appdata[col+"_IS_MISSING"] = tmp_appdata[col].isna().astype(int)
    num_miss_helpercol.append(col+"_IS_MISSING")


# In[22]:


for col in filt_catcols:
    tmp_appdata[col] = tmp_appdata[col].replace("XNA", "Unknown").fillna("Unknown")
    temp = tmp_appdata[col]
    missdata = (temp == "Unknown").sum()
    if missdata > 0:
        print(col)
        print("missing rate:", missdata*100/len(tmp_appdata))
        print("default rate:")
        print((tmp_appdata.groupby(temp=="Unknown")["TARGET"].mean()*100).round(2))
        print()


# In[23]:


finalcollist = filt_numcols + housing_numcols + num_miss_helpercol + filt_catcols
finalcollist = ['SK_ID_CURR', 'TARGET'] + finalcollist


# In[24]:


app_base = tmp_appdata[finalcollist].copy()
app_base.head()


# In[25]:


app_base["CREDIT_TO_INCOME"] = app_base["AMT_CREDIT"]/app_base["AMT_INCOME_TOTAL"]
app_base["ANNUITY_TO_INCOME"] = app_base["AMT_ANNUITY"]/app_base["AMT_INCOME_TOTAL"]
app_base["CREDIT_TO_GOODS"] = app_base["AMT_CREDIT"]/app_base["AMT_GOODS_PRICE"]


# In[26]:


os.makedirs("Processed_Datasets", exist_ok = True)

app_base.to_parquet("Processed_Datasets/app_base_clean.parquet", index=False)
print("Saved cleaned application base with shape: ", app_base.shape)


# In[27]:


del app_data, tmp_appdata, app_base
gc.collect()


# In[28]:


checkpoints={}


# In[29]:


master = pd.read_parquet("Processed_Datasets/app_base_clean.parquet")
checkpoints["master"] = master
master.head(5)


# ### installments_payments.csv

# In[30]:


inst = pd.read_csv("Datasets/"+datasets[4])
inst.head()


# In[31]:


cols = [c for c in inst.columns if c not in ["SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER"]]
instdata = inst[cols].copy()
instdata.head()


# In[32]:


instdata.isna().mean()*100


# In[33]:


instdata["DAYS_PAST_DUE"] = instdata["DAYS_ENTRY_PAYMENT"] - instdata["DAYS_INSTALMENT"]
instdata["DAYS_PAST_DUE"] = np.where(instdata["DAYS_PAST_DUE"] < 0, 0, instdata["DAYS_PAST_DUE"])
instdata["UNDERPAID"] = (instdata["AMT_PAYMENT"] < instdata["AMT_INSTALMENT"]).astype("int64")


# In[34]:


## borrower summary all time

brw_inst_summ = instdata.groupby("SK_ID_CURR").agg(
    INST_COUNT = ("DAYS_INSTALMENT", "count"),
    INST_DPD_MEAN = ("DAYS_PAST_DUE", "mean"),
    INST_DPD_MAX = ("DAYS_PAST_DUE", "max"),
    INST_UNDERPAID_RATE = ("UNDERPAID", "mean"),
    INST_TOTAL_PAID = ("AMT_PAYMENT", "sum"),
    INST_TOTAL_DUE = ("AMT_INSTALMENT", "sum")
)

brw_inst_summ["INST_PAY_RATIO"] = brw_inst_summ["INST_TOTAL_PAID"]/(brw_inst_summ["INST_TOTAL_DUE"].replace(0, np.nan))
brw_inst_summ = brw_inst_summ[[c for c in brw_inst_summ.columns if c not in ["INST_TOTAL_PAID", "INST_TOTAL_DUE"]]]
brw_inst_summ.head()


# In[35]:


## borrower summary in last 6 months before app
instdata_6m = instdata[instdata["DAYS_INSTALMENT"] >= -180]
brw_inst_summ_6m = instdata_6m.groupby("SK_ID_CURR").agg(
    INST_DPD_MEAN_6M = ("DAYS_PAST_DUE", "mean"),
    INST_DPD_MAX_6M = ("DAYS_PAST_DUE", "max"),
    INST_UNDERPAID_RATE_6M = ("UNDERPAID", "mean"),
    INST_TOTAL_PAID_6M = ("AMT_PAYMENT", "sum"),
    INST_TOTAL_DUE_6M = ("AMT_INSTALMENT", "sum")
)

brw_inst_summ_6m["INST_PAY_RATIO_6M"] = brw_inst_summ_6m["INST_TOTAL_PAID_6M"]/(brw_inst_summ_6m["INST_TOTAL_DUE_6M"].replace(0, np.nan))
brw_inst_summ_6m = brw_inst_summ_6m[[c for c in brw_inst_summ_6m.columns if c not in ["INST_TOTAL_PAID_6M", "INST_TOTAL_DUE_6M"]]]
brw_inst_summ_6m.head()


# In[36]:


inst_tot_summ = brw_inst_summ.join(brw_inst_summ_6m, how="left").reset_index()
inst_tot_summ.head()


# In[37]:


inst_tot_summ["DPD_SHIFT_ALL_6M"] = inst_tot_summ["INST_DPD_MEAN_6M"] - inst_tot_summ["INST_DPD_MEAN"]
inst_tot_summ["UNDERPAID_RATE_SHIFT"] = inst_tot_summ["INST_UNDERPAID_RATE_6M"] - inst_tot_summ["INST_UNDERPAID_RATE"]


# In[38]:


inst_tot_summ.head(5)


# In[39]:


inst_tot_summ.to_parquet("Processed_Datasets/instllmt_agg.parquet", index=False)
print("Saved cleaned installment base with shape: ", inst_tot_summ.shape)


# In[40]:


del inst, instdata, brw_inst_summ, brw_inst_summ_6m, inst_tot_summ
gc.collect()


# In[41]:


inst_base = pd.read_parquet("Processed_Datasets/instllmt_agg.parquet")
checkpoints["inst"] = inst_base
inst_base.head(5)


# ### bureau.csv

# In[42]:


bureau = pd.read_csv("Datasets/"+datasets[2])
bureau.head(5)


# In[43]:


(bureau.isna().mean()*100).round(3)


# In[44]:


cols = [c for c in bureau.columns if c in ["SK_ID_CURR", "CREDIT_ACTIVE", "DAYS_CREDIT", "CREDIT_DAY_OVERDUE", "AMT_CREDIT_SUM", 
"AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_OVERDUE"]]
bureaudata = bureau[cols].copy()
bureaudata.head(5)


# In[45]:


bureaudata["CREDIT_ACTIVE"].value_counts()


# In[46]:


bureaudata["IS_ACTIVE"] = (bureaudata["CREDIT_ACTIVE"] == "Active").astype("int64")
bureaudata["IS_OVERDUE"] = (bureaudata["CREDIT_DAY_OVERDUE"] > 0).astype("int64")


# In[47]:


bureau_agg = bureaudata.groupby("SK_ID_CURR").agg(
    BUREAU_LOAN_COUNT = ("CREDIT_ACTIVE", "count"),
    BUREAU_ACTIVE_COUNT = ("IS_ACTIVE", "sum"),
    BUREAU_HAS_OVERDUE = ("IS_OVERDUE", "max"),
    BUREAU_MAX_DPD = ("CREDIT_DAY_OVERDUE", "max"),
    BUREAU_TOT_CREDIT = ("AMT_CREDIT_SUM", "sum"),
    BUREAU_TOT_DEBT = ("AMT_CREDIT_SUM_DEBT", "sum"),
    BUREAU_TOT_OVERDUE = ("AMT_CREDIT_SUM_OVERDUE", "sum"),
    BUREAU_RECENT_LOAN = ("DAYS_CREDIT", "max")
).reset_index()

bureau_agg.head(5)


# In[48]:


bureau_agg["BUREAU_DEBT_CREDIT_RATIO"] = bureau_agg["BUREAU_TOT_DEBT"] / (bureau_agg["BUREAU_TOT_CREDIT"].replace(0, np.nan))
bureau_agg["BUREAU_DEBT_OVERDUE_RATIO"] = bureau_agg["BUREAU_TOT_OVERDUE"] / (bureau_agg["BUREAU_TOT_CREDIT"].replace(0, np.nan))


# In[49]:


bureau_agg.head(5)


# In[50]:


bureau_agg.to_parquet("Processed_Datasets/bureau_agg.parquet", index=False)
print("Saved cleaned bureau base with shape: ", bureau_agg.shape)


# In[51]:


del bureau, bureaudata, bureau_agg
gc.collect()


# In[52]:


bureau_agg = pd.read_parquet("Processed_Datasets/bureau_agg.parquet")
checkpoints["bureau"] = bureau_agg
bureau_agg.head(5)


# ### PoS Cash Balance

# In[53]:


pos = pd.read_csv("Datasets/"+datasets[-2])
pos.head(5)


# In[54]:


(pos.isna().mean()*100).round(2)


# In[55]:


posdata = pos[["SK_ID_CURR", "SK_ID_PREV", "MONTHS_BALANCE", "NAME_CONTRACT_STATUS", "SK_DPD_DEF"]].copy()


# In[56]:


posdata["NAME_CONTRACT_STATUS"].value_counts()


# In[57]:


posdata["IS_ACTIVE"] = (posdata["NAME_CONTRACT_STATUS"] == "Active").astype("int64")
posdata["IS_COMPLETED"] = (posdata["NAME_CONTRACT_STATUS"] == "Completed").astype("int64")


# In[58]:


posdata.head(5)


# In[59]:


pos_hist_summ = posdata.groupby("SK_ID_CURR").agg(
    POS_MONTHS_CNT = ("MONTHS_BALANCE", "count"),
    POS_LOAN_CNT = ("SK_ID_PREV", "nunique"),
    POS_ACTIVE_SHARE = ("IS_ACTIVE", "mean"),
    POS_COMPLETED_SHARE = ("IS_COMPLETED", "mean"),
    POS_DPD_DEF_MEAN = ("SK_DPD_DEF", "mean"),
    POS_DPD_DEF_MAX = ("SK_DPD_DEF", "max")
)

pos_hist_summ.head(5)


# In[60]:


## last 6 months analysis
posdata6m = posdata[posdata["MONTHS_BALANCE"] >= -6]
pos_hist_summ_6m = posdata6m.groupby("SK_ID_CURR").agg(POS_DPD_DEF_MEAN_6M = ("SK_DPD_DEF", "mean"))

pos_hist_summ_6m.head(5)


# In[61]:


pos_agg = pos_hist_summ.join(pos_hist_summ_6m, how="left").reset_index()
pos_agg.head(5)


# In[62]:


pos_agg["DPD_DEF_SHIFT"] = pos_agg["POS_DPD_DEF_MEAN_6M"] - pos_agg["POS_DPD_DEF_MEAN"]


# In[63]:


pos_agg.to_parquet("Processed_Datasets/pos_agg.parquet", index=False)
print("Saved cleaned pos base with shape: ", pos_agg.shape)


# In[64]:


del pos, posdata, pos_hist_summ, pos_hist_summ_6m, posdata6m, pos_agg
gc.collect()


# In[65]:


pos_agg = pd.read_parquet("Processed_Datasets/pos_agg.parquet")
checkpoints["pos"] = pos_agg
pos_agg.head(5)


# ### previous_application

# In[66]:


prevapp = pd.read_csv("Datasets/"+datasets[-1])
prevapp.head(5)


# In[67]:


prevappdata = prevapp[["SK_ID_CURR", "SK_ID_PREV", "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT", "DAYS_DECISION"]].copy()
prevappdata.head(5)


# In[68]:


prevappdata["NAME_CONTRACT_STATUS"].value_counts()


# In[69]:


prevappdata["PREV_IS_APPROVED"] = (prevappdata["NAME_CONTRACT_STATUS"] == "Approved").astype("int64")
prevappdata["PREV_IS_CANCELED"] = (prevappdata["NAME_CONTRACT_STATUS"] == "Canceled").astype("int64")
prevappdata["PREV_IS_REFUSED"] = (prevappdata["NAME_CONTRACT_STATUS"] == "Refused").astype("int64")

prevappdata["PREV_AMT_REQ"] = prevappdata[prevappdata["PREV_IS_APPROVED"]==1]["AMT_APPLICATION"]
prevappdata["PREV_AMT_APPR"] = prevappdata[prevappdata["PREV_IS_APPROVED"]==1]["AMT_CREDIT"]


# In[70]:


prevappdata.head(5)


# In[71]:


prevapp_agg = prevappdata.groupby("SK_ID_CURR").agg(
    PREV_APP_COUNT = ("SK_ID_PREV", "count"),
    PREV_APPROVED_COUNT = ("PREV_IS_APPROVED", "sum"),
    PREV_CANCELED_COUNT = ("PREV_IS_CANCELED", "sum"),
    PREV_REFUSED_COUNT = ("PREV_IS_REFUSED", "sum"),
    PREV_CANCELED_RATE = ("PREV_IS_CANCELED", "mean"),
    PREV_REFUSED_RATE = ("PREV_IS_REFUSED", "mean"),
    PREV_RECENT_DECISION_DATE = ("DAYS_DECISION", "max"),
    PREV_AMT_APP_MEAN = ("AMT_APPLICATION", "mean"),
    PREV_AMT_CREDIT_MEAN = ("AMT_CREDIT", "mean"),
    PREV_TOT_AMT_REQ = ("PREV_AMT_REQ", "sum"),
    PREV_TOT_AMT_APPR = ("PREV_AMT_APPR", "sum")
)

prevapp_agg["PREV_APPR_TO_REQ_RATIO_MEAN"] = prevapp_agg["PREV_TOT_AMT_APPR"]/(prevapp_agg["PREV_TOT_AMT_REQ"].replace(0, np.nan))
prevapp_agg = prevapp_agg[[c for c in prevapp_agg.columns if c not in ["PREV_TOT_AMT_APPR", "PREV_TOT_AMT_REQ"]]]

prevapp_agg.head(5)


# In[72]:


prevapp_6m = prevappdata[prevappdata["DAYS_DECISION"] >= -180]
prevapp_agg_6m = prevapp_6m.groupby("SK_ID_CURR").agg(
    PREV_APP_COUNT_6M = ("SK_ID_PREV", "count"),
    PREV_REFUSED_COUNT_6M = ("PREV_IS_REFUSED", "sum"),
    PREV_REFUSED_RATE_6M = ("PREV_IS_REFUSED", "mean")
)

prevapp_agg_6m.head(5)


# In[73]:


prev_agg = prevapp_agg.join(prevapp_agg_6m, how = "left").reset_index()
prev_agg["PREV_APP_COUNT_6M"] = prev_agg["PREV_APP_COUNT_6M"].fillna(0)
prev_agg["PREV_REFUSED_COUNT_6M"] = prev_agg["PREV_REFUSED_COUNT_6M"].fillna(0)

prev_agg.head(5)


# In[74]:


prev_agg.to_parquet("Processed_Datasets/prevapp_agg.parquet", index=False)
print("Saved cleaned previous app base with shape: ", prev_agg.shape)


# In[75]:


del prevapp, prevappdata, prevapp_agg, prevapp_6m, prevapp_agg_6m, prev_agg
gc.collect()


# In[76]:


prevapp_agg = pd.read_parquet("Processed_Datasets/prevapp_agg.parquet")
checkpoints["prevapp"] = prevapp_agg
prevapp_agg.head(5)


# ### credit card balance

# In[77]:


cc = pd.read_csv("Datasets/"+datasets[3])
cc.head(5)


# In[78]:


ccdata = cc[["SK_ID_CURR", "SK_ID_PREV", "MONTHS_BALANCE", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL", "AMT_DRAWINGS_ATM_CURRENT",
"AMT_DRAWINGS_CURRENT", "AMT_INST_MIN_REGULARITY", "AMT_PAYMENT_TOTAL_CURRENT", "SK_DPD_DEF"]].copy()
ccdata.head(5)


# In[79]:


ccdata["BELOW_MINPAYMENT"] = ((ccdata["AMT_INST_MIN_REGULARITY"] > 0) & 
(ccdata["AMT_PAYMENT_TOTAL_CURRENT"] < ccdata["AMT_INST_MIN_REGULARITY"])).astype("int64")
ccdata["HAS_ATM_DRAW"] = (ccdata["AMT_DRAWINGS_ATM_CURRENT"] > 0).astype("int64")


# In[80]:


ccdata_summ = ccdata.groupby("SK_ID_CURR").agg(
    CC_MONTHS_COUNT = ("MONTHS_BALANCE", "count"),
    CC_CARD_COUNT = ("SK_ID_PREV", "count"),
    CC_BAL_MEAN = ("AMT_BALANCE", "mean"),
    CC_LIMIT_MEAN = ("AMT_CREDIT_LIMIT_ACTUAL", "mean"),
    CC_ATM_DRAW_MEAN = ("AMT_DRAWINGS_ATM_CURRENT", "mean"),
    CC_ATM_DRAW_RATE = ("HAS_ATM_DRAW", "mean"),
    CC_TOTAL_DRAW_MEAN = ("AMT_DRAWINGS_CURRENT", "mean"),
    CC_BELOW_MINPAY_RATE = ("BELOW_MINPAYMENT", "mean"),
    CC_DPD_DEF_MEAN = ("SK_DPD_DEF", "mean"),
    CC_DPD_DEF_MAX = ("SK_DPD_DEF", "max")
)

ccdata_summ["CC_UTILIZATION"] = ccdata_summ["CC_BAL_MEAN"] / (ccdata_summ["CC_LIMIT_MEAN"].replace(0, np.nan))
ccdata_summ = ccdata_summ[[c for c in ccdata_summ.columns if c not in ["CC_BAL_MEAN", "CC_LIMIT_MEAN"]]]

ccdata_summ.head(5)


# In[81]:


ccdata_6m = ccdata[ccdata["MONTHS_BALANCE"] >= -6]
ccdata_summ_6m = ccdata_6m.groupby("SK_ID_CURR").agg(
    CC_BAL_MEAN_6M = ("AMT_BALANCE", "mean"),
    CC_LIMIT_MEAN_6M = ("AMT_CREDIT_LIMIT_ACTUAL", "mean"),
    CC_ATM_DRAW_MEAN_6M = ("AMT_DRAWINGS_ATM_CURRENT", "mean"),
    CC_BELOW_MINPAY_RATE_6M = ("BELOW_MINPAYMENT", "mean"),
    CC_DPD_DEF_MEAN_6M = ("SK_DPD_DEF", "mean")
)

ccdata_summ_6m["CC_UTILIZATION_6M"] = ccdata_summ_6m["CC_BAL_MEAN_6M"] / (ccdata_summ_6m["CC_LIMIT_MEAN_6M"].replace(0, np.nan))
ccdata_summ_6m = ccdata_summ_6m[[c for c in ccdata_summ_6m.columns if c not in ["CC_BAL_MEAN_6M", "CC_LIMIT_MEAN_6M"]]]

ccdata_summ_6m.head(5)


# In[82]:


cc_agg = ccdata_summ.join(ccdata_summ_6m, how="left").reset_index()
cc_agg["CC_UTILIZATION_SHIFT"] = cc_agg["CC_UTILIZATION_6M"] - cc_agg["CC_UTILIZATION"]
cc_agg["CC_DPD_DEF_SHIFT"] = cc_agg["CC_DPD_DEF_MEAN_6M"] - cc_agg["CC_DPD_DEF_MEAN"]


# In[83]:


cc_agg.head(5)


# In[84]:


cc_agg.to_parquet("Processed_Datasets/cc_agg.parquet", index=False)
print("Saved cleaned cc data base with shape: ", cc_agg.shape)


# In[85]:


del cc, ccdata, ccdata_summ, ccdata_summ_6m, ccdata_6m, cc_agg
gc.collect()


# In[86]:


cc_agg = pd.read_parquet("Processed_Datasets/cc_agg.parquet")
checkpoints["cc"] = cc_agg
cc_agg.head(5)


# ### master features

# In[87]:


checkpoint_keys = list(checkpoints.keys())[1:]


# In[88]:


for i in checkpoint_keys:

    print(i)

    matched = master["SK_ID_CURR"].isin(checkpoints[i]["SK_ID_CURR"])
    master = master.merge(checkpoints[i], on="SK_ID_CURR", how="left")

    if i=="cc":
        master["HAS_CREDIT_CARD"] = matched.astype("int64")

    print("coverage:", matched.mean()*100)


# In[89]:


master.head(5)


# In[90]:


del inst_base, bureau_agg, pos_agg, prevapp_agg, cc_agg, checkpoints
gc.collect()


# In[91]:


master.to_parquet("Processed_Datasets/master_features.parquet", index=False)
print("Saved master at Processed_Datasets/master_features.parquet")


# In[ ]:


get_ipython().system('jupyter nbconvert --to script HomeCredit_Project.ipynb')

