import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, classification_report, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve)

df = pd.read_excel(r"C:\Users\B01846982\OneDrive - University of the West of Scotland\Desktop\Credit_Risk_Analysis\Delinquency_prediction_dataset.xlsx")

#Rows and Columns 
#print("Dataset shapes:", df.shape)


#print(df.isnull().sum()) #income #credit_score #loan_balance

#Filling the Income column 
df["Income"] = df["Income"].fillna(df["Income"].median())

#Filling Credit_Score
df["Credit_Score"] = df["Credit_Score"].fillna(df["Credit_Score"].median())

# Filling Loan_Balance
df["Loan_Balance"] = df["Loan_Balance"].fillna(df["Loan_Balance"].median())

numerical_df = df.select_dtypes(include="number")

# Calculate correlation
correlation = numerical_df.corr()

print(correlation) #high correlation = 