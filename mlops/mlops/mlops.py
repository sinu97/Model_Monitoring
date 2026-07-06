import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn import metrics
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
#from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import  KFold, cross_validate, cross_val_score
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
#import shap
import math
from sklearn.ensemble import GradientBoostingClassifier

resort_hotel_df = pd.read_csv('resort_hotel_final.csv')
resort_hotel_df.loc[0]['is_canceled']
resort_hotel_df = resort_hotel_df.drop('hotel',axis=1)
def train_test_spliting(df):
    x_features= df.iloc[:,df.columns !="is_canceled"]
    x_labels=df.iloc[:,df.columns=="is_canceled"]
    X_train,X_test,Y_train,Y_test = train_test_split(x_features,x_labels,test_size=0.2,random_state=0)
    return X_train,X_test,Y_train,Y_test
    
X_train_base,X_test_base,Y_train_base,Y_test_base = train_test_spliting(resort_hotel_df)

def score_final(best_model_obj,X_train,Y_train,X_test,Y_test):
    best_model_obj.fit(X_train, Y_train)
    y_pred_train = best_model_obj.predict(X_train)
    y_pred_test = best_model_obj.predict(X_test)
   
    
    accuracy_value_train = accuracy_score(Y_train,y_pred_train,normalize=True)*100
    accuracy_value_test = accuracy_score(Y_test,y_pred_test,normalize=True)*100
    print("The accuaracy value of train data is:",accuracy_value_train) 
    print("The accuaracy value of test data is:",accuracy_value_test) 
    
    probability_class_1_train = best_model_obj.predict_proba(X_train)[:, 1]
    probability_class_0_train = best_model_obj.predict_proba(X_train)[:, 0]
            
    probability_class_1_test = best_model_obj.predict_proba(X_test)[:, 1]
    probability_class_0_test = best_model_obj.predict_proba(X_test)[:, 0]
    
    X_train['prob_1']= probability_class_1_train.tolist()
   
    X_train['predicted_value']= y_pred_train.tolist()
    #df_train['actual_value'+key] = Y_train['is_canceled'].tolist()
            
    X_test['prob_1']= probability_class_1_test.tolist()
    
    X_test['predicted_value']= y_pred_test.tolist()
    #df_test['actual_value'+key]= Y_test['is_canceled'].tolist()
    
    
    labels =[0,1]
    
#     cm_train = confusion_matrix(Y_train,y_pred_train,labels)
#     print("Train confusion matrix",cm_train)
#     cm_test = confusion_matrix(Y_test,y_pred_test,labels)
#     print("Test confusion matrix",cm_test)
    
    
    return X_train, X_test

best_model_obj = RandomForestClassifier(max_depth=10,min_samples_leaf=1,min_samples_split=2,max_features='auto',n_estimators=150)
X_train,X_test = score_final(best_model_obj,X_train_base,Y_train_base,X_test_base,Y_test_base)  

# create dev df with all train data(x_train+y_train+prediction col+prob1 column)
# create rev df with all test data(x_test+y_test+prediction col+prob1 column)
group_size=10
pred_col_name='predicted_value'
target_col_name='is_canceled'
prob1_col_name='prob_1'
model_obj= best_model_obj
auc_cutoff = 0.8
flag = 'classification'

dev = pd.concat([X_train,Y_train_base], axis=1)
rev = pd.concat([X_test, Y_test_base],axis=1)

import main
main.main(dev,rev,target_col_name,pred_col_name,group_size,auc_cutoff,flag,prob1_col_name)
