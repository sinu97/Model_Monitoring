# -*- coding: utf-8 -*-
"""
Module to calculate the performance metrics
1. Project Metrics: 
1.1 Regression metric: rmse, R2, etc 
1.2 Classification metric: accuracy, auc-roc, precision, recall, etc 
2. Gini Coefficient
3. KS Statistic
"""
import warnings
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn import metrics
from scipy.stats import ks_2samp
from statistics import variance
import random
import helper


class Perfomance_Metrics:

    def __init__(self,dev,rev,target_col_name,pred_col_name,prob1_col_name=None):
        self.dev=dev
        self.rev=rev
        self.target_col_name=target_col_name
        self.pred_col_name=pred_col_name
        self.prob1_col_name=prob1_col_name

    

    def regression_metrics(self):
        y_dev_actual=np.array(self.dev[self.target_col_name])
        y_dev_pred=np.array(self.dev[self.pred_col_name])

        y_rev_actual=np.array(self.rev[self.target_col_name])
        y_rev_pred=np.array(self.rev[self.pred_col_name])

        mape_dev=helper.mape(y_dev_actual,y_dev_pred)
        mape_rev=helper.mape(y_rev_actual,y_rev_pred)

        mape_percent_diff=abs(mape_dev-mape_rev)/mape_dev
        return mape_percent_diff
        

    def classification_metrics(self):
        labels =[0,1]

        y_dev_actual=np.array(self.dev[self.target_col_name])
        y_dev_pred=np.array(self.dev[self.pred_col_name])

        y_rev_actual=np.array(self.rev[self.target_col_name])
        y_rev_pred=np.array(self.rev[self.pred_col_name])

        cm_dev = confusion_matrix(y_dev_actual,y_dev_pred,labels)
        accuarcy_dev,recall_dev,precision_dev,f1_score_dev= helper.calculate_matrix(cm_dev)

        cm_rev = confusion_matrix(y_rev_actual,y_rev_pred,labels)
        accuarcy_rev,recall_rev,precision_rev,f1_score_rev= helper.calculate_matrix(cm_rev)

        fpr_dev, tpr_dev, threshold_dev = metrics.roc_curve(y_dev_actual,y_dev_pred)
        auc_dev = metrics.roc_auc_score(y_dev_actual,y_dev_pred)

        fpr_rev, tpr_rev,threshold_rev = metrics.roc_curve(y_rev_actual,y_rev_pred)
        auc_rev = metrics.roc_auc_score(y_rev_actual,y_rev_pred)

        dev_gini = (2*auc_dev-1)
        rev_gini = (2*auc_rev-1)
        accuarcy_percent_diff=abs(accuarcy_dev-accuarcy_rev)/accuarcy_dev
        recall_percent_diff=abs(recall_dev-recall_rev)/recall_dev
        precision_percent_diff=abs(precision_dev-precision_rev)/precision_dev
        f1score_percent_diff=abs(f1_score_dev-f1_score_rev)/f1_score_dev
        gini_percent_diff=(dev_gini - rev_gini)/dev_gini

        return accuarcy_percent_diff, recall_percent_diff , precision_percent_diff, f1score_percent_diff, gini_percent_diff
        
    def ks_test(self):
        df1=self.dev[[self.target_col_name,self.prob1_col_name]]
        ks_dev,p_dev=ks_2samp(df1.loc[df1[self.target_col_name]==0,self.prob1_col_name], df1.loc[df1[self.target_col_name]==1,self.prob1_col_name])

        df2=self.rev[[self.target_col_name,self.prob1_col_name]]
        ks_rev,p_rev=ks_2samp(df2.loc[df2[self.target_col_name]==0,self.prob1_col_name], df2.loc[df2[self.target_col_name]==1,self.prob1_col_name])
        
        percent_change=abs(ks_dev-ks_rev)/ks_rev
        return percent_change