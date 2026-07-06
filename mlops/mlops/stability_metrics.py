# -*- coding: utf-8 -*-
"""
Module to calculate the stability metrics
1. Population Stability Index
2. Error Distribution
"""
import warnings
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
from sklearn.model_selection import  KFold, cross_validate, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from scipy.stats import ttest_ind
from statistics import variance
import random
import helper


class Stability_Metrics:

    def __init__(self,dev,rev,target_col_name,pred_col_name,prob1_col_name,group_size,auc_cutoff):
        self.dev=dev  #train data with predicted probability and predicted target column 
        self.rev=rev  #test data with predicted probability and predicted target column 
        self.target_col_name=target_col_name #target column name for which prediction is done
        self.prob1_col_name=prob1_col_name  #predicted probability for 1
        self.pred_col_name=pred_col_name #categorical
        self.group_size=group_size
        self.auc_cutoff = auc_cutoff 
        #self.model_obj=model_obj


    
    def Population_Stability_Index(self,dev,rev,col_name):

        
        self.dev = dev
        self.rev = rev
        self.dev = self.dev.sort_values(by=[col_name], ascending=False)
        self.dev['Decile'] =  pd.cut(self.dev[col_name],self.group_size, labels=False,duplicates='drop')
        dev_shape=[]
        max_value_list =[]
        min_value_list =[]
        n_decile = len(self.dev.Decile.unique())
        for i in range(0,n_decile):
            df_filter = self.dev.loc[self.dev['Decile']==i]
            max_value = df_filter[col_name].max()
            min_value =  df_filter[col_name].min()

            per_count = (df_filter.shape[0]*100)/self.dev.shape[0]
            dev_shape.append(per_count)
            max_value_list.append(max_value)
            min_value_list.append(min_value)
            
        self.rev['Decile'] = pd.cut(x=self.rev[col_name], bins=[min_value_list[i] for i in range(0,len(min_value_list))],\
                                labels=False,duplicates='drop')
        rev_shape=[]
        for i in range(0,len(self.rev.Decile.unique())):
            df_filter = self.rev.loc[self.rev['Decile']==i]
            if df_filter.size!=0:
                per_count = (df_filter.shape[0]*100)/self.rev.shape[0]
                rev_shape.append(per_count)
            else:
                rev_shape.append(0)
        diff_shape =[]
        log_shape =[]
        sum_psi =0
        for i in range(0,len(rev_shape)):
            diff_shape.append(rev_shape[i]-dev_shape[i])
            if rev_shape[i]==0:
                log_shape.append(0)
            else:
               
                log_shape.append(np.log(rev_shape[i]/dev_shape[i]))
            sum_psi = sum_psi+((diff_shape[i]*log_shape[i])/100)
        
        return sum_psi
        
    def Characteristic_Stability_Index(self):
        column_name=list(self.dev.columns)
        column_name=list(set(column_name)-set(self.prob1_col_name) -set(self.pred_col_name))
        psi_list=[]
        for col in column_name:
                csi= self.Population_Stability_Index(self.dev,self.rev,col)
                psi_list.append(csi)
        return psi_list,column_name

    def calculate_covariate_Shift(self,flag):
        if flag == 'regression':
            self.prob1_col_name = None
            model_obj = LinearRegression()
        elif flag == 'classification':
             model_obj = RandomForestClassifier()
        
        
        x_col=list(set(self.dev.columns)-set(self.pred_col_name)-set(self.prob1_col_name)-set(self.target_col_name))
        X_train_base=self.dev[x_col]
        X_test_base=self.rev[x_col]
        Y_train_base=self.dev[self.target_col_name]

        train_dataset = pd.concat([X_train_base,Y_train_base],axis=1)
        test_dataset = X_test_base
        train_dataset['origin']= 0
        test_dataset['origin'] = 1
        
        if(train_dataset.shape[0]>test_dataset.shape[0]):
            sample_size=test_dataset.shape[0]
        else:
            sample_size=train_dataset.shape[0]

        training = train_dataset.sample(sample_size, random_state=12)
        testing = test_dataset.sample(sample_size, random_state=11)
        training_final = training.drop([self.target_col_name],axis=1)
        
        combi = training_final.append(testing)
        y = combi['origin']
        combi.drop('origin',axis=1,inplace=True)
        
        drop_list = []
        dropped_col=[]
        for i in combi.columns:
                score = cross_val_score(model_obj,pd.DataFrame(combi[i]),y,cv=5,scoring='roc_auc')
                #print(i,score)
                if (np.mean(score) > self.auc_cutoff):
                    drop_list.append(i)
                    

        return combi.columns,drop_list
        
    def t_test(self):
        """
            input: 
                1. Development Data
                2. Review Data
            Logic:
                1. find diff of predicted value and actual value
                2. find variance for both data set 
                3. Taking upto 2 decimal value
                4. As per variance pass equal_var parameter True or False
        """
        y_dev_actual=np.array(self.dev[self.target_col_name])
        y_dev_pred=np.array(self.dev[self.pred_col_name])

        y_rev_actual=np.array(self.rev[self.target_col_name])
        y_rev_pred=np.array(self.rev[self.pred_col_name])

        y_diff_dev=y_dev_actual-y_dev_pred
        y_diff_rev=y_rev_actual-y_rev_pred

        dev_var=round(variance(y_diff_dev),2)
        rev_var=round(variance(y_diff_rev),2)
        if(0.5<dev_var/rev_var<2):
            statistic,p_value=ttest_ind(y_diff_dev,y_diff_rev, equal_var = True)
        else:
            statistic,p_value=ttest_ind(y_diff_dev,y_diff_rev, equal_var = False)

        return p_value
        
