# -*- coding: utf-8 -*-
"""
Main function to call the appropriate metric modules based on user input
"""
import performance_metrics
import stability_metrics
import helper
import logging
import sys


logFormatter = logging.Formatter("%(asctime)s [%(threadName)-12.12s] [%(levelname)-5.5s]  %(message)s")
rootLogger = logging.getLogger()
consoleHandler = logging.StreamHandler(sys.stdout)
consoleHandler.setFormatter(logFormatter)
rootLogger.addHandler(consoleHandler)

def main(dev,rev,target_col_name,pred_col_name,prob1_col_name,group_size,auc_cutoff,flag):
    result={}
    #For Regression
    if(flag == 'regression'):
        print('some')
        #Create object for stability_metrics
        stab_obj=stability_metrics.Stability_Metrics(dev,rev,target_col_name,pred_col_name,None,group_size,auc_cutoff)
        #Call t_test
        p_value=stab_obj.t_test()
        if(p_value<=0.01):
            result['t_test']="p_value is "+str(p_value)+"The model is robust no change is required"
        elif(p_value<=0.05):
            result['t_test']="p_value is "+str(p_value)+"The model is not robust slight change is required"
        else:
            result['t_test']="p_value is "+str(p_value)+"The model is not robust retrain the model"
        #Call CSI
        csi,column=stab_obj.Characteristic_Stability_Index()
        CSI={}
        for i in range(len(column)):
            CSI[column[i]]=csi[i]
            result['CSI value for each column']=CSI
        #Call covariate shift
        total_col,dropped_col = stab_obj.calculate_covariate_Shift(flag)
        
        covariate_Shift={}
        if(len(dropped_col)== 0):
            covariate_Shift["Result of Covariate Shift"]="No features has a distribution shift, model is robust"
        elif(len(dropped_col)>=(0.5*len(total_col))):
            covariate_Shift["Columns causing Covariate Shift"]=dropped_col
            covariate_Shift["Result of Covariate Shift"]="The model is not robust retrain the model"
        result["Covariate Shift"]=covariate_Shift
        
        #Create object for Perfomance_Metrics
        per_obj=performance_metrics.Perfomance_Metrics(dev,rev,target_col_name,pred_col_name)
        #Call regression_metrics
        mape_percent_diff=per_obj.regression_metrics()
        
        if(mape_percent_diff<=0.05):
            result['regression_metrics']="change in metric value is "+str(mape_percent_diff*100)+"%"+"The model is robust no change is required"
        else:
            result['regression_metrics']="change in metric value is "+str(mape_percent_diff*100)+"%"+"The model is not robust retrain the model"   
    #For Classification
    elif(flag == 'classification'):
        #Create object for stability_metrics
        print("some")
        
        stab_obj=stability_metrics.Stability_Metrics(dev,rev,target_col_name,pred_col_name,prob1_col_name,\
                                                     group_size,auc_cutoff)
        #Call PSI
        psi=stab_obj.Population_Stability_Index(dev,rev,prob1_col_name)         
        if(psi < 0.1):
            result['PSI']="PSI is "+str(psi)+"The model is robust no change is required"
        elif(psi >=0.1 and psi <= 0.2):
            result['PSI']="PSI is "+str(psi)+"The model is not robust slight change is required"
        else:
            result['PSI']="PSI is "+str(psi)+"PSI is out of acceptable value range, Check CSI value"
        #Call CSI
        csi,column=stab_obj.Characteristic_Stability_Index()
        CSI={}
        for i in range(len(column)):
                CSI[column[i]]=csi[i]
        result['CSI value for each column']=CSI
        #Call Covariate Shift
        total_col,dropped_col = stab_obj.calculate_covariate_Shift(flag)
        covariate_Shift={}
        if(len(dropped_col)== 0):
            covariate_Shift["Result of Covariate Shift"]="No features has a distribution shift, model is robust"
        elif(len(dropped_col)>=(0.5*len(total_col))):
            covariate_Shift["Columns causing Covariate Shift"]=dropped_col
            covariate_Shift["Result of Covariate Shift"]="The model is not robust retrain the model"
        result["Covariate Shift"]=covariate_Shift
        #Create object for Perfomance_Metrics
        per_obj=performance_metrics.Perfomance_Metrics(dev,rev,target_col_name,pred_col_name,prob1_col_name)
        #Call Classification metrics
        accuarcy_percent_diff, recall_percent_diff,precision_percent_diff,f1score_percent_diff,gini_percent_diff=per_obj.classification_metrics()
        df_classification = {'psi_value':psi, 'col_num':len(dropped_col), 'accuarcy_diff':accuarcy_percent_diff,\
                            'recall_diff':recall_percent_diff,'precision_diff':precision_percent_diff,'f1score_diff': f1score_percent_diff,\
                            'gini_diff':gini_percent_diff}
        #Call ks_test
        ks_test_result={}
        ks_diff=per_obj.ks_test()
        #Condition check for Classification metrics
        if(accuarcy_percent_diff< 0.05 and recall_percent_diff < 0.05 and precision_percent_diff < 0.05 and f1score_percent_diff< 0.05 and  gini_percent_diff < 0.1):
            df_classification["Metrics summary result"]="The model is robust no change is required"
        else:
            df_classification["Metrics summary result"]="The model is not robust retrain the model "
        #Condition check for ks_test     
        if(ks_diff<=0.1):
            ks_test_result["Ks_test_percent diff of dev and rev"]=ks_diff
            ks_test_result["Ks_test result"]="The model is robust no change is required"
        else:
            ks_test_result["Ks_test_percent diff of dev and rev"]=ks_diff
            ks_test_result["Ks_test result"]="The model is not robust retrain the model"
            
        result["classification_metrics"] = df_classification
        result["ks_test_result"] = ks_test_result
    print(result)

    rootLogger.info(result)


    


    

        

