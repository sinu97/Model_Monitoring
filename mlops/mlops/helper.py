import pandas as pd
import numpy as np
import logging
import os
import time


def calculate_matrix(cm):

    TN = cm[0,0]
    FP = cm[0,1]
    FN = cm[1,0]
    TP = cm[1,1]
    recall = TP/(TP+FN)
    precision = TP/(TP+FP)
    f1_score = (2*recall*precision)/(recall+precision)
    accuracy = (TP+TN)/(TP+TN+FP+FN)
    return accuracy,recall,precision,f1_score


       
def mape(y_true, y_pred): 
        return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

def smape(A, F):
    return 100/len(A) * np.sum(2 * np.abs(F - A) / (np.abs(A) + np.abs(F)))

def get_logger(present_file, mode='DEBUG'):
    """ creating logger """
    my_logger = logging.getLogger(present_file)
    log_file_name =time.strftime("%Y%m%d_") + present_file + '.txt'
    handler = logging.FileHandler(log_file_name)
    formatter = logging.Formatter('%(asctime)s,%(msecs)d %(name)s %(levelname)s %(message)s')
    handler.setFormatter(formatter)
    my_logger.addHandler(handler)
    if mode == 'INFO':
        my_logger.setLevel(logging.INFO)
    else:
        my_logger.setLevel(logging.DEBUG)
    return my_logger

