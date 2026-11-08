"""
where the test are. it is done in 8 steps
Step 1: Load data,stratified 60/20/20 split
Step 2: Border check
Step 3: Choose the water pixel definition
Step 4: Tune our pipeline on validation
Step 5: Tune the baselines on validation
Step 6: Fallback
Step 7: Run everything once to test
Step 8: Failure analysis
python run_experiments.py --data path/to/shipsnet <----------------------- to run
"""
import os
import csv
import argparse
import itertools
import numpy as np
import cv2
from sklearn.metrics import f1_score,precision_score,recall_score,accuracy_score,confusion_matrix
from sklearn.tree import DecisionTreeClassifier,export_text
import pipeline as P #pp <3

#search grids, edit them if you want to mess around with it
PREPROC_GRID={
    #features re-extracted
    "tophat_ksize":[15,21,31,41],
    "open_ksize":[1,3,5],
    "close_ksize":[1,3,5],
    }
RULE_GRID={
    #only re-runs decide()
    "min_response":[10,20,30,45,60],
    "min_area":[20,50,100,200],
    "max_area":[1000,2000,4000],
    "min_elongation":[1.0,2.0],
    "border_mode":["strict","one_side","centroid","none"],
    "max_centroid_dist":[15,25],
    "min_water_frac":[0.0,0.3,0.5],#0.0=land rule off
    }
WATER_GRID={
    #chosen on training data part
    "water_max_v":[80,110,140,170],
    "water_max_s":[60,100,140,255],
    "water_max_std":[6,10,15,25],
    }
GLOBAL_GRID={"T":list(range(100,251,10)),"min_frac":[0.002,0.005,0.01,0.02,0.05,0.1]}

#helpers because i need help
def scores(y,pred):
    return{
        "ship_F1":f1_score(y,pred,pos_label=1,zero_division=0),
        "precision":precision_score(y,pred,pos_label=1,zero_division=0),
        "recall":recall_score(y,pred,pos_label=1,zero_division=0),
        "accuracy":accuracy_score(y,pred),}

#F1 in np
def fast_f1(y, pred):
    tp=np.sum((pred==1)&(y==1))
    fp=np.sum((pred==1)&(y==0))
    fn=np.sum((pred==0)&(y==1))
    return 0.0 if tp==0 else 2*tp/(2*tp+fp+fn)

#dict of lists
def grid(d):
    keys=list(d)
    return [dict(zip(keys,vals))for vals in itertools.product(*d.values())]

#testing all the combos of rules and stuff
def tune_rule_pipeline(images,y,base_params,use_tophat=True):
    best=(-1,None,None)
    pre_grid=grid(PREPROC_GRID)if use_tophat else grid({k:v for k,v in PREPROC_GRID.items()if k!="tophat_ksize"})
    rules=grid(RULE_GRID)
    for i,pre in enumerate(pre_grid):
        params={**base_params,**pre,"use_tophat":use_tophat}
        F=P.extract_all(images,params)
        for rule in rules:
            pred,_=P.decide(F,rule)
            f1=fast_f1(y,pred)
            if f1>best[0]:best=(f1,params,rule)
        print(f"preproc{i+1}/{len(pre_grid)} best F1 ship rn = {best[0]:.3f}",flush=True)#shows which combo is being tried and the best ship-F1 found so far
    return best

def tune_global(images,y):
    best=(-1,None)
    for T in GLOBAL_GRID["T"]:
        frac=P.bright_fraction(images,T)
        for mf in GLOBAL_GRID["min_frac"]:
            f1=fast_f1(y,(frac>=mf).astype(int))
            if f1>best[0]:best=(f1,{"T":T,"min_frac":mf})
    return best

def predict_global(images,g):return(P.bright_fraction(images,g["T"])>=g["min_frac"]).astype(int)


#chat, we are so back. it is 4am give me a break
def main():return 0
if __name__ == "__main__":
    main()