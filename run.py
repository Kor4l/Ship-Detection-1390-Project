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
import json

#search grids, edit them if you want to mess around with it
PREPROC_GRID={
    #features re-extracted
    "tophat_ksize":[15,21,31,41,51,61],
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
    "reject_span":[False,True],
    "max_elongation":[1e9,10],#1e9=off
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

#im done for the week
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",required=True,help="folder with images")
    ap.add_argument("--out",default="results",help="saved results")
    ap.add_argument("--seed",type=int, default=0)
    ap.add_argument("--force-tree",action="store_true", help="try decision tree")
    args=ap.parse_args()
    os.makedirs(args.out,exist_ok=True)

    #step 0
    print("\n\nStep 0")#for debug
    X,y,names=P.load_dataset(args.data)
    tr,va,te=P.stratified_split(y,args.seed)
    for name,idx in [("train",tr),("val",va),("test",te)]:
        n_ship=int(y[idx].sum())
        print(f"{name:5s}:{len(idx):4d} chips, {n_ship} ship/{len(idx)-n_ship} no-ship(ship share {n_ship/len(idx):.3f})")

    #step 1
    print("\n\nStep 1")#for debug
    Ftr_default=P.extract_all(X[tr],P.DEFAULT_PARAMS)
    sides=Ftr_default["sides"][y[tr]==1]
    for k in range(5):print(f"blob touches {k} side:{int((sides == k).sum())} ship chips")
    n_touch = int((sides > 0).sum())
    print(f"{n_touch}/{len(sides)} training ships touch the border.")
    if n_touch > 10:#TODO: pick cut-off and justify cut-off
        print("More than a handful:the strict border rule would lose real ships.\nLooser modes stay in the validation search.")

    #step 2
    print("\n\nStep 2")#for debug
    k=P.DEFAULT_PARAMS["water_std_ksize"]
    parts=[P.water_pixel_parts(img, k) for img in X[tr]]
    V=np.stack([p[0] for p in parts])
    S=np.stack([p[1] for p in parts])
    D=np.stack([p[2] for p in parts])
    ship_tr=y[tr]==1
    best_w=(-1,None)
    for w in grid(WATER_GRID):
        frac=((V<=w["water_max_v"])&(S<=w["water_max_s"])&(D<=w["water_max_std"])).mean(axis=(1,2))
        mostly_water=frac>=0.5
        keep_ships=mostly_water[ship_tr].mean()
        drop_noship=(~mostly_water[~ship_tr]).mean()#TODO:change criterion to something that separates water better maybe
        if keep_ships>=0.98 and drop_noship>best_w[0]:best_w=(drop_noship,w)
    if best_w[1] is None:
        print("No definition kept 98% of ships")  #checck water_grid
        water_def={k: P.DEFAULT_PARAMS[k] for k in WATER_GRID}
    else:
        water_def=best_w[1]
        print(f"chosen {water_def}(flags {best_w[0]:.2%} of training no-ship chips as land)")
    base={**P.DEFAULT_PARAMS,**water_def}

    #step 3
    print("\n\nStep 3")#for debug
    f1_ours,params_ours,rule_ours=tune_rule_pipeline(X[va],y[va],base,use_tophat=True)
    print(f"best val ship-F1={f1_ours:.3f}\nparams={params_ours}\nrule={rule_ours}")

    #step 4
    print("\n\nStep 4")#for debug
    f1_glob,glob_params=tune_global(X[va],y[va])
    print(f"global threshold:val ship-F1={f1_glob:.3f} {glob_params}")
    f1_noth,params_noth,rule_noth=tune_rule_pipeline(X[va],y[va],base,use_tophat=False)
    print(f"no top-hat:val ship-F1={f1_noth:.3f}\nmajority class:val ship-F1=0.000")
    with open(os.path.join(args.out,"tuned_settings.json"),"w")as fh:json.dump({"params":params_ours,"rule":rule_ours,"params_noth":params_noth,"rule_noth":rule_noth,"global":glob_params,"seed":args.seed},fh,indent=2)

    #step 5
    use_tree=args.force_tree or f1_ours<=f1_glob
    tree=None
    if use_tree:
        print("\nStep 5")#for debug
        Ftr=P.extract_all(X[tr],params_ours)
        Fva=P.extract_all(X[va],params_ours)
        best_t=(-1,None)
        for depth in [1,2,3,4]:
            t=DecisionTreeClassifier(max_depth=depth,class_weight="balanced",random_state=args.seed)
            t.fit(P.feature_matrix(Ftr),y[tr])
            f1=f1_score(y[va],t.predict(P.feature_matrix(Fva)),zero_division=0)
            print(f"depth {depth}:val ship-F1={f1:.3f}")
            if f1>best_t[0]:best_t=(f1,t)
        tree=best_t[1]
        print(export_text(tree,feature_names=P.FEATURE_NAMES))
        if best_t[0]<=f1_ours and not args.force_tree:
            print("keeping the rule.")
            tree=None
    else:print("\nStep 5 no tree needed")

    #step 6
    print("\n\nStep 6")
    Xte,yte=X[te],y[te]
    Fte=P.extract_all(Xte,params_ours)
    if tree is not None:
        pred_ours=tree.predict(P.feature_matrix(Fte))
        reasons=np.where(pred_ours==1,"ship","tree_rejected")
        ours_name="top-hat+tree"
    else:
        pred_ours,reasons=P.decide(Fte,rule_ours)
        ours_name="top-hat+rule"
    pred_noth,_=P.decide(P.extract_all(Xte,params_noth),rule_noth)
    pred_rule,_=P.decide(Fte,rule_ours)
    rows=[("majority class",np.zeros_like(yte)),("global threshold",predict_global(Xte,glob_params)),("no top-hat",pred_noth),("top-hat+rule",pred_rule)]
    if tree is not None:rows.append((ours_name,pred_ours))
    print(f"{'method':18s} {'ship_F1':>8s} {'prec':>6s} {'recall':>6s} {'acc':>6s}")
    with open(os.path.join(args.out,"test_results.csv"),"w",newline="") as fh:
        wr=csv.writer(fh)
        wr.writerow(["method","ship_F1","precision","recall","accuracy"])
        for name,pred in rows:
            s=scores(yte,pred)
            print(f"{name:18s} {s['ship_F1']:8.3f} {s['precision']:6.3f} {s['recall']:6.3f} {s['accuracy']:6.3f}")
            wr.writerow([name]+[f"{v:.4f}"for v in s.values()])
    print("confusion matrix:",confusion_matrix(yte,pred_ours).tolist())

    #step 7
    print("\n\nStep 7",os.path.join(args.out,"errors"))
    counts={}
    with open(os.path.join(args.out,"errors.csv"),"w",newline="") as fh:
        wr=csv.writer(fh)
        wr.writerow(["file","true","pred","category"]+P.FEATURE_NAMES)
        for j in range(len(yte)):
            if pred_ours[j]==yte[j]:continue
            if yte[j]==1:cat="FN_"+reasons[j]
            else:#TODO:refine these categories after looking at the saved images
                if Fte["water_frac"][j]<0.5:cat="FP_land_or_structure"
                elif Fte["spans"][j]==1:cat="FP_spans_chip_bridge_or_pier"
                elif Fte["sides"][j]>0:cat="FP_partial_ship_or_edge_object"
                else:cat="FP_bright_object_on_water"
            counts[cat]=counts.get(cat,0)+1
            folder=os.path.join(args.out,"errors",cat)
            os.makedirs(folder,exist_ok=True)
            big=cv2.resize(Xte[j],(240,240),interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(folder,names[te[j]]),big)
            wr.writerow([names[te[j]],yte[j],pred_ours[j],cat]+[round(float(Fte[k][j]),3)for k in P.FEATURE_NAMES])
    for cat,n in sorted(counts.items(),key=lambda kv:-kv[1]):print(f"{cat:32s} {n}")
    print("\ndone",args.out)

if __name__ == "__main__":
    main()