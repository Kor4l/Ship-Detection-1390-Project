"""everything that happens to the images are done here. check note file for more info"""
import os
import glob
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
DEFAULT_PARAMS={
    "use_tophat":True,# False=top-hat removed
    "tophat_ksize":21,# element size
    "open_ksize":3,# 1=no opening
    "close_ksize":3,# 1=no closing
    "water_max_v":110,# hsv value
    "water_max_s":120,# hsv saturation
    "water_max_std":12,# local std dev
    "water_std_ksize":7,# window size for local std dev
    }
DEFAULT_RULE={
    "min_response":30,# empty-water check
    "min_area":50,# min blob area
    "max_area":2000,# max blob area
    "min_elongation":1.0,# width of blob
    "border_mode":"one_side",# strict or one_side or centroid or none
    "max_centroid_dist":20,# used if border_mode==centroid
    "min_water_frac":0.0,# land rule(0.0=off)
    "reject_span":False,# True=reject blobs that run edge to edge
    "max_elongation":1e9,# reject very long blobs
    }
FEATURE_NAMES=["response","area","elongation","sides","centroid_dist","water_frac","spans"]

#loading
def load_dataset(folder):
    paths=sorted(glob.glob(os.path.join(folder,"*.png")))
    if not paths:raise FileNotFoundError(f"png files not in {folder}")
    images,labels,names=[],[],[]
    for p in paths:
        img=cv2.imread(p,cv2.IMREAD_COLOR)
        name=os.path.basename(p)
        images.append(img)
        labels.append(int(name.split("__")[0]))
        names.append(name)
    return np.stack(images),np.array(labels),names

#splits
def stratified_split(labels,seed=0):
    idx=np.arange(len(labels))
    train,rest=train_test_split(idx,test_size=0.4,stratify=labels,random_state=seed)
    val,test=train_test_split(rest,test_size=0.5,stratify=labels[rest],random_state=seed)
    return train,val,test

def _ellipse(k):return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))

#top hat
def response_image(img,p):
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    if p["use_tophat"]:return cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,_ellipse(p["tophat_ksize"]))
    return gray

#otsu threshold
def binary_mask(resp, p):
    _,mask=cv2.threshold(resp,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    if p["open_ksize"]>1:mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,_ellipse(p["open_ksize"]))
    if p["close_ksize"]>1:mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,_ellipse(p["close_ksize"]))
    return mask

#large blobby blob boys
def largest_blob_features(mask):
    H,W=mask.shape
    n,lab,stats,cents=cv2.connectedComponentsWithStats(mask,connectivity=8)
    if n<=1:return{"area":0,"elongation":0.0,"sides":0,"centroid_dist":float(np.hypot(H, W)),"spans":0}
    i=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    x,y,w,h,area=stats[i]
    sides=int(x==0)+int(y==0)+int(x+w==W)+int(y+h==H)
    spans=int((x==0 and x+w==W)or(y==0 and y+h==H))
    cx,cy=cents[i]
    dist=float(np.hypot(cx-(W-1)/2,cy-(H-1)/2))
    ys,xs=np.nonzero(lab==i)
    (_,_),(rw,rh),_=cv2.minAreaRect(np.column_stack([xs,ys]).astype(np.float32))
    elong=max(rw,rh)/max(min(rw,rh),1.0)
    return {"area":int(area),"elongation":float(elong),"sides":sides,"centroid_dist":dist,"spans":spans}

#water hsv
def water_pixel_parts(img,std_ksize):
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean=cv2.blur(g,(std_ksize,std_ksize))
    sq=cv2.blur(g*g,(std_ksize,std_ksize))
    std=np.sqrt(np.maximum(sq-mean*mean,0))
    return hsv[...,2],hsv[...,1],std

#water chips
def water_fraction(img,p):
    v,s,std=water_pixel_parts(img,p["water_std_ksize"])
    water=(v<=p["water_max_v"])&(s<=p["water_max_s"])&(std <= p["water_max_std"])
    return float(water.mean())

#features of 1 chip
def extract_features(img,p):
    resp=response_image(img,p)
    mask=binary_mask(resp,p)
    f=largest_blob_features(mask)
    f["response"]=float(np.percentile(resp,99)-np.median(resp))
    f["water_frac"]=water_fraction(img,p)
    return f

#features of many chips
def extract_all(images,p):
    feats=[extract_features(img, p)for img in images]
    return {k:np.array([f[k]for f in feats])for k in FEATURE_NAMES}

#array dict
def feature_matrix(F):
    return np.column_stack([F[k]for k in FEATURE_NAMES])

#decision rule thing
def decide(F,rule):
    weak=F["response"]<rule["min_response"]
    land=F["water_frac"]<rule["min_water_frac"]
    area=(F["area"]<rule["min_area"])|(F["area"]>rule["max_area"])
    shape=F["elongation"]<rule["min_elongation"]
    mode=rule["border_mode"]
    if mode=="strict":border=F["sides"]>0
    elif mode=="one_side":border=F["sides"]>1
    elif mode=="centroid":border=F["centroid_dist"]>rule["max_centroid_dist"]
    else:border=np.zeros(len(F["area"]),dtype=bool)
    span=(F["spans"]==1)&rule["reject_span"]
    too_long=F["elongation"]>rule["max_elongation"]
    reason=np.select([weak,land,area,shape,border,span,too_long],["weak_response","land","area","shape","border","span","too_long"],default="ship")
    return (reason=="ship").astype(int),reason

#brightness
def bright_fraction(images,T):
    gray=np.stack([cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)for im in images])
    return (gray>T).mean(axis=(1,2))