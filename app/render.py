import numpy as np, cv2, json, os
from paths import DATA
from core import *; from style import *
PM=json.load(open(os.path.join(DATA,"params_mat.json")))
try: SH=json.load(open(os.path.join(DATA,"params_shadow.json")))
except Exception: SH={}
AT_GRAY=231/255.
def material_color(mat,shape,x0,y0):
    H,W=shape
    if mat=="AT": return np.full((H,W,3),AT_GRAY,np.float32)
    P=PM[mat]; pat=load_pattern(PAT[mat]); sc=P["scale"]
    px,py=P["phase_page"]; per=pat.shape[0]*sc
    T=tile_pattern(pat,(H,W),sc,((px-x0)%per,(py-y0)%per))
    AB=np.array(P["AB"],np.float32)
    return np.clip(T*AB[:,0]+AB[:,1],0,1)
def paint(M,shape,origin,shadow=True,ph_override=None):
    H,W=shape; x0,y0=origin
    out=np.ones((H,W,3),np.float32)
    for mat in ("madeira","porcelanato","ceramica","rug","AT"):
        m=M[mat][:H,:W]
        if m.sum()==0: continue
        c=material_color(mat,shape,x0,y0)
        if shadow and mat in SH:
            s=SH[mat]; a=inner_shadow_a(m.astype(np.float32),s["op"],s["ang"],s["dist"],s["size"],s["k"])
            c=apply_shadow(c,a)
        out=np.where(m[...,None]>0,c,out)
    return out
def finish(paint_img,base_gray,txt_gray,wm):
    H,W=paint_img.shape[:2]
    out=paint_img*(base_gray[:H,:W,None]/255.)
    out=np.where(wm[:H,:W,None]>0,0.0,out)
    if txt_gray is not None: out=out*(txt_gray[:H,:W,None]/255.)
    return np.clip(out,0,1)
