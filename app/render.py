import numpy as np, cv2, json, os
from paths import DATA
from core import *; from style import *
import estilo, vasos as vasos_mod
AT_GRAY=231/255.
_tc={}
def _tile_img(rel):
    if rel not in _tc:
        from PIL import Image
        _tc[rel]=np.asarray(Image.open(os.path.join(DATA,rel)).convert('RGB')).astype(np.float32)/255.
    return _tc[rel]
def material_color(mat,shape,x0,y0):
    H,W=shape
    PM=estilo.ATUAL["_mat"]
    if mat=="AT": return np.full((H,W,3),AT_GRAY,np.float32)
    P=PM[mat]
    if "tile" in P:
        t=_tile_img(P["tile"]); n=t.shape[0]; per=P["period"]; px,py=P["phase_page"]
        ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
        u=(((xs+x0-px)%per)/per*n); v=(((ys+y0-py)%per)/per*n)
        big=cv2.copyMakeBorder(t,2,2,2,2,cv2.BORDER_WRAP)
        return np.clip(cv2.remap(big,(u+2).astype(np.float32),(v+2).astype(np.float32),cv2.INTER_LINEAR),0,1)
    if "flat" in P: return np.broadcast_to(np.array(P["flat"],np.float32)/255.,(H,W,3)).copy()
    pat=load_pattern(PAT[mat]); sc=P["scale"]
    px,py=P["phase_page"]; per=pat.shape[0]*sc
    T=tile_pattern(pat,(H,W),sc,((px-x0)%per,(py-y0)%per))
    AB=np.array(P["AB"],np.float32)
    return np.clip(T*AB[:,0]+AB[:,1],0,1)
def paint(M,shape,origin,shadow=True,ph_override=None):
    H,W=shape; x0,y0=origin
    out=np.ones((H,W,3),np.float32)
    SH=estilo.ATUAL["_sh"]
    for mat in M:
        if mat in("movel","parede"): continue
        m=M[mat][:H,:W]
        if m.sum()==0: continue
        c=material_color(mat,shape,x0,y0)
        if shadow and mat in SH:
            s=SH[mat]; a=inner_shadow_a(m.astype(np.float32),s["op"],s["ang"],s["dist"],s["size"],s["k"])
            c=apply_shadow(c,a)
        out=np.where(m[...,None]>0,c,out)
    return out
def finish(paint_img,base_gray,txt_gray,wm,vasos=None):
    H,W=paint_img.shape[:2]
    p=paint_img.copy()
    if vasos: p=vasos_mod.pintar(p,vasos)
    cor=float(estilo.ATUAL.get("parede",0.0))
    p=np.where(wm[:H,:W,None]>0,cor,p)            # miolo da parede; o contorno preto vem das linhas da BASE
    out=p*(base_gray[:H,:W,None]/255.)
    if txt_gray is not None: out=out*(txt_gray[:H,:W,None]/255.)
    return np.clip(out,0,1)
