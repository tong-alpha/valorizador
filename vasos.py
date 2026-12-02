import os, numpy as np, cv2, fitz
import core
import estilo
from paths import DATA
def detectar(pdf,origin,shape,min_itens=50):
    """vasos = quadrados (30-45 pt) do layer MOB com muitas linhas dentro (a estrela da folhagem)"""
    ESC=core.S; REL=core.REL
    pg=fitz.open(pdf)[0]; RM=pg.rotation_matrix; ds=[d for d in pg.get_drawings() if d.get("layer")=="ARQ-BAS-MOB"]
    for d in ds: d["rect"]=d["rect"]*RM
    quads=[d["rect"] for d in ds if len(d["items"])==1 and d["items"][0][0] in("qu","re")
           and 28*REL<d["rect"].width<46*REL and abs(d["rect"].width-d["rect"].height)<2.5*REL]
    out=[]; H,W=shape; x0,y0=origin
    for r in sorted(quads,key=lambda r:r.width*r.height):
        if any(r.intersects(o) for o in [q for q in out]): continue   # fica o menor dos quadrados sobrepostos
        n=sum(1 for d in ds if d["rect"].width*d["rect"].height<r.width*r.height*1.0 and (d["rect"]&r).get_area()>0.5*d["rect"].get_area())
        if n>=min_itens: out.append(r)
    return [(int(r.x0*ESC-x0),int(r.y0*ESC-y0),int(round(r.x1*ESC-x0)),int(round(r.y1*ESC-y0))) for r in out]
_tex=None
def textura():
    global _tex
    p=estilo.ATUAL.get("vaso")
    if not p: return None
    f=os.path.join(DATA,p)
    if not os.path.exists(f): return None
    from PIL import Image
    return np.asarray(Image.open(f).convert("RGB")).astype(np.float32)/255.
def pintar(img,vasos):
    tex=textura()
    if tex is None: return img
    H,W=img.shape[:2]; out=img.copy()
    sh=np.zeros((H,W),np.float32)
    for x1,y1,x2,y2 in vasos: sh[y1:y2,x1:x2]=1
    sh=cv2.GaussianBlur(np.roll(sh,4,axis=0),(0,0),5)*0.45        # sombra projetada
    out=out*(1-sh[...,None]*(1-0.25))
    for x1,y1,x2,y2 in vasos:
        out[max(y1-3,0):y2+3,max(x1-3,0):x2+3]=1.0                   # borda branca
        t=cv2.resize(tex,(x2-x1,y2-y1),interpolation=cv2.INTER_AREA)
        out[y1:y2,x1:x2]=t
    return out
