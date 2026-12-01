import os, estilo, numpy as np, cv2
from core import *; from masks import *; import render as R
from classifier import classify_auto
def analyze(pdf_base, pdf_txt=None, estilo_id=None):
    import estilo
    if estilo_id: estilo.usar(estilo_id)
    S=island_masks(pdf_base,pdf_txt); classify_auto(S); S["pdf_txt"]=pdf_txt; return S
def render(S, overrides=None):
    """overrides: {id:int -> 'piso'|'tapete'|'movel'}. Devolve imagem RGB uint8."""
    for c in S["comps"]:
        c.setdefault("_tipo0",c["tipo"]); c.setdefault("_mat0",c["mat"])
        c["tipo"],c["mat"]=c["_tipo0"],c["_mat0"]          # volta ao automático antes de aplicar correções
        o=(overrides or {}).get(c["id"])
        if isinstance(o,str): c["tipo"]=o
        elif isinstance(o,dict):
            c["tipo"]=o.get("tipo",c["tipo"])
            if o.get("mat"): c["mat"]=o["mat"]
    M=paint_masks(S); H,W=S["shape"]; x0,y0=S["origin"]
    P=R.paint(M,(H,W),(x0,y0))
    base=render_gray(S["p"])[y0:y0+H,x0:x0+W]
    txt=None
    if S.get("pdf_txt") and os.path.exists(S["pdf_txt"]): txt=render_gray(S["pdf_txt"])[y0:y0+H,x0:x0+W]
    import vasos
    vs=vasos.detectar(S["p"],S["origin"],S["shape"]) if estilo.ATUAL.get("vaso") else None
    img=R.finish(P,base,txt,S["wm"],vs)
    return (img*255+0.5).astype(np.uint8)
