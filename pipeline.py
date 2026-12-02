import os, estilo, numpy as np, cv2
from core import *; from masks import *; import render as R
from classifier import classify_auto
def analyze(pdf_base, pdf_txt=None, estilo_id=None):
    import estilo
    if estilo_id: estilo.usar(estilo_id)
    import core
    from features import escala
    from seg import segment
    core.set_dpi(core.DPI0)
    S0=segment(pdf_base,pdf_txt); e=escala(S0)
    # normaliza a escala: se a parede sair muito fora da referência (36 px), refaz a leitura numa resolução
    # que devolve a planta à escala de referência -> textura, sombra e classificador enxergam sempre o mesmo tamanho
    # só renormaliza quando a diferença é grande demais para ser variação de espessura de parede (ex.: 1:75 ou 1:100 vs 1:50)
    if e/36.0<0.72 or e/36.0>1.4:
        core.set_dpi(min(max(core.DPI0*36.0/e,90),600))
    S=island_masks(pdf_base,pdf_txt); classify_auto(S); S["pdf_txt"]=pdf_txt
    S["dpi"]=core.DPI; S["esc_medida"]=e; return S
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
    wm=np.maximum(S["wm"],M["parede"][:S["wm"].shape[0],:S["wm"].shape[1]]) if "parede" in M else S["wm"]   # ilhas marcadas como parede
    img=R.finish(P,base,txt,wm,vs)
    return (img*255+0.5).astype(np.uint8)
