import numpy as np, cv2, fitz
DPI=200; S=DPI/72
PLANTS=["1D","2D1a","2D1b","2D2","3D","3S"]
def render_gray(pdf):
    d=fitz.open(pdf); pm=d[0].get_pixmap(dpi=DPI,colorspace=fitz.csGRAY,alpha=False)
    return np.frombuffer(pm.samples,np.uint8).reshape(pm.h,pm.w)
def ink_bbox(g,thr=250):
    ys,xs=np.where(g<thr); return xs.min(),ys.min(),xs.max(),ys.max()

def layer_xrefs(doc):
    return {v["name"]:k for k,v in doc.get_ocgs().items()}
def render_layers(pdf, names, dpi=DPI):
    """renderiza só as layers pedidas (fitz respeita OCG). Retorna gray uint8 (255=branco)"""
    d=fitz.open(pdf); xr=layer_xrefs(d)
    on=[xr[n] for n in names if n in xr]
    d.set_layer(-1,basestate="OFF",on=on)
    pm=d[0].get_pixmap(dpi=dpi,colorspace=fitz.csGRAY,alpha=False)
    return np.frombuffer(pm.samples,np.uint8).reshape(pm.h,pm.w)
def crop_origin(pdf):
    g=render_gray(pdf); x0,y0,x1,y1=ink_bbox(g); return x0,y0,x1-x0+1,y1-y0+1

def _bez(p0,p1,p2,p3,n=10):
    t=np.linspace(0,1,n)[:,None]; P=[np.array([p.x,p.y]) for p in (p0,p1,p2,p3)]
    return (1-t)**3*P[0]+3*(1-t)**2*t*P[1]+3*(1-t)*t**2*P[2]+t**3*P[3]
def draw_layers(pdf, names, shape, origin, min_w=1, scale=1.0):
    """desenha as layers pedidas (vetor→raster, 255=tinta) no recorte; origin=(x0,y0) em px @DPI"""
    d=fitz.open(pdf); pg=d[0]; H,W=shape; x0,y0=origin
    out=np.zeros((H,W),np.uint8)
    for dd in pg.get_drawings():
        if dd.get("layer") not in names: continue
        w=max(min_w,int(round((dd.get("width") or 0.1)*S*scale)))
        for it in dd["items"]:
            if it[0]=="l": pts=[(it[1].x,it[1].y),(it[2].x,it[2].y)]
            elif it[0]=="c": pts=[tuple(q) for q in _bez(*it[1:5])]
            elif it[0]=="re": r=it[1]; pts=[(r.x0,r.y0),(r.x1,r.y0),(r.x1,r.y1),(r.x0,r.y1),(r.x0,r.y0)]
            elif it[0]=="qu": q=it[1]; pts=[(q.ul.x,q.ul.y),(q.ur.x,q.ur.y),(q.lr.x,q.lr.y),(q.ll.x,q.ll.y),(q.ul.x,q.ul.y)]
            else: continue
            P=np.array([[p[0]*S-x0,p[1]*S-y0] for p in pts],np.float32).round().astype(np.int32)
            cv2.polylines(out,[P],False,255,w)
    return out

import pdfplumber
def wall_mask(pdf,shape,origin):
    H,W=shape
    alv=draw_layers(pdf,["ARQ-BAS-ALV"],shape,origin)
    c=cv2.morphologyEx((alv>0).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((33,33),np.uint8))
    vaz=draw_layers(pdf,["ARQ-BAS-VAZ"],shape,origin)
    n,lab,st,_=cv2.connectedComponentsWithStats(cv2.dilate((vaz>0).astype(np.uint8),np.ones((3,3),np.uint8)),connectivity=8)
    for i in range(1,n):
        x,y,w,h=st[i,:4]; c[y+4:y+h-4,x+4:x+w-4]=0
    return cv2.erode(c,np.ones((3,3),np.uint8))
def labels(txt,origin,shape):
    out=[]; H,W=shape; x0,y0=origin
    import os
    if not txt or not os.path.exists(txt): return out
    with pdfplumber.open(txt) as pdf:
        pg=pdf.pages[0]
        for w in pg.extract_words(extra_attrs=["size"]):
            t=w["text"]
            if w["size"]>10 and any(ch.isalpha() for ch in t):
                cx=int((w["x0"]+w["x1"])/2*S-x0); cy=int((w["top"]+w["bottom"])/2*S-y0)
                if 0<=cx<W and 0<=cy<H: out.append((t,cx,cy))
        # texto vertical (ex.: COZINHA): junta letras não-horizontais de mesma coluna, lidas de baixo para cima
        ch=[c for c in pg.chars if not c["upright"] and c["text"].isalpha()]
        cols={}
        for c in ch: cols.setdefault(round(c["x0"]/4),[]).append(c)
        for L in cols.values():
            if len(L)<3: continue
            L=sorted(L,key=lambda c:-c["top"]); t="".join(c["text"] for c in L)
            cx=int(np.mean([(c["x0"]+c["x1"])/2 for c in L])*S-x0); cy=int(np.mean([(c["top"]+c["bottom"])/2 for c in L])*S-y0)
            if 0<=cx<W and 0<=cy<H: out.append((t,cx,cy))
    return out
