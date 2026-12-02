import numpy as np, cv2, fitz
DPI0=200; DPI=DPI0; S=DPI/72; REL=1.0
def set_dpi(d):
    """muda a resolução de trabalho. REL = tamanho do desenho em pt relativo à escala de referência (parede 36 px a 200 dpi)"""
    global DPI,S,REL
    DPI=int(round(d)); S=DPI/72; REL=DPI0/DPI
PLANTS=["1D","2D1a","2D1b","2D2","3D","3S"]
def render_gray(pdf):
    d=fitz.open(pdf); pm=d[0].get_pixmap(dpi=DPI,colorspace=fitz.csGRAY,alpha=False)
    return np.frombuffer(pm.samples,np.uint8).reshape(pm.h,pm.w)
def ink_bbox(g,thr=250):
    ys,xs=np.where(g<thr); return xs.min(),ys.min(),xs.max(),ys.max()

def layer_xrefs(doc):
    return {v["name"]:k for k,v in doc.get_ocgs().items()}
def render_layers(pdf, names, dpi=None):
    dpi=dpi or DPI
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
    RM=pg.rotation_matrix            # PDFs com página girada (/Rotate): vetores vêm sem rotação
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
            pts=[(p[0]*RM.a+p[1]*RM.c+RM.e,p[0]*RM.b+p[1]*RM.d+RM.f) for p in pts]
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
    """rótulos de ambiente do PDF de textos: [(texto,cx,cy)] em px do recorte"""
    out=[]; H,W=shape; x0,y0=origin
    import os
    if not txt or not os.path.exists(txt): return out
    with pdfplumber.open(txt) as pdf:
        pg=pdf.pages[0]
        ws=pg.extract_words(extra_attrs=["size"],x_tolerance=8)       # letras espaçadas (F O Y E R) viram uma palavra
        grandes=[w["size"] for w in ws if len(w["text"])>=4 and w["text"].isalpha() and w["size"]<=14]
        lim=0.75*max(grandes) if grandes else 6
        def add(t,x,y):
            cx=int(x*S-x0); cy=int(y*S-y0)
            if 0<=cx<W and 0<=cy<H: out.append((t,cx,cy))
        for w in ws:
            t=w["text"]
            if w["size"]>=lim and any(ch.isalpha() for ch in t): add(t,(w["x0"]+w["x1"])/2,(w["top"]+w["bottom"])/2)
        # texto vertical (ex.: COZINHA): letras não-horizontais, lidas de baixo para cima; quebra quando há salto
        ch=[c for c in pg.chars if not c["upright"] and c["text"].isalpha() and c["size"]>=lim*0.5]
        cols={}
        for c in ch: cols.setdefault(round(c["x0"]/4),[]).append(c)
        for L in cols.values():
            L=sorted(L,key=lambda c:-c["top"]); grp=[L[0]]
            for a,b in zip(L,L[1:]):
                if a["top"]-b["bottom"]>max(a["size"],b["size"])*0.9: 
                    if len(grp)>=3: add("".join(c["text"] for c in grp),np.mean([(c["x0"]+c["x1"])/2 for c in grp]),np.mean([(c["top"]+c["bottom"])/2 for c in grp]))
                    grp=[]
                grp.append(b)
            if len(grp)>=3: add("".join(c["text"] for c in grp),np.mean([(c["x0"]+c["x1"])/2 for c in grp]),np.mean([(c["top"]+c["bottom"])/2 for c in grp]))
    return out
