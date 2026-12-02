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

def _tracejados_circulares(drs):
    """índices (desenho,item) que pertencem a circunferências/arcos TRACEJADOS (giro de porta, área de manobra, projeção).
    Casos: (a) padrão de traço do CAD (dashes) em curvas; (b) traços soltos -- cada traço é um desenho pequeno (poucos itens)
    ou uma linha/arco curto -- dispostos sobre um círculo, com vãos entre eles. Linhas contínuas (louça, mesa redonda) nunca entram."""
    skip=set(); E=[]                                   # E: (itens,ponta_a,ponta_b,comprimento)
    for di,dd in enumerate(drs):
        ds=(dd.get("dashes") or "").strip(); tracej=ds not in("","[] 0","[] 0.0")
        r=dd["rect"]
        if tracej and any(it[0]=="c" for it in dd["items"]) and max(r.width,r.height)>20:
            skip.update((di,ii) for ii in range(len(dd["items"]))); continue
        if len(dd["items"])<=8 and np.hypot(r.width,r.height)<=42:          # um traço = um desenho pequeno
            pts=[]
            for it in dd["items"]:
                if it[0]=="l": pts+=[it[1],it[2]]
                elif it[0]=="c": pts+=[it[1],it[4]]
                elif it[0] in("re","qu"): pts+=[it[1].tl,it[1].br] if it[0]=="re" else [it[1].ul,it[1].lr]
            if len(pts)<2: continue
            A=np.array([[p.x,p.y] for p in pts]); D=np.linalg.norm(A[:,None]-A[None],axis=2); a,b=np.unravel_index(D.argmax(),D.shape)
            ev=np.linalg.eigvalsh(np.cov(A.T)+1e-9*np.eye(2)); alongado=np.sqrt(ev[1]/max(ev[0],1e-9))>=3     # traço fino; "L" ou quadradinho não
            if D[a,b]>0.3 and alongado: E.append(([(di,ii) for ii in range(len(dd["items"]))],A[a],A[b],float(D[a,b]),di))
        else:
            for ii,it in enumerate(dd["items"]):
                if it[0]=="l": a,b=it[1],it[2]
                elif it[0]=="c": a,b=it[1],it[4]
                else: continue
                L=float(np.hypot(b.x-a.x,b.y-a.y))
                if 0.3<L<=14: E.append(([(di,ii)],np.array([a.x,a.y]),np.array([b.x,b.y]),L,(di,ii)))
    n=len(E)
    if n<8: return skip
    from scipy.spatial import cKDTree
    M=np.array([(e[1]+e[2])/2 for e in E]); T=cKDTree(M); L0=float(np.median([e[3] for e in E]))
    par=list(range(n))
    def f(i):
        while par[i]!=i: par[i]=par[par[i]]; i=par[i]
        return i
    for i,j in T.query_pairs(r=2.6*L0+6):
        if abs(E[i][3]-E[j][3])<0.6*max(E[i][3],E[j][3])+2: par[f(i)]=f(j)
    G={}
    for i in range(n): G.setdefault(f(i),[]).append(i)
    rng=np.random.default_rng(0)
    for ids in G.values():
        if len(ids)<8: continue
        ids=list(ids)
        ends=np.array([e for i in ids for e in (E[i][1],E[i][2])])
        # contínuo? (pontas de PEÇAS DIFERENTES que se encostam): polilinha sólida não é tracejado
        tt=cKDTree(ends); toca=0
        for k in range(len(ids)):
            for q in (2*k,2*k+1):
                if any(m//2!=k for m in tt.query_ball_point(ends[q],0.4)): toca+=1
        if toca/(2*len(ids))>0.35: continue
        C=np.array([(E[i][1]+E[i][2])/2 for i in ids]); Dv=np.array([E[i][2]-E[i][1] for i in ids])
        Dv=Dv/np.maximum(np.linalg.norm(Dv,axis=1,keepdims=True),1e-9)
        alive=np.ones(len(ids),bool)
        while alive.sum()>=8:                         # extrai um círculo por vez (círculos podem se sobrepor)
            idx=np.where(alive)[0]; best=None
            for _ in range(250):
                a,b,c=C[rng.choice(idx,3,replace=False)]
                d=2*(a[0]*(b[1]-c[1])+b[0]*(c[1]-a[1])+c[0]*(a[1]-b[1]))
                if abs(d)<1e-6: continue
                ux=((a@a)*(b[1]-c[1])+(b@b)*(c[1]-a[1])+(c@c)*(a[1]-b[1]))/d
                uy=((a@a)*(c[0]-b[0])+(b@b)*(a[0]-c[0])+(c@c)*(b[0]-a[0]))/d
                r=float(np.hypot(a[0]-ux,a[1]-uy))
                if not 15<=r<=200: continue
                rad=C-np.array([ux,uy]); dist=np.linalg.norm(rad,axis=1)
                tang=np.abs(((rad/np.maximum(dist[:,None],1e-9))*Dv).sum(1))          # |cos| entre raio e traço: ~0 = tangente
                inl=alive&(np.abs(dist-r)<0.04*r+0.6)&(tang<0.25)
                if best is None or inl.sum()>best[0].sum(): best=(inl,ux,uy,r)
            if best is None or best[0].sum()<8: break
            inl,ux,uy,r=best
            ang=np.sort(np.arctan2(C[inl,1]-uy,C[inl,0]-ux)); gap=np.diff(np.r_[ang,ang[0]+2*np.pi]).max()
            if best[0].sum()>=10 and gap<=2*np.pi/3:      # traços ao redor de (quase) toda a volta, sem lacuna grande
                for k in np.where(inl)[0]: skip.update(E[ids[k]][0])
            alive&=~inl
    return skip
def draw_layers(pdf, names, shape, origin, min_w=1, scale=1.0, sem_tracejados=False):
    """desenha as layers pedidas (vetor→raster, 255=tinta) no recorte; origin=(x0,y0) em px @DPI"""
    d=fitz.open(pdf); pg=d[0]; H,W=shape; x0,y0=origin
    RM=pg.rotation_matrix            # PDFs com página girada (/Rotate): vetores vêm sem rotação
    out=np.zeros((H,W),np.uint8)
    drs=[dd for dd in pg.get_drawings() if dd.get("layer") in names]
    ign=_tracejados_circulares(drs) if sem_tracejados else set()
    for di,dd in enumerate(drs):
        w=max(min_w,int(round((dd.get("width") or 0.1)*S*scale)))
        for ii,it in enumerate(dd["items"]):
            if (di,ii) in ign: continue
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
    a=(alv>0).astype(np.uint8)
    # fechamento adaptativo: o contorno da parede (duas linhas) só vira parede maciça se o fechamento alcançar a espessura.
    # Varre tamanhos; o maior salto de área marca a espessura -> usa esse tamanho + folga. Sem salto, mantém 33 (plantas anteriores).
    Ks=[25,33,41,49,57,65]; A=[int(cv2.morphologyEx(a,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8)).sum()) for k in Ks]
    jump=[A[i+1]/max(A[i],1) for i in range(len(Ks)-1)]; i=int(np.argmax(jump))
    K=min(Ks[i+1]+8,65) if (jump[i]>1.35 and Ks[i+1]>33) else 33
    c=cv2.morphologyEx(a,cv2.MORPH_CLOSE,np.ones((K,K),np.uint8))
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
