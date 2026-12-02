import numpy as np, cv2
from scipy import ndimage as ndi
from core import *; from masks import *
def escala(S):
    """espessura típica das paredes em px (proxy da escala do desenho)"""
    wm=(S["wm"]>0).astype(np.uint8)
    dt=cv2.distanceTransform(wm,cv2.DIST_L2,5)
    mx=cv2.dilate(dt,np.ones((9,9),np.uint8)); ridge=(dt>=mx-1e-3)&(dt>2)
    return float(2*np.median(dt[ridge])) if ridge.any() else 36.0
PAD=10
def features(S):
    """atributos por ilha, calculados em recortes (memória proporcional à ilha, não à planta)"""
    H,W=S["shape"]; cl=S["comp"]; zl=S["zlab"]; comps=S["comps"]
    esc=escala(S); S["esc"]=esc; k=1.0   # a escala é tratada na leitura (resolução); espessura de parede varia por projeto
    objs=ndi.find_objects(cl.astype(np.int32))
    zarea=np.bincount(zl.ravel().astype(np.int64))
    bar=S["barrier"]
    G={}
    for c in comps:
        sl=objs[c["id"]-1]; ys0,ys1,xs0,xs1=sl[0].start,sl[0].stop,sl[1].start,sl[1].stop
        m=(cl[sl]==c["id"]).astype(np.uint8)
        yy,xx=np.nonzero(m)
        cnt,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        hull=cv2.convexHull(np.vstack(cnt)); hm=np.zeros_like(m); cv2.fillConvexPoly(hm,hull,1)
        G[c["id"]]=dict(m=m,hm=hm,off=(xs0,ys0),cent=(int(xx.mean())+xs0,int(yy.mean())+ys0),bw=xs1-xs0,bh=ys1-ys0,ha=int(hm.sum()),sl=sl)
    F=[]
    for c in comps:
        g=G[c["id"]]; m=g["m"]; hm=g["hm"]; ox,oy=g["off"]; bw,bh=g["bw"],g["bh"]
        za=int(zarea[c["zone"]]); ha=g["ha"]
        inside=[]
        for o in comps:
            if o is c or o["zone"]!=c["zone"]: continue
            cx,cy=G[o["id"]]["cent"]; lx,ly=cx-ox,cy-oy
            if 0<=lx<hm.shape[1] and 0<=ly<hm.shape[0] and hm[ly,lx]: inside.append(o)
        ain=sum(o["area"] for o in inside)
        # recorte com margem para os anéis de dilatação
        y0=max(oy-PAD,0); y1=min(oy+bh+PAD,H); x0=max(ox-PAD,0); x1=min(ox+bw+PAD,W)
        mm=np.zeros((y1-y0,x1-x0),np.uint8); mm[oy-y0:oy-y0+bh,ox-x0:ox-x0+bw]=m
        dil=cv2.dilate(mm,np.ones((5,5),np.uint8)); ring=dil-mm
        wall=float((ring&bar[y0:y1,x0:x1].astype(np.uint8)).sum())/max(ring.sum(),1)
        dl=cv2.dilate(mm,np.ones((15,15),np.uint8))-mm
        nb=set(np.unique(cl[y0:y1,x0:x1][dl>0]))-{0,c["id"]}
        nbarea=[o["area"] for o in comps if o["id"] in nb]
        zone_comps=[o for o in comps if o["zone"]==c["zone"]]
        big=max(o["area"] for o in zone_comps)
        F.append(dict(id=c["id"],mat=c["mat"],area=c["area"]*k*k,frac=c["area"]/za,fill=c["area"]/(bw*bh),hullfill=c["area"]/ha,
            bw=bw*k,bh=bh*k,ar=max(bw,bh)/max(min(bw,bh),1),wall=wall,nin=len(inside),ainfrac=ain/max(ha,1),
            nnb=len(nb),maxnb=(max(nbarea) if nbarea else 0)*k*k,relbig=c["area"]/big,isbig=float(c["area"]==big),
            zncomp=len(zone_comps),perim_ratio=float(cv2.countNonZero(ring))/max(np.sqrt(c["area"]),1)))
    return F
