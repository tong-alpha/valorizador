import numpy as np, cv2, json
from core import *; from masks import *
def escala(S):
    """espessura típica das paredes em px (proxy da escala do desenho)"""
    wm=(S["wm"]>0).astype(np.uint8)
    dt=cv2.distanceTransform(wm,cv2.DIST_L2,5)
    mx=cv2.dilate(dt,np.ones((9,9),np.uint8)); ridge=(dt>=mx-1e-3)&(dt>2)
    return float(2*np.median(dt[ridge])) if ridge.any() else 36.0
def features(S):
    esc=escala(S); S["esc"]=esc; k=36.0/esc   # normaliza para a escala de referência (parede 36 px)
    H,W=S["shape"]; cl=S["comp"]; zl=S["zlab"]; comps=S["comps"]
    cent={}; hullm={}
    for c in comps:
        m=(cl==c["id"]).astype(np.uint8); ys,xs=np.where(m)
        cnt,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        pts=np.vstack(cnt); hull=cv2.convexHull(pts); hm=np.zeros((H,W),np.uint8); cv2.fillConvexPoly(hm,hull,1)
        cent[c["id"]]=(int(xs.mean()),int(ys.mean())); hullm[c["id"]]=hm
        c["_m"]=m; c["_hm"]=hm; c["_bb"]=(xs.min(),ys.min(),xs.max(),ys.max())
    F=[]
    for c in comps:
        m=c["_m"]; hm=c["_hm"]; x1,y1,x2,y2=c["_bb"]; bw,bh=x2-x1+1,y2-y1+1
        za=int((zl==c["zone"]).sum()); ha=int(hm.sum())
        inside=[o for o in comps if o is not c and o["zone"]==c["zone"] and hm[cent[o["id"]][1],cent[o["id"]][0]]]
        ain=sum(o["area"] for o in inside)
        dil=cv2.dilate(m,np.ones((5,5),np.uint8)); ring=dil-m
        wall=float((ring&S["barrier"].astype(np.uint8)).sum())/max(ring.sum(),1)
        # vizinhos (outras ilhas) por dilatação larga (atravessa a linha do móvel)
        dl=cv2.dilate(m,np.ones((15,15),np.uint8))-m
        nb=set(np.unique(cl[dl>0]))-{0,c["id"]}
        nbarea=[o["area"] for o in comps if o["id"] in nb]
        zone_comps=[o for o in comps if o["zone"]==c["zone"]]
        big=max(o["area"] for o in zone_comps)
        F.append(dict(id=c["id"],mat=c["mat"],area=c["area"]*k*k,frac=c["area"]/za,fill=c["area"]/(bw*bh),hullfill=c["area"]/ha,
            bw=bw*k,bh=bh*k,ar=max(bw,bh)/max(min(bw,bh),1),wall=wall,nin=len(inside),ainfrac=ain/max(ha,1),
            nnb=len(nb),maxnb=(max(nbarea) if nbarea else 0)*k*k,relbig=c["area"]/big,isbig=float(c["area"]==big),
            zncomp=len(zone_comps),perim_ratio=float(cv2.countNonZero(ring))/max(np.sqrt(c["area"]),1)))
    return F
