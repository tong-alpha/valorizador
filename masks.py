import numpy as np, cv2
from style import lum
from core import *; from seg import *
MATS=("madeira","porcelanato","ceramica","rug","AT","cinza")
def island_masks(p,txt=None):
    S=segment(p,txt); H,W=S["shape"]; x0,y0=S["origin"]; zl=S["zlab"]
    mob=draw_layers(S["p"],["ARQ-BAS-MOB","ARQ-BAS-SAN"],(H,W),(x0,y0),sem_tracejados=True)
    mob_b=cv2.dilate((mob>0).astype(np.uint8),np.ones((5,5),np.uint8))
    vaz=draw_layers(S["p"],["ARQ-BAS-VAZ"],(H,W),(x0,y0))>0
    paint_zone={}
    for z in range(1,zl.max()+1):
        a=S["zst"][z,cv2.CC_STAT_AREA]
        if a<3000 or z in S["border"]: continue
        if not S["zone_label"].get(z) and a<12000: continue
        if not S["zone_label"].get(z) and (vaz&(zl==z)).sum()>40: continue   # shaft/vazio (X) sem rótulo: não pinta
        mz=zone_material(S,z)
        if mz!='nenhum': paint_zone[z]=mz
    comps=[]  # (zone, material, mask bbox, area, id)
    cl=np.zeros((H,W),np.int32); k=0
    for z,m in paint_zone.items():
        reg=((zl==z)&(mob_b==0)).astype(np.uint8)
        nc,lab,st,_=cv2.connectedComponentsWithStats(reg,connectivity=4)
        for i in range(1,nc):
            if st[i,cv2.CC_STAT_AREA]<150: continue
            k+=1; cl[lab==i]=k; comps.append(dict(id=k,zone=z,mat=m,area=int(st[i,cv2.CC_STAT_AREA])))
    S.update(paint_zone=paint_zone,comp=cl,comps=comps,mob_b=mob_b)
    return S
def paint_masks(S):
    """material por pixel (str) -> dict material->mask uint8, incluindo a faixa junto às linhas"""
    H,W=S["shape"]; cl=S["comp"].astype(np.float32); zl=S["zlab"]
    nid=int(cl.max())+1
    zone_of=np.zeros(nid,np.int32); mat_of=[None]*nid
    for c in S["comps"]:
        zone_of[c["id"]]=c["zone"]
        mat_of[c["id"]]=None if c["tipo"]=="movel" else ("parede" if c["tipo"]=="parede" else ("rug" if c["tipo"]=="tapete" else c["mat"]))
    lab=cl.copy(); band=(S["mob_b"]>0)
    for _ in range(3):
        d=cv2.dilate(lab,np.ones((3,3),np.uint8))
        ok=(lab==0)&band&(d>0)&(zl==zone_of[d.astype(np.int32)])
        lab=np.where(ok,d,lab)
    lab=lab.astype(np.int32); out={}
    for m in MATS:
        ids=[i for i in range(1,nid) if mat_of[i]==m]
        out[m]=np.isin(lab,ids).astype(np.uint8) if ids else np.zeros((H,W),np.uint8)
    out["parede"]=np.isin(lab,[c["id"] for c in S["comps"] if c["tipo"]=="parede"]).astype(np.uint8)
    out["movel"]=np.isin(lab,[c["id"] for c in S["comps"] if c["tipo"]=="movel"]).astype(np.uint8)
    return out
