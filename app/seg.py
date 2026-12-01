import numpy as np, cv2
from core import *
WET=("BANHO","LAV.","LAV")
OUTDOOR=("TERRAÇO","A.S.")
def OPEN_LAYERS(p):
    d=fitz.open(p); ls=[v["name"] for v in d.get_ocgs().values()]
    return [l for l in ls if l.split("-")[-1][:2] in ("PO","CX","AL","AX","HT","HT")and not l.endswith("ALV")]
def segment(p,txt=None):
    x0,y0,w,h=crop_origin(p); H,W=h,w
    wm=wall_mask(p,(H,W),(x0,y0))
    op=draw_layers(p,OPEN_LAYERS(p),(H,W),(x0,y0))
    opm=cv2.morphologyEx((op>0).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((33,33),np.uint8))
    barrier=(wm|opm).astype(np.uint8)
    free=(barrier==0).astype(np.uint8)
    nz,zlab,zst,_=cv2.connectedComponentsWithStats(free,connectivity=4)
    lbl=labels(txt,(x0,y0),(H,W))
    zone_label={}
    for t,cx,cy in lbl:
        z=zlab[min(cy,H-1),min(cx,W-1)]
        if z>0: zone_label.setdefault(z,[]).append(t)
    # zonas com materiais mistos (abertura sem layer de porta): separa por watershed nos rótulos
    def _mat(t): return "ceramica" if t in WET else "AT" if t=="A.T." else "porcelanato" if t in OUTDOOR else "madeira"
    for z,L in list(zone_label.items()):
        if len({_mat(t) for t in L})>1:
            m=(zlab==z).astype(np.uint8); dist=cv2.distanceTransform(m,cv2.DIST_L2,5)
            mk=np.zeros((H,W),np.int32); seeds=[]
            for i,(t,cx,cy) in enumerate(lbl):
                if zlab[min(cy,H-1),min(cx,W-1)]==z:
                    mk[max(cy-6,0):cy+6,max(cx-6,0):cx+6]=np.where(m[max(cy-6,0):cy+6,max(cx-6,0):cx+6]>0,i+1,0); seeds.append((i+1,t))
            g=cv2.normalize(-dist,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
            ws=cv2.watershed(np.dstack([g]*3),mk)
            # agrupa sementes de mesmo material numa só zona
            newid={}; 
            for sid,t in seeds:
                key=_mat(t); newid.setdefault(key,nz+len(newid)); 
            for sid,t in seeds:
                zlab[(ws==sid)&(m>0)]=newid[_mat(t)]
            nz+=len(newid)
            for key,zid in newid.items():
                zone_label[zid]=[t for sid,t in seeds if _mat(t)==key]
            zone_label.pop(z,None)
    zst=np.array([[0,0,0,0,int((zlab==i).sum())] for i in range(zlab.max()+1)])
    border=set(np.unique(np.r_[zlab[0,:],zlab[-1,:],zlab[:,0],zlab[:,-1]]))-{0}
    return dict(p=p,origin=(x0,y0),shape=(H,W),wm=wm,opm=opm,barrier=barrier,zlab=zlab,zst=zst,zone_label=zone_label,border=border,labels=lbl)
def zone_material(S,z):
    L=S["zone_label"].get(z,[])
    if any(t in WET for t in L): return "ceramica"
    if any(t=="A.T." for t in L): return "AT"
    if any(t in OUTDOOR for t in L): return "porcelanato"
    return "madeira"
