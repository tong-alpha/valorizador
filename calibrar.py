"""Calibra um estilo de projeto a partir de uma planta pronta (BASE + TEXTOS + JPG feito no Photoshop)."""
import os, json, copy, numpy as np, cv2
from PIL import Image
from paths import DATA
import estilo, pipeline, vasos, render as R
from core import *; from masks import paint_masks
from style import load_pattern, tile_pattern, find_phase, lum, PAT
def _fit(ref,T,mask):
    """J = a*P + b por canal, com descarte de outliers"""
    m=mask.copy(); AB=[]
    for c in range(3):
        mm=m.copy()
        for _ in range(3):
            x=T[...,c][mm]; y=ref[...,c][mm]; A=np.c_[x,np.ones_like(x)]
            a,b=np.linalg.lstsq(A,y,rcond=None)[0]; r=y-(a*x+b); mm2=mm.copy(); mm2[mm]=np.abs(r)<2.5*r.std()+1e-6; mm=mm2
        AB.append([float(a),float(b)]); 
    rm=np.sqrt(np.mean([((ref[...,c][mm]-(AB[c][0]*T[...,c][mm]+AB[c][1]))**2).mean() for c in range(3)]))
    return AB,float(rm)
def buscar(ref,mk,m_,sc0,x0,y0,fatores=(0.5,0.67,0.8,1,1.25,1.5,2,3),extra=()):
    """acha escala e fase do padrão do PSD que mais correlacionam com o JPG, na maior região da máscara"""
    H,W=mk.shape; n,lab,st,_=cv2.connectedComponentsWithStats(mk.astype(np.uint8),connectivity=8)
    if n<2: return None
    i=1+int(np.argmax(st[1:,cv2.CC_STAT_AREA])); x,y,w,h,_=st[i]; sub=(lab[y:y+h,x:x+w]==i)
    L=lum(ref)[y:y+h,x:x+w].copy(); L[~sub]=L[sub].mean(); L=L-L.mean(); pat=load_pattern(PAT[m_]); best=None
    cand=sorted({round(sc0*f,3) for f in fatores}|{round(sc0*f,3) for f in np.arange(0.9,1.12,0.02)}|{round(float(e),3) for e in extra})
    for sc in cand:
        if min(pat.shape[:2])*sc<4: continue
        px,py,z=find_phase(L,pat,sc)
        if best is None or z>best[0]: best=(z,sc,px,py)
    z,sc,px,py=best; per=pat.shape[0]*sc
    return sc,((px+x)%per+x0,(py+y)%per+y0),float(z)
def _perfil(L,sub,eixo):
    num=(L*sub).sum(eixo==0 and 1 or 0); cnt=sub.sum(eixo==0 and 1 or 0)
    p=np.where(cnt>25,num/np.maximum(cnt,1),np.nan); pv=np.nan_to_num(p,nan=np.nanmean(p)); tr=np.convolve(pv,np.ones(21)/21,mode="same")
    return p-tr
def _dobra(prof,per,nb=64):
    idx=np.arange(len(prof)); ok=~np.isnan(prof); b=((idx%per)/per*nb).astype(int)%nb
    f=np.bincount(b[ok],prof[ok],nb)/np.maximum(np.bincount(b[ok],minlength=nb),1); return f
def gerar_tile(ref,mask,x0,y0,res=2):
    """Gera a textura de uma cerâmica a partir do próprio JPG: acha o período das juntas e tira a média das peças."""
    H,W=mask.shape; L=ref.mean(-1); sub=mask.astype(np.float32); best=None
    for per in np.arange(45,90,0.25):
        sx=-_dobra(_perfil(L,sub,0),per).min(); sy=-_dobra(_perfil(L,sub,1),per).min()
        if best is None or sx+sy>best[0]: best=(sx+sy,per)
    # refina o período (passo fino) com a máscara toda: o erro de 0,25 px acumula ~6 px ao longo da planta
    for per in np.arange(best[1]-0.3,best[1]+0.3,0.01):
        sx=-_dobra(_perfil(L,sub,0),per,128).min(); sy=-_dobra(_perfil(L,sub,1),per,128).min()
        if sx+sy>best[0]: best=(sx+sy,per)
    per=float(best[1]); nb=128
    fx=np.argmin(_dobra(_perfil(L,sub,0),per,nb))/nb*per; fy=np.argmin(_dobra(_perfil(L,sub,1),per,nb))/nb*per
    # refina a fase: tenta deslocamentos e fica com o que dá a média mais nítida (menor variância dentro da peça)
    n=int(round(per*res)); ys,xs=np.nonzero(mask)
    def tile(fx,fy):
        u=(((xs-fx)%per)/per*n).astype(int)%n; v=(((ys-fy)%per)/per*n).astype(int)%n
        acc=np.zeros((n,n,3)); cnt=np.zeros((n,n))
        np.add.at(acc,(v,u),ref[ys,xs]); np.add.at(cnt,(v,u),1)
        return acc/np.maximum(cnt,1)[...,None],cnt
    t,cnt=tile(fx,fy)
    # preenche posições sem amostra
    miss=(cnt==0).astype(np.uint8)
    t8=(np.clip(t,0,1)*255).astype(np.uint8)
    if miss.any(): t8=cv2.inpaint(t8,miss,3,cv2.INPAINT_TELEA)
    return t8,per,((fx+x0)%per,(fy+y0)%per)
def calibrar(pdf_base,pdf_txt,jpg,eid,nome,base_id="2383"):
    ref=np.asarray(Image.open(jpg).convert("RGB")).astype(np.float32)/255.
    est=estilo.usar(base_id); mat=copy.deepcopy(est["_mat"])
    # 1) primeira passada com o estilo-base, só para obter as máscaras
    S=pipeline.analyze(pdf_base,pdf_txt,base_id); H,W=S["shape"]; x0,y0=S["origin"]
    ref=ref[:H,:W]; H=min(H,ref.shape[0]); W=min(W,ref.shape[1]); ref=ref[:H,:W]
    # zonas do novo estilo (mapa de rótulos vem do arquivo do estilo, que já deve existir)
    estilo.usar(eid) if os.path.exists(os.path.join(DATA,"estilos",eid+".json")) else None
    S=pipeline.analyze(pdf_base,pdf_txt,eid) if estilo.ATUAL.get("id")==eid else S
    M=paint_masks(S); rel={}
    er=lambda m,k:(cv2.erode(m[:H,:W].astype(np.uint8),np.ones((k,k),np.uint8))>0)
    # 2) parede
    wm=er(S["wm"],13); parede=float(np.median(ref[wm][:,0])); rel["parede"]=round(parede,3)
    # 3) pisos com textura: acha escala e fase do padrão do PSD e ajusta a cor (J = a*P + b por canal)
    for m_ in ("madeira","porcelanato","cinza","ceramica","rug"):
        mk=er(M[m_],21 if m_!="rug" else 15)
        if mk.sum()<3000: continue
        if m_ not in mat: mat[m_]=copy.deepcopy(mat["porcelanato"])
        P=mat[m_]
        if "scale" not in P: P.update(copy.deepcopy(est["_mat"]["porcelanato"]))
        b=buscar(ref,mk,m_,P["scale"],x0,y0,fatores=(0.5,0.67,0.8,1,1.25,1.5,2,2.5,3,4),extra=np.arange(0.1,0.42,0.01))
        if b and b[2]>4: P["scale"],P["phase_page"]=b[0],list(b[1]); rel[m_+"_busca"]=(round(b[0],3),round(b[2],1))
        pat=load_pattern(PAT[m_]); sc=P["scale"]; px,py=P["phase_page"]; per=pat.shape[0]*sc
        T=tile_pattern(pat,(H,W),sc,((px-x0)%per,(py-y0)%per))
        AB,rm=_fit(ref,T,mk)
        if np.mean([a_[0] for a_ in AB])<0.1:      # padrão não aparece no JPG: piso liso
            ink=cv2.dilate((np.minimum(render_gray(pdf_base)[y0:y0+H,x0:x0+W],render_gray(pdf_txt)[y0:y0+H,x0:x0+W])<225).astype(np.uint8),np.ones((5,5),np.uint8))>0 if pdf_txt else np.zeros((H,W),bool)
            mk2=er(M[m_],31)&~ink
            if mk2.sum()>20000:
                t8,per,ph=gerar_tile(ref,mk2,x0,y0)
                Image.fromarray(t8).save(os.path.join(DATA,"estilos",eid+"_"+m_+".png"))
                mat[m_]={"tile":"estilos/%s_%s.png"%(eid,m_),"period":per,"phase_page":list(ph)}; rel[m_]=("tile gerado do JPG",round(per,2)); continue
            mat[m_]={"flat":[float(np.median(ref[...,c_][mk])*255) for c_ in range(3)]}; rel[m_]="liso"; continue
        P.pop("flat",None); P["AB"]=AB; rel[m_]=(round(rm*255,2),[round(a_[0],2) for a_ in AB])
    # 5) vasos: textura verde = JPG com as linhas da BASE apagadas
    vs=vasos.detectar(pdf_base,(x0,y0),(H,W)); rel["vasos"]=len(vs)
    if vs:
        base=render_gray(pdf_base)[y0:y0+H,x0:x0+W]
        x1,y1,x2,y2=vs[0]; crop=(ref[y1:y2,x1:x2]*255).astype(np.uint8); lin=(base[y1:y2,x1:x2]<235).astype(np.uint8)
        lin=cv2.dilate(lin,np.ones((3,3),np.uint8)); tex=cv2.inpaint(crop,lin,3,cv2.INPAINT_TELEA)
        os.makedirs(os.path.join(DATA,"estilos"),exist_ok=True)
        Image.fromarray(tex).save(os.path.join(DATA,"estilos",eid+"_vaso.png"))
    json.dump(mat,open(os.path.join(DATA,"estilos",eid+"_mat.json"),"w"),indent=1)
    e=json.load(open(os.path.join(DATA,"estilos",eid+".json"),encoding="utf-8")); e["parede"]=round(parede,3); e["materiais"]="estilos/%s_mat.json"%eid
    json.dump(e,open(os.path.join(DATA,"estilos",eid+".json"),"w"),ensure_ascii=False,indent=1)
    return rel

def oraculo(S,ref):
    """Rótulo 'verdadeiro' de cada ilha a partir do JPG pronto: móvel (branco), tapete ou piso (cor do material)."""
    H,W=S["shape"]; H=min(H,ref.shape[0]); W=min(W,ref.shape[1]); ref=ref[:H,:W]; x0,y0=S["origin"]; cl=S["comp"]; out={}
    mats=estilo.ATUAL["_mat"]
    def cor(m_):
        P=mats.get(m_) or mats["madeira"]
        if "flat" in P: return np.array(P["flat"],np.float32)/255.
        if "tile" in P:
            from PIL import Image as _I
            return np.asarray(_I.open(os.path.join(DATA,P["tile"])).convert("RGB")).reshape(-1,3).mean(0).astype(np.float32)/255.
        pat=load_pattern(PAT[m_]); return np.array([P["AB"][c][0]*pat[...,c].mean()+P["AB"][c][1] for c in range(3)],np.float32)
    cr=cor("rug")
    for c in S["comps"]:
        m=cv2.erode((cl[:H,:W]==c["id"]).astype(np.uint8),np.ones((9,9),np.uint8))>0
        if m.sum()<30: m=(cl[:H,:W]==c["id"])
        px=ref[m]; med=np.median(px,0)
        cp=cr if False else None
        dpiso=np.linalg.norm(med-cor(c["mat"] if c["mat"] in mats else "madeira")); drug=np.linalg.norm(med-cr); dmov=np.linalg.norm(med-1.0)
        d={"piso":dpiso,"tapete":drug,"movel":dmov}
        if c["mat"] in("ceramica","cinza","porcelanato"): d.pop("tapete")   # tapete só em ambiente de madeira
        out[c["id"]]=min(d,key=d.get)
    return out
