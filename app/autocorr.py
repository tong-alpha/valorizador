"""Corretor automático de pequenos erros. Só entram regras que, medidas nas 13 plantas (leave-one-plant-out),
melhoraram o resultado sem estragar nada. Cada correção volta como {id, de, para, motivo} para o usuário aceitar/desfazer."""
import numpy as np, cv2
RAIO=13            # anel de vizinhança (px, escala normalizada)
AMAX=300           # fragmento minúsculo
CONF_MAX=0.80      # só mexe onde o classificador já estava inseguro
VIZ_MIN=20000      # vizinho grande
def autocorrigir(S):
    cl=S["comp"]; H,W=cl.shape; A={c["id"]:c for c in S["comps"]}; out=[]
    for c in S["comps"]:
        if c["tipo"]!="movel" or c["area"]>AMAX or c["conf"]>=CONF_MAX: continue
        m=(cl==c["id"]).astype(np.uint8); ys,xs=np.nonzero(m)
        if not len(ys): continue
        y0,y1,x0,x1=max(ys.min()-8,0),min(ys.max()+9,H),max(xs.min()-8,0),min(xs.max()+9,W)
        mm=m[y0:y1,x0:x1]; ring=cv2.dilate(mm,np.ones((RAIO,RAIO),np.uint8))-mm; sub=cl[y0:y1,x0:x1]
        u,n=np.unique(sub[ring>0],return_counts=True)
        viz=[(int(k),o) for o,k in zip(u,n) if o not in(0,c["id"]) and A[int(o)]["tipo"] in("piso","tapete") and A[int(o)]["area"]>=VIZ_MIN]
        if not viz: continue
        k,o=max(viz); v=A[int(o)]
        out.append(dict(id=c["id"],de="movel",para=v["tipo"],mat=v["mat"] if v["tipo"]=="piso" else None,
                        motivo="fragmento minúsculo de móvel colado em %s grande e classificador inseguro (%d%%)"%(v["tipo"],round(c["conf"]*100))))
    return out
