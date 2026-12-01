import os, json
from paths import DATA
PRIO=["nenhum","ceramica","AT","cinza","porcelanato","madeira"]   # prioridade quando uma zona tem vários rótulos
ATUAL={}
def listar():
    d=os.path.join(DATA,"estilos"); out=[]
    for f in sorted(os.listdir(d)):
        if f.endswith(".json") and not f.startswith("_") and "_mat" not in f:
            out.append((f[:-5],json.load(open(os.path.join(d,f),encoding="utf-8"))["nome"]))
    return out
def usar(id_):
    e=json.load(open(os.path.join(DATA,"estilos",id_+".json"),encoding="utf-8"))
    ATUAL.clear(); ATUAL.update(e); ATUAL["id"]=id_
    ATUAL["_mat"]=json.load(open(os.path.join(DATA,e["materiais"]),encoding="utf-8"))
    sp=os.path.join(DATA,e["sombras"]); ATUAL["_sh"]=json.load(open(sp)) if os.path.exists(sp) else {}
    ATUAL["_map"]={t.upper():m for m,L in e["zonas"].items() for t in L}
    return ATUAL
def mat_do_rotulo(t):
    """material do rótulo, ou None se não faz parte do mapa. Aceita texto colado (ex.: TERRAÇOTERRAÇO)."""
    t=t.upper(); m=ATUAL["_map"]
    if t in m: return m[t]
    for k in sorted(m,key=len,reverse=True):
        if len(k)>=4 and k in t: return m[k]
    return None
def mat_da_zona(labels):
    ms={mat_do_rotulo(t) for t in labels}-{None}
    for m in PRIO:
        if m in ms: return m
    return "madeira"
usar("2383")
