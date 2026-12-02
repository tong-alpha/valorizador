import os, io, json, base64, tempfile, threading, traceback, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import numpy as np, cv2
from paths import WEB
STATE={"dir":tempfile.mkdtemp(prefix="valorizador_"),"S":None,"nome":"planta","busy":False}
SCALE=0.5
# Acesso por senha (guardada apenas como hash PBKDF2 salgado, não em texto)
import hashlib, hmac, secrets
_SALT=bytes.fromhex("28f98f6c270f8435f40cc7262c1b339c"); _HASH=bytes.fromhex("6a25226bb2eb8d31c760aebb04f0f92f29ba1e7d5cd4694809ba62f43b5693a4")
_TOK=set(); _FALHAS={"n":0,"ate":0.0}
def _senha_ok(s): return hmac.compare_digest(hashlib.pbkdf2_hmac("sha256",s.encode("utf-8"),_SALT,200000),_HASH)
def out_dir():
    d=os.path.join(os.path.expanduser("~"),"Documents","Valorizador"); os.makedirs(d,exist_ok=True); return d
def png_b64(a):
    ok,buf=cv2.imencode(".png",a); return base64.b64encode(buf.tobytes()).decode()
def do_analyze(estilo_id=None):
    import pipeline
    from core import render_gray
    pb=os.path.join(STATE["dir"],"base.pdf"); pt=os.path.join(STATE["dir"],"txt.pdf")
    if not os.path.exists(pb): raise ValueError("Envie o PDF BASE.")
    S=pipeline.analyze(pb,pt if os.path.exists(pt) else None,estilo_id); STATE["S"]=S
    H,W=S["shape"]; x0,y0=S["origin"]; sh=(int(W*SCALE),int(H*SCALE))
    cl=S["comp"].astype(np.int32); idm=np.zeros((H,W,3),np.uint8); idm[...,0]=cl&255; idm[...,1]=cl>>8
    idm=cv2.resize(idm,sh,interpolation=cv2.INTER_NEAREST)
    base=render_gray(pb)[y0:y0+H,x0:x0+W]
    if os.path.exists(pt): base=np.minimum(base,render_gray(pt)[y0:y0+H,x0:x0+W])
    base=cv2.resize(base,sh,interpolation=cv2.INTER_AREA)
    import estilo as E
    mats=[m for m in E.ATUAL["_mat"] if m!="rug"]+["AT"]
    return dict(w=sh[0],h=sh[1],tem_txt=os.path.exists(pt),mats=mats,nome=STATE["nome"],avisos=STATE.get("avisos",[]),esc=round(S.get("esc",0),1),
        comps=[dict(id=c["id"],mat=c["mat"] or "",tipo=c["tipo"],conf=round(c["conf"],2),area=c["area"]) for c in S["comps"]],
        unc=S["uncertain"],ids=png_b64(idm[...,::-1].copy()),base=png_b64(base))
def do_render(over):
    import pipeline
    S=STATE["S"]
    if S is None: raise ValueError("Analise uma planta primeiro.")
    img=pipeline.render(S,{int(k):v for k,v in over.items()})
    ok,buf=cv2.imencode(".jpg",img[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,95]); data=buf.tobytes()
    path=os.path.join(out_dir(),f"{STATE['nome']}_valorizada.jpg"); open(path,"wb").write(data)
    return data,path
class H(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def _send(self,code,body,ctype="application/json",extra=None):
        if isinstance(body,(dict,list)): body=json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type",ctype); self.send_header("Content-Length",str(len(body)))
        for k,v in (extra or {}).items(): self.send_header(k,v)
        self.end_headers(); self.wfile.write(body)
    def _auth(self):
        for kv in (self.headers.get("Cookie") or "").split(";"):
            k,_,v=kv.strip().partition("=")
            if k=="vt" and v in _TOK: return True
        return False
    def do_GET(self):
        p=urlparse(self.path).path; p="/index.html" if p=="/" else p
        if p=="/api/auth": return self._send(200,{"ok":self._auth()})
        if p.startswith("/api/") and not self._auth(): return self._send(401,{"erro":"Acesso protegido por senha."})
        if p=="/api/estilos":
            import estilo; return self._send(200,[{"id":i,"nome":n} for i,n in estilo.listar()])
        f=os.path.normpath(os.path.join(WEB,p.lstrip("/")))
        if not f.startswith(WEB) or not os.path.isfile(f): return self._send(404,b"nao encontrado","text/plain")
        ct={"html":"text/html; charset=utf-8","js":"text/javascript","css":"text/css","png":"image/png"}.get(f.rsplit(".",1)[-1],"application/octet-stream")
        self._send(200,open(f,"rb").read(),ct)
    def do_POST(self):
        u=urlparse(self.path); n=int(self.headers.get("Content-Length",0)); body=self.rfile.read(n)
        try:
            if u.path=="/api/login":
                if time.time()<_FALHAS["ate"]: return self._send(429,{"erro":"Muitas tentativas. Aguarde alguns segundos."})
                if _senha_ok(str(json.loads(body or b"{}").get("senha",""))):
                    _FALHAS["n"]=0; t=secrets.token_hex(24); _TOK.add(t)
                    return self._send(200,{"ok":True},extra={"Set-Cookie":"vt=%s; Path=/; HttpOnly; SameSite=Strict"%t})
                _FALHAS["n"]+=1
                if _FALHAS["n"]>=3: _FALHAS["ate"]=time.time()+min(5*_FALHAS["n"],60)
                time.sleep(0.5); return self._send(401,{"erro":"Senha incorreta."})
            if not self._auth(): return self._send(401,{"erro":"Acesso protegido por senha."})
            if u.path=="/api/upload":
                q=parse_qs(u.query); kind=q["kind"][0]; nome=q.get("nome",[""])[0]
                if kind=="full":
                    import entrada
                    open(os.path.join(STATE["dir"],"full.pdf"),"wb").write(body)
                    r=entrada.preparar(os.path.join(STATE["dir"],"full.pdf"),os.path.join(STATE["dir"],"base.pdf"),os.path.join(STATE["dir"],"txt.pdf"))
                    STATE["avisos"]=r["avisos"]
                    if not r["tem_txt"]: os.remove(os.path.join(STATE["dir"],"txt.pdf"))
                    import re; nm=re.sub(r"(?i)[_\- .]?(txt|base)(?=[_\- .]|$)","",os.path.splitext(os.path.basename(nome))[0]).strip("_- ."); STATE["nome"]=nm or "planta"
                    return self._send(200,{"ok":True,"avisos":r["avisos"]})
                if kind not in("base","txt"): raise ValueError("tipo inválido")
                open(os.path.join(STATE["dir"],kind+".pdf"),"wb").write(body)
                if kind=="base" and nome: STATE["nome"]=os.path.splitext(os.path.basename(nome))[0].replace("_BASE","").replace("BASE","") or "planta"
                return self._send(200,{"ok":True})
            if u.path=="/api/remover_txt":
                p=os.path.join(STATE["dir"],"txt.pdf")
                if os.path.exists(p): os.remove(p)
                return self._send(200,{"ok":True})
            if u.path=="/api/analyze": return self._send(200,do_analyze((json.loads(body or b"{}") or {}).get("estilo")))
            if u.path=="/api/autocorrigir":
                import autocorr
                if STATE["S"] is None: raise ValueError("Analise uma planta primeiro.")
                return self._send(200,{"mudancas":autocorr.autocorrigir(STATE["S"])})
            if u.path=="/api/render":
                data,path=do_render(json.loads(body or b"{}").get("overrides",{}))
                return self._send(200,data,"image/jpeg",{"X-Arquivo":base64.b64encode(path.encode()).decode()})
            self._send(404,{"erro":"rota"})
        except Exception as e:
            traceback.print_exc(); self._send(500,{"erro":str(e)})
def run(port=8765,open_browser=True):
    try: srv=ThreadingHTTPServer(("127.0.0.1",port),H)
    except OSError: srv=ThreadingHTTPServer(("127.0.0.1",0),H)   # porta ocupada: escolhe outra
    port=srv.server_address[1]
    url=f"http://127.0.0.1:{port}/"
    if open_browser:
        import webbrowser; threading.Timer(0.8,lambda:webbrowser.open(url)).start()
    print("Valorizador rodando em",url,"- feche esta janela para encerrar.",flush=True); srv.serve_forever()
