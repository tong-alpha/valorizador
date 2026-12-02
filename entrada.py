"""Entrada por PDF único: o PDF completo (com camadas de texto/cotas) vira o 'TXT';
a 'BASE' é a mesma planta com as camadas que só têm texto desligadas."""
import fitz, shutil
def preparar(full, base_out, txt_out):
    """Grava base_out e txt_out. Devolve dict(avisos=[...], tem_txt=bool, camadas_texto=[...])."""
    d=fitz.open(full); pg=d[0]; av=[]
    xr={v["name"]:k for k,v in d.get_ocgs().items()}
    vec={x.get("layer") for x in pg.get_drawings()}
    txt={t.get("layer") for t in pg.get_texttrace()}
    so_texto=sorted(l for l in txt if l and l not in vec and l in xr)   # camadas com texto e nenhum vetor
    shutil.copyfile(full,txt_out)
    if not xr:
        av.append("O PDF não tem camadas (foi exportado 'achatado'). Sem camadas o app não separa parede, móvel e texto; exporte do CAD mantendo as camadas.")
    if so_texto:
        d.set_layer(-1,off=[xr[l] for l in so_texto]); d.save(base_out)
    else:
        shutil.copyfile(full,base_out)
        if xr: av.append("Não encontrei camada de textos/cotas separada: ambientes não serão identificados pelo nome e os textos ficam como estão no desenho.")
    if not any(n.upper().startswith("ARQ-BAS-ALV") or "ALV" in n.upper() for n in xr) and xr:
        av.append("Não achei a camada de paredes (ALV). O resultado pode sair errado.")
    return dict(avisos=av,tem_txt=bool(so_texto),camadas_texto=so_texto)
