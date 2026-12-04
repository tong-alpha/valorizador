# Valorizador de Plantas — contexto do projeto

Dono: Tong (arquiteto, LE Arquitetos, São Paulo). Fala português; responda em português.

## Objetivo
App local que automatiza a "valorização gráfica" de plantas: PDF de CAD com layers -> JPG renderizado (hoje feito à mão no Photoshop).
**Prioridade nº 1: consistência** (mesma entrada + mesmo estilo = mesma saída). Sem IA generativa: pipeline determinístico.

## Fluxo de trabalho com o Tong
- Ele dá "apontamentos" (correções) por planta. Plantas corrigidas + JPG final entram no treino.
- Ele gera o .exe sozinho: GitHub -> Add file -> Upload files -> Commit -> Actions -> Run workflow -> baixar o artefato `Valorizador-Windows`. Nada de push automático daqui.
- Antes de entregar qualquer mudança no motor: medir em TODAS as plantas conhecidas. Só entra regra que melhora sem estragar nada (já rejeitamos várias que pareciam boas).
- Pedidos de "debater" = não construir; só discutir.
- Entregar zip versionado (Valorizador_projeto_vNN.zip) e lembrar os passos do GitHub. Nunca incluir código de senha (a v13 com senha quebrou no .exe do usuário; ele pediu para remover).

## Arquitetura (app/)
- `entrada.py` PDF único -> BASE (camadas só-texto desligadas) + TXT (completo).
- `core.py` render de layers/vetores (PyMuPDF), `_tracejados_circulares` (filtro de círculos tracejados), `wall_mask` com fechamento adaptativo, `set_dpi/REL`.
- `seg.py` zonas por ambiente (nomes via texto TX3); `masks.py` ilhas = zona menos banda de móveis (MOB+SAN dilatados).
- `features.py` 16 features por ilha; `classifier.py` RandomForest (150 árvores, pesos por planta, exclui planta "3S"); tipos: piso/tapete/movel/parede.
- `pipeline.py` `analyze()` (mede escala, renormaliza dpi se esc/36 <0.72 ou >1.4) e `render(S, overrides)`.
- `autocorr.py` modo "Auto-corrigir": só 1 regra validada (fragmento <=300 px de móvel, confiança <0.8, colado em piso/tapete >=20000 px). Ganho real pequeno (2 ilhas em 1372).
- `calibrar.py` calibra estilo (materiais) a partir do JPG final; `oraculo()` rotula ilhas pelo JPG.
- `server.py` http 127.0.0.1:8765 (/api/upload, analyze, render, autocorrigir, estilos); `web/index.html` UI (Revisar | Auto-corrigir | Resultado; ferramentas Piso/Tapete/Móvel/Parede).
- Estilos por projeto em `data/estilos/<id>.json` (+ materiais png/json). Existem: 2347, 2373, 2383, 2488 (calibrado da planta 3S; 2343 ainda usa 2373). Dados de treino: `data/feat_train.json`, modelo `data/clf.joblib`.
- Layers típicas: ARQ-BAS-ALV paredes, MOB, SAN, REV, POR, CXO, VAZ, AX* (círculos/giros), PRJ, EST-PIL; TX3 (nomes de ambiente) e COT-INT (cotas) são só texto.

## Lições que custaram caro
- Escala: espessura de parede NÃO é proxy de escala (varia por projeto); por isso renormaliza-se o dpi só se fora de 0.72–1.4.
- Parede grossa: fechamento fixo falhava; hoje é adaptativo (varre K, maior salto).
- Círculos tracejados (giro de porta, projeção) cortavam tapetes em ilhas. O filtro exige traços alongados, círculo RANSAC, tangência, >=8 traços, vão angular <=120°; limite de tamanho de traço 42 pt (24 falhava na 2343 layer AX8).
- Segundo estágio por contexto de vizinhos: piorou (consertou 6, quebrou 3). Regras de vizinhança no corretor automático: quase nenhuma passou no teste.
- Memória: features por recorte de ilha (não máscara cheia) para plantas em 300 dpi.
- Validar sempre deixando uma planta de fora de cada vez (LOO); acurácia ~97% por ilha em 13 plantas; as 6 plantas 2488 (STD,3S,3D,2D2,2D1,1D) deram 10 erros em 590 ilhas sem treino nelas e 8 deixando cada uma de fora após treinar nas outras. Hoje o treino tem 20 plantas.

## Armadilhas de avaliação
- `calibrar.oraculo(S, ref)` espera `ref` em float 0–1 (RGB). Passar uint8 0–255 rotula tudo como móvel e parece 'erro' em ilhas grandes.
- A linha branca fina que aparece nos JPGs finais da 2488 (cabo/luminária) NÃO existe no PDF; o app não a desenha e ela não cria ilhas.

## Limitações / pendências conhecidas
- Dormitório pequeno com tapete redondo (2488 2D2/2D1/1D): piso e tapete saem como móvel com confiança baixa; ficam como incertas para revisão.
- Faixa abaixo do terraço na planta 2373-07 sai com madeira (usar ferramenta Móvel).
- Estilo da 2052 não calibrado (falta JPG final); ~24 ilhas incertas nela.
- Âncora do azulejo do banho: pergunta sem resposta do usuário.
- Ilha de parede com posse mista não pode ser pintada parcialmente pela ferramenta Parede.
- As 2343.R11.03–05 ainda usam estilo 2373 (falta calibrar estilo próprio).

## Próximos passos que o Tong quer
Estender o método para pavimento tipo, corte e implantação (cada um com regras próprias) e transformar o processo em skill. Precisa de ~5–10 pares PDF+JPG finais de cada tipo, com layers organizadas.

## Como rodar localmente
`pip install -r requirements.txt` e `python main.py` (abre o navegador). PDFs/JPGs de referência NÃO estão no repositório: ficam numa pasta do Tong.
