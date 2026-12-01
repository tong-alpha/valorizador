# Valorizador de Plantas

Transforma o PDF da base (BASE.pdf) e o PDF de textos (TXT.pdf) na planta valorizada (JPG).

## Como usar
1. Abra `Valorizador.exe`. Uma janela preta aparece e o navegador abre sozinho.
2. Envie o PDF da BASE e o PDF de TEXTOS, e clique em "Analisar planta".
3. Revise as ilhas com borda tracejada (piso, tapete ou móvel). "Manter sugestões" aceita todas.
4. Clique em "Gerar planta valorizada". O JPG é salvo em `Documentos\Valorizador`.
5. Para encerrar, feche a janela preta.

Os PDFs precisam manter os layers do CAD (ARQ-BAS-ALV, ARQ-BAS-MOB etc.).

## Como gerar o executável
- Pelo GitHub: suba esta pasta num repositório, abra a aba Actions, execute "Gerar executavel Windows" e baixe o arquivo Valorizador-Windows.
- Na sua máquina: instale o Python 3.12 e dê duplo-clique em `build_windows.bat`.
