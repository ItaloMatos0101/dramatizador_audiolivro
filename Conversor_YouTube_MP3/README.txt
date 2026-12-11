# Conversor YouTube para MP3

Aplicativo local com interface gráfica em Python (Tkinter), com campo para link,
seleção de qualidade, barra de progresso e botão para abrir a pasta de saída.

## Requisitos

- Windows 10 ou 11
- Python 3 instalado
- FFmpeg instalado e disponível no PATH
- Conexão com a internet

## Instalação

1. Extraia todos os arquivos para uma pasta.
2. Dê dois cliques em `instalar.bat`.
3. Se o instalador avisar que o FFmpeg não foi encontrado, instale-o.
   Com o Windows Package Manager, pode usar `winget install Gyan.FFmpeg`.
4. Depois, dê dois cliques em `iniciar.bat`.

## Uso

1. Cole o link do vídeo.
2. Selecione a qualidade (128, 192, 256 ou 320 kbps).
3. Clique em **Converter para MP3**.
4. Acompanhe o progresso na barra e as mensagens em Detalhes.
5. Clique em **Abrir pasta de MP3** para acessar os arquivos.

Os arquivos ficam na pasta `downloads`, ao lado do programa.

## Observações

- A interface permanece responsiva durante o download.
- A barra acompanha o download; ao terminar, o aplicativo informa a etapa de conversão.
- A qualidade escolhida define a taxa de bits de saída, mas não aumenta a qualidade da fonte.
- Use somente para conteúdo cujo download e conversão você tenha autorização para realizar,
  respeitando direitos autorais e os termos da plataforma.
- Este pacote não inclui Python nem FFmpeg; são dependências instaladas separadamente.
