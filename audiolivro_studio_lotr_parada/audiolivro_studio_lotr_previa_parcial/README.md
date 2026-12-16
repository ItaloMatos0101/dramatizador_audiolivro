# Audiolivro Studio — O Senhor dos Anéis (continuidade de cenas)

Aplicação local em Python para sonorizar uma narração já gravada. A voz original é preservada; o programa acrescenta música e efeitos sonoros.

## Atualizações desta versão

- **Continuidade entre parágrafos e capítulos:** depois que um local ou personagem é reconhecido, o contexto permanece ativo mesmo que o nome não apareça nos segmentos seguintes. A ambientação só muda quando uma nova referência reconhecida atualiza o contexto. Pausas longas entre capítulos não apagam o estado narrativo.
- **Contexto herdado registrado:** o relatório e os logs indicam quando a ambientação anterior foi mantida, inclusive após pausas longas.
- **Música mais alta:** controle de 0 a 100%, padrão 48%. A música continua sendo reduzida durante a fala, mas menos do que na versão anterior.
- **Efeitos mais audíveis:** controle de 0 a 100%, padrão 75%. Os efeitos recebem apenas uma redução muito pequena durante a narração.
- Perfil narrativo com 49 personagens e locais de *O Senhor dos Anéis*, aliases em português/inglês, temas por região/personagem e ambientes sonoros.
- Trilhas e efeitos personalizados próprios/licenciados continuam aceitos; na ausência deles, o programa usa síntese original.
- Mantém logs, processamento em blocos e exportação MP3/WAV.

## Como funciona a continuidade

O sistema atualiza o local ativo quando um novo local é citado e mantém esse local nos parágrafos seguintes. Se aparecer apenas um personagem, ele atualiza o personagem ativo sem apagar o local já estabelecido. Se não houver novos nomes, a cena anterior continua. Isso também funciona quando existe uma pausa longa entre segmentos, como costuma ocorrer entre capítulos num arquivo único.

A identificação inicial ainda depende da transcrição do Whisper e de nomes/aliases reconhecidos. Não é uma compreensão semântica completa: uma mudança de cena sem qualquer referência reconhecível pode exigir revisão manual. A aplicação não identifica quem está falando e não deduz identidades apenas por pronomes.

## Instalação no Windows

Recomendado: Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python audiolivro_studio.py
```

Abra `http://127.0.0.1:7860` no navegador. Na primeira execução, o modelo Whisper será baixado; depois, a análise roda localmente.

## Controles de volume

- Música: 0–100%, padrão 48%. Aumente gradualmente se a trilha ainda estiver discreta.
- Efeitos: 0–100%, padrão 75%. Aumente se os efeitos personalizados estiverem baixos.
- A voz original não recebe ganho. O limitador de segurança só atua se a soma ameaçar distorcer; em mixagens muito fortes, ele pode reduzir o sinal combinado para evitar clipping.

## Pastas de áudio

- `trilhas_personalizadas/`: WAV/FLAC preferencialmente, com nomes como `shire.wav`, `rivendell.wav`, `moria.wav`, `rohan.wav`, `gondor.wav`, `mordor.wav`, `fellowship.wav` e `default.wav`.
- `efeitos_personalizados/`: WAV/FLAC/OGG com nomes como `birds.wav`, `horse.wav`, `cavern.wav`, `fire.wav`, `metal.wav`, `magic.wav`, `wind.wav`, `bell.wav`, `rain.wav`, `thunder.wav`, `door.wav`, `steps.wav` e `impact.wav`.

O pacote não inclui arquivos de áudio de terceiros. Consulte `RECURSOS_WEB_SENHOR_DOS_ANEIS.md`, baixe diretamente das fontes e confira a licença antes de usar/publicar. Não extraia nem utilize trilhas comerciais dos filmes sem autorização. A própria obra literária também exige as autorizações aplicáveis para adaptação, narração e distribuição.

## Privacidade e repositório

O processamento é local após o download inicial do Whisper. Não envie narrações, resultados, logs, trilhas ou efeitos pessoais/licenciados ao GitHub.


## Prévia parcial durante o processamento

Durante a etapa de mixagem, o aplicativo exporta um arquivo WAV de prévia a cada 45 segundos de áudio sonorizado. A interface atualiza o player **“Último trecho concluído”** para que você possa ouvir esse trecho enquanto o restante do audiolivro continua sendo processado.

As prévias ficam em `audiolivros_sonorizados/previas/`. Elas são segmentos independentes de aproximadamente 45 segundos; o arquivo final completo continua sendo disponibilizado no player de resultado final ao término. A primeira prévia só aparece depois da transcrição e análise, quando a mixagem começa.

## Parar uma dramatização em andamento

Durante a execução, use o botão **⏹ Parar dramatização** na interface. O pedido é tratado sem aguardar o fim da fila principal. A transcrição é interrompida no próximo segmento reconhecido e a mixagem no próximo bloco de áudio. O codificador é encerrado, o arquivo final incompleto é descartado e o log da execução é preservado em `logs/`.

A interrupção é cooperativa: uma operação interna que já esteja em andamento (por exemplo, carregamento inicial do modelo Whisper ou decodificação de um bloco) termina antes que o cancelamento seja aplicado.
