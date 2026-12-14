# Audiolivro Studio — Perfil narrativo de O Senhor dos Anéis

Aplicação local em Python para sonorizar uma narração já gravada. A voz original é preservada; o programa acrescenta música e efeitos, com mixagem inteligente de volume.

## Novidades desta versão

- Perfil de obra selecionável: **Auto detectar obra**, **O Senhor dos Anéis** ou **Genérico**.
- Reconhecimento por transcrição de personagens e locais da Terra-média, incluindo Frodo, Samwise, Merry, Pippin, Gandalf, Aragorn, Legolas, Gimli, Boromir, Faramir, Gollum/Sméagol, Sauron, Saruman, Galadriel, Elrond, Théoden, Éowyn, Éomer e Rei-Bruxo.
- Reconhecimento de locais como Condado, Bree, Valfenda, Moria, Lothlórien, Fangorn, Rohan, Isengard, Gondor, Mordor, Monte da Perdição e Pântanos Mortos.
- A trilha muda de tema musical conforme local/personagem detectado. Existem progressões harmônicas originais sintetizadas para cada tema; elas **não copiam** a trilha sonora dos filmes.
- Efeitos ambientais associados a locais: pássaros para o Condado/Fangorn, brilho sutil para Valfenda/Lothlórien, eco de caverna para Moria, cascos para Rohan, fogo para Mordor/Monte da Perdição, metal para Isengard e vento para os Pântanos Mortos.
- Arquivos de música próprios/licenciados podem substituir os temas sintetizados. Arquivos de efeitos WAV/FLAC/OGG podem substituir os efeitos sintetizados.
- Mantém logs, processamento em blocos, exportação MP3/WAV e ducking automático da música durante a fala.

## Limites importantes

A identificação é baseada nos nomes e apelidos encontrados na transcrição do Whisper. Ela não entende perfeitamente a semântica, não sabe quem está falando e não identifica personagens que não sejam mencionados pelo nome/apelido no trecho. O relatório mostra as ocorrências encontradas para revisão. Em caso de transcrição incorreta, a cena pode receber o tema errado.

A obra literária também é protegida por direitos autorais: antes de distribuir ou monetizar um audiobook dramatizado, obtenha as autorizações necessárias para adaptação, narração e distribuição.

O sistema não baixa, extrai nem inclui as trilhas comerciais dos filmes de Peter Jackson/Howard Shore. O pacote contém somente código e referências a recursos. Faça download dos recursos diretamente da página do autor e confira a licença vigente antes de publicar ou monetizar o audiobook.

## Instalação no Windows

Recomendado: Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python audiolivro_studio.py
```

Abra `http://127.0.0.1:7860` no navegador. Na primeira execução, o modelo Whisper é baixado. Depois, a transcrição é local.

## Como a obra é identificada

O perfil **O Senhor dos Anéis** vem selecionado por padrão. A opção **Auto detectar obra** ativa o dicionário da Terra-média quando encontra nomes característicos na transcrição; **Genérico** desativa esse dicionário. A detecção é textual: não reconhece a identidade da voz, não deduz personagens apenas por pronomes e pode falhar se o Whisper transcrever um nome incorretamente. O relatório inclui personagens/locais e horários aproximados.

Quando um trecho cita um local e um personagem ao mesmo tempo, a paisagem musical do local tem prioridade; em trechos sem local reconhecido, o personagem escolhe uma família temática.

## Música personalizada

Coloque arquivos WAV ou FLAC na pasta `trilhas_personalizadas/`. O nome do arquivo determina o tema:

| Arquivo | Aplicação |
|---|---|
| `shire.wav` | Condado, cotidiano hobbit, acolhimento |
| `bree.wav` | estalagem, estrada, viagem |
| `rivendell.wav` | Valfenda, refúgio élfico |
| `lothlorien.wav` | Lothlórien, atmosfera élfica/mística |
| `fangorn.wav` | floresta antiga |
| `moria.wav` | minas, cavernas, tensão subterrânea |
| `rohan.wav` | cavalgadas, planícies, heroísmo |
| `isengard.wav` | forja, indústria, ameaça |
| `gondor.wav` | reino, cidade, solenidade |
| `mordor.wav` | sombra, ameaça, terra vulcânica |
| `mount_doom.wav` | Monte da Perdição, tensão final |
| `dead_marshes.wav` | pântanos e mistério |
| `fellowship.wav` | tema de jornada/companheirismo |
| `wizard.wav`, `elven.wav`, `dwarven.wav`, `ring_dark.wav` | famílias de personagens |

Se um arquivo específico não existir, o motor usa uma composição sintetizada original. Também são aceitos `calm.wav`, `suspense.wav`, `sad.wav`, `action.wav`, `happy.wav`, `neutral.wav` e `default.wav` como fallback.

## Efeitos sonoros personalizados

Coloque WAV, FLAC ou OGG em `efeitos_personalizados/`. Use nomes exatos: `birds.wav`, `horse.wav`, `cavern.wav`, `fire.wav`, `metal.wav`, `magic.wav`, `wind.wav`, `bell.wav`, `rain.wav`, `thunder.wav`, `door.wav`, `steps.wav` ou `impact.wav`. Quando o arquivo não existir ou não puder ser lido, o programa gera um efeito sintético equivalente. Os arquivos externos são convertidos para mono, reamostrados e limitados a 8 segundos.

## Recursos da Web pesquisados

Consulte `RECURSOS_WEB_SENHOR_DOS_ANEIS.md` para links selecionados de música ambiente e efeitos que podem combinar com cada região. Os arquivos não são redistribuídos neste ZIP; baixe-os diretamente das páginas de origem, verifique os termos e converta para WAV/FLAC antes de colocar nas pastas.

## GitHub

Não envie narrações, resultados, logs, trilhas ou efeitos pessoais/licenciados ao repositório. O `.gitignore` fornecido evita incluir arquivos de áudio e saídas locais.
