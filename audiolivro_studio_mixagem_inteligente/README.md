# Audiolivro Studio

Aplicação local em Python para sonorizar uma narração já gravada, com trilhas personalizadas, efeitos, logs e mixagem inteligente de volumes.

## Novidade: mixagem inteligente

- A música ambiente é reduzida automaticamente durante a fala e volta suavemente nos silêncios.
- Os efeitos sonoros recebem uma atenuação leve quando a narração está presente.
- O ganho da narração original não é alterado pelo controle automático.
- Um limitador de segurança evita clipping quando a soma das faixas excede o limite digital.
- Os controles da interface definem os volumes base/máximos da música e dos efeitos.

O detector estima a presença de voz pelo nível do áudio original. Ruídos altos podem influenciar essa estimativa; sempre confira o resultado ouvindo trechos.

## Instalação no Windows

Recomendado: Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python audiolivro_studio.py
```

Abra `http://127.0.0.1:7860` no navegador.

## Trilhas próprias/licenciadas

Coloque arquivos WAV ou FLAC em `trilhas_personalizadas/` com estes nomes: `calm`, `suspense`, `sad`, `action`, `happy`, `neutral` ou `default`. Não inclua trilhas comerciais sem autorização.

## Pastas geradas

- `audiolivros_sonorizados/`: arquivos finais.
- `logs/`: histórico de processamento.

Os arquivos de áudio pessoais e logs não devem ser enviados ao GitHub.
