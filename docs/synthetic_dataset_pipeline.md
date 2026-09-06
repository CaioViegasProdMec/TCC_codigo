# Dataset sintetico Unity -> YOLO26n

## 1. Preparar a cena no Unity

1. Abra `Cena_6_treinamento`.
2. Execute `TCC > Dataset Sintetico > Configurar Cena Atual`.
3. No objeto `SyntheticDatasetSystem`, confirme a camera e o objeto alvo.
4. Ajuste as faixas do `SyntheticDatasetRandomizer` antes de habilitar as variacoes.
5. Mantenha a camera fixa para preservar a homografia.

O objeto visual inicial pode ser uma caixa, mas sua classe permanece:

```text
0 = unidade_fluxo
```

## 2. Capturar no Unity

Entre em Play e pressione `F8`. A captura cria uma sessao em:

```text
C:/Users/caiov/OneDrive/Documentos/TCC_codigo/dataset_sintetico/raw/session_<data>/
```

Cada frame possui o mesmo nome em `rgb`, `masks` e `metadata`.

O capturador tambem salva uma verificacao visual em `debug`:

```text
session_<data>/debug/frame.png
```

Essa imagem e uma copia do RGB com um retangulo sobre a regiao encontrada na
mascara. O metadata do mesmo frame registra `mask_detected` e as coordenadas
`mask_xmin`, `mask_ymin`, `mask_xmax` e `mask_ymax` de cada instancia.

Para acompanhar a coleta no Console do Unity, habilite `logEachCapture` no
componente `SyntheticDatasetCapture`. As coordenadas das caixas tambem sao
impressas no Console quando o debug e gerado.

## Captura com varias cameras

O componente `SyntheticDatasetCapture` usa `targetCamera` como primeira
camera e permite adicionar outras em `additionalCameras`. Arraste somente as
cameras desejadas para essa lista no Inspector; cameras auxiliares ou de
sombra nao devem ser adicionadas.

Para cada estado randomizado, todas as cameras configuradas geram uma imagem,
mascara, debug e metadata. Os arquivos ficam separados por camera:

```text
session_<data>/rgb/camera_00_Camera_A/frame.png
session_<data>/masks/camera_00_Camera_A/frame.png
session_<data>/debug/camera_00_Camera_A/frame.png
```

O `frame_index` e o `run_id` sao compartilhados entre as visoes do mesmo
estado. Assim, o construtor mantem as imagens correspondentes no mesmo split
de treino, validacao ou teste.

## 3. Construir o dataset YOLO

Na raiz do projeto `TCC_codigo`:

```powershell
python -m src.dataset_generation.build_yolo_dataset --config configs/synthetic_dataset.yaml
```

Para recriar apenas `yolo_v001`:

```powershell
python -m src.dataset_generation.build_yolo_dataset --config configs/synthetic_dataset.yaml --overwrite
```

Confira as imagens de `dataset_sintetico/yolo_v001/quality_control/previews` antes de treinar.

## 4. Treinar o YOLO26n

```powershell
python -m src.dataset_generation.train_yolo26 --config configs/synthetic_dataset.yaml
```

O modelo base configurado e `yolo26n.pt`.

## Expansao de classes

Nunca reutilize um ID com outro significado. Acrescente classes no fim de `classes` e use o mesmo ID no componente `DatasetObject` do Unity.

```yaml
classes:
  0: unidade_fluxo
  1: pallet
  2: componente
```
