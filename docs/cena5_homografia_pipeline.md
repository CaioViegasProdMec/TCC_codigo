# Cena 5 - Pipeline com homografia

Este pipeline substitui a conversao por raycasting pela conversao direta via homografia.

## Fluxo

```text
Unity / Cena_5_homografia
Camera fixa de processamento
        ↓ TCP
Python recebe frame 640x640
        ↓
YOLO detecta o cubo vermelho
        ↓
Python pega o ponto da bbox configurado
        ↓
Homografia converte pixel → mundo Unity X/Z
        ↓ UDP
Unity recebe world_x/world_z
        ↓
Receiver cria/move o cubo azul
        ↓
Recorder salva erro real vs shadow em CSV
```

## Arquivos Python

Entrada:

```text
src/processing/camera_input/yolo_unity_camera_single_homografia.py
```

Modulos:

```text
src/processing/camera_input/cena5_homografia/config.py
src/processing/camera_input/cena5_homografia/homography.py
src/processing/camera_input/cena5_homografia/detector.py
src/processing/camera_input/cena5_homografia/network.py
src/processing/camera_input/cena5_homografia/debug_visualization.py
src/processing/camera_input/cena5_homografia/server.py
```

## Arquivos Unity

```text
Assets/Scripts/Cena_5_homografia/Cena5HomographyCameraStreamer.cs
Assets/Scripts/Cena_5_homografia/Cena5HomographyShadowReceiver.cs
Assets/Scripts/Cena_5_homografia/Cena5HomographyPointPixelReporter.cs
Assets/Scripts/Cena_5_homografia/Cena5HomographyPositionCsvRecorder.cs
```

## Configuracao esperada no Unity

Crie um GameObject vazio, por exemplo:

```text
Cena5_HomographySystem
```

Adicione nele:

```text
Cena5HomographyCameraStreamer
Cena5HomographyShadowReceiver
Cena5HomographyPositionCsvRecorder
Cena5HomographyPointPixelReporter
```

No `Cena5HomographyCameraStreamer`:

```text
Stream Camera = camera fixa de processamento
Capture Width = 640
Capture Height = 640
Target FPS = 5
JPG Quality = 60
Exclude Shadow Layer From Capture = true
```

No `Cena5HomographyShadowReceiver`:

```text
Listen Port = 6000
Shadow Name = Cena5_Homography_Shadow
Surface Y = 0
Use Smoothing = false
Disable Shadow Colliders = true
```

No `Cena5HomographyPositionCsvRecorder`:

```text
Tracked Pairs > Element 0
Label = Cubo_1
Real Cube = cubo vermelho
Shadow Cube = vazio
Auto Find Shadow Name = Cena5_Homography_Shadow
Receiver = Cena5_HomographySystem
```

No `Cena5HomographyPointPixelReporter`:

```text
Target Camera = camera fixa de processamento
Image Width = 640
Image Height = 640
Points = quatro pontos de calibracao no chao
Report Key = F1
```

## Recalibracao

Sempre que a camera mudar de posicao, rotacao, FOV, resolucao ou aspect ratio, rode o `Cena5HomographyPointPixelReporter` novamente e atualize os pontos em:

```text
src/processing/camera_input/cena5_homografia/config.py
```

Os pontos em `IMAGE_POINTS` sao pixels da imagem. Os pontos em `WORLD_POINTS_XZ` sao as coordenadas correspondentes no mundo Unity, usando X e Z.
