# Cena 5 - Pipeline multicamera

Este documento registra a organizacao proposta para a evolucao multicamera do TCC,
mantendo o Unity como centro da simulacao, reconstrucao espacial e validacao.

## Objetivo

Evoluir o sistema atual de rastreamento 2D para um modelo multicamera, no qual
duas ou mais cameras virtuais capturam o mesmo processo produtivo. O Python
executa a deteccao e o tracking com YOLO, enquanto o Unity usa as informacoes
das cameras da cena para estimar a posicao 3D dos produtos e mover as sombras
digitais.

## Arquitetura proposta

```text
Unity - Camera 1
Unity - Camera 2
        |
        | TCP
        v
Python - YOLO + tracking por camera
        |
        | UDP
        v
Unity - associacao + triangulacao + sombras digitais
        |
        v
CSV + metricas
```

## Organizacao Unity

```text
Assets/Scripts/
  Core/
    UnityMainThreadDispatcher.cs

  CameraStreaming/
    CameraStreamer.cs
    FrameExporter.cs

  Tracking/
    MultiShadowReceiver.cs

  Calibration/
    CameraPointPixelReporter.cs
    CameraScreenshotCapture.cs

  Recording/
    PositionRecorder.cs
    CoordinateRecorder.cs
    ShadowOnlyRecorder.cs

  Movement/
    CubePathMover.cs
    ResetPosition.cs
```

## Organizacao Python

```text
src/processing/
  video_input/
    yolo_video_multi_tracker.py

  camera_input/
    yolo_unity_camera_multi_tracker.py
```

## Proximos scripts esperados

```text
Unity:
  MultiCameraStreamer.cs
  MultiCameraTriangulationReceiver.cs
  DualCameraTriangulationTester.cs

Python:
  yolo_multicamera_tracker.py
```

## Ordem recomendada de desenvolvimento

1. Validar a Cena 5 com a Camera 1 ja calibrada.
2. Criar uma Camera 2 lateral ou obliqua.
3. Implementar um teste geometrico sem YOLO: projetar o cubo real nas duas
   cameras, gerar raios e triangular a posicao 3D.
4. Substituir os pixels ideais por pixels vindos do YOLO.
5. Expandir para dois cubos com associacao multiobjeto.

## Observacao metodologica

O modelo atual usa raycasting contra um plano fixo, adequado quando o produto se
move em uma superficie conhecida. O modelo multicamera permitiria estimar a
posicao 3D sem assumir altura fixa, sendo uma evolucao natural para cenarios com
rampas, variacao de altura ou oclusoes parciais.
