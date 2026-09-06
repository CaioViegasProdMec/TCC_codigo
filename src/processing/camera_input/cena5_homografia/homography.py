import cv2
import numpy as np

from .config import IMAGE_POINTS, WORLD_POINTS_XZ


def build_homography():
    image_points = np.array(IMAGE_POINTS, dtype=np.float32)
    world_points = np.array(WORLD_POINTS_XZ, dtype=np.float32)

    if len(image_points) < 4 or len(world_points) < 4:
        raise ValueError("Homografia precisa de pelo menos 4 pares pixel/mundo.")

    matrix, status = cv2.findHomography(image_points, world_points, method=0)

    if matrix is None:
        raise RuntimeError("Nao foi possivel calcular a matriz de homografia.")

    return matrix, status


def pixel_to_world_xz(pixel_x, pixel_y, homography_matrix):
    point = np.array([[[float(pixel_x), float(pixel_y)]]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(point, homography_matrix)

    world_x = float(transformed[0][0][0])
    world_z = float(transformed[0][0][1])
    return world_x, world_z


def print_homography_summary(matrix, status):
    print("[Python] Homografia carregada: pixel -> mundo Unity (X/Z)", flush=True)
    print("[Python] Pontos de imagem:", IMAGE_POINTS, flush=True)
    print("[Python] Pontos de mundo X/Z:", WORLD_POINTS_XZ, flush=True)
    print("[Python] Matriz H:", flush=True)
    print(matrix, flush=True)

    if status is not None:
        print(f"[Python] Status dos pontos de calibracao: {status.ravel().tolist()}", flush=True)
