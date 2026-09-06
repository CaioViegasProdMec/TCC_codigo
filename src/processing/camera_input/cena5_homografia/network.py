import json
import socket
import struct
import time


def create_udp_socket():
    return socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def recv_exact(conn, n):
    data = b""

    while len(data) < n:
        try:
            chunk = conn.recv(n - len(data))
        except socket.timeout:
            continue

        if not chunk:
            return None

        data += chunk

    return data


def receive_jpg_frame(conn):
    header = recv_exact(conn, 4)
    if header is None:
        return None

    frame_len = struct.unpack("<I", header)[0]
    return recv_exact(conn, frame_len)


def receive_frame_packet(conn):
    metadata_header = recv_exact(conn, 4)
    if metadata_header is None:
        return None, None

    metadata_len = struct.unpack("<I", metadata_header)[0]
    metadata_bytes = recv_exact(conn, metadata_len)
    if metadata_bytes is None:
        return None, None

    jpg_header = recv_exact(conn, 4)
    if jpg_header is None:
        return None, None

    jpg_len = struct.unpack("<I", jpg_header)[0]
    jpg_bytes = recv_exact(conn, jpg_len)
    if jpg_bytes is None:
        return None, None

    try:
        metadata = json.loads(metadata_bytes.decode("utf-8"))
    except json.JSONDecodeError:
        metadata = {}

    metadata["python_receive_time"] = time.time()

    return metadata, jpg_bytes


def send_detection(
    udp_sock,
    unity_ip,
    unity_port,
    detection,
    frame_id,
    elapsed_time,
    frame_w,
    frame_h,
    raw_count,
    frame_metadata=None,
    python_process_time_s=-1.0,
):
    detections = [detection] if detection is not None else []
    frame_metadata = frame_metadata or {}

    data = {
        "frame": frame_id,
        "video_time": elapsed_time,
        "frame_w": frame_w,
        "frame_h": frame_h,
        "raw_count": raw_count,
        "capture_sequence": int(frame_metadata.get("capture_sequence", -1)),
        "unity_frame_count": int(frame_metadata.get("unity_frame_count", -1)),
        "capture_unity_time": float(frame_metadata.get("capture_unity_time", -1.0)),
        "capture_realtime_since_startup": float(frame_metadata.get("capture_realtime_since_startup", -1.0)),
        "python_receive_time": float(frame_metadata.get("python_receive_time", -1.0)),
        "python_process_time_s": float(python_process_time_s),
        "detections": detections,
    }

    udp_sock.sendto(json.dumps(data).encode(), (unity_ip, unity_port))

    print(
        f"[Frame {frame_id}] Enviadas {len(detections)} deteccoes | "
        f"brutas={raw_count} | t={elapsed_time:.2f}s | Frame: {frame_w}x{frame_h}",
        flush=True,
    )
