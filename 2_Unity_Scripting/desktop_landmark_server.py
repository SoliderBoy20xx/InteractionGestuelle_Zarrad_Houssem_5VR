"""Small local MediaPipe service used only by the Unity Editor webcam scene."""

from __future__ import annotations

import argparse
import socket
import struct
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--task", type=Path, required=True)
    args = parser.parse_args()

    # This helper performs only hand detection/feature extraction. Unity loads the
    # exported forest binary and classifies these features on its own side.
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.task)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
    )
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    # Bind loopback only: the Unity desktop demo communicates with this process locally.
    udp.bind(("127.0.0.1", args.port))

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            packet, peer = udp.recvfrom(65507)
            # Request header is little-endian uint32 sequence + uint32 reply port;
            # the remainder of the datagram is a JPEG-encoded frame.
            if len(packet) < 9:
                continue
            sequence = struct.unpack_from("<I", packet, 0)[0]
            reply_port = struct.unpack_from("<I", packet, 4)[0]
            encoded = np.frombuffer(packet, dtype=np.uint8, offset=8)
            bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            feature_values = np.zeros(42, dtype=np.float32)
            found = False

            if bgr is not None:
                # OpenCV decodes BGR, while MediaPipe expects SRGB channel ordering.
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                result = landmarker.detect(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                )
                if result.hand_landmarks:
                    # Preserve training's 21-point ordering and min-coordinate/max-span
                    # normalization so Unity's forest sees the same 42-value input shape.
                    hand = result.hand_landmarks[0]
                    xs = np.asarray([point.x for point in hand], dtype=np.float32)
                    ys = np.asarray([point.y for point in hand], dtype=np.float32)
                    min_x, min_y = float(xs.min()), float(ys.min())
                    scale = max(float(xs.max() - min_x), float(ys.max() - min_y), 1e-6)
                    feature_values = np.stack(
                        ((xs - min_x) / scale, (ys - min_y) / scale), axis=1
                    ).reshape(-1)
                    found = True

            # Fixed 173-byte response: sequence, hand-found flag, and 42 float32 values.
            # A zero-filled feature vector accompanies found=False and must not be classified.
            response = struct.pack("<IB42f", sequence, int(found), *feature_values)
            udp.sendto(response, ("127.0.0.1", reply_port))


if __name__ == "__main__":
    main()
