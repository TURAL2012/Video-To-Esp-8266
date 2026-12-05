import glob
import json
import os
import cv2
import numpy as np
from PIL import Image

WIDTH = 128
HEIGHT = 64
FRAME_BYTES = (WIDTH * HEIGHT) // 8  # 1024 bytes


def pil_to_xbm_bytes(img: Image.Image) -> bytes:
    gray = img.convert("L").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    bw = gray.convert("1", dither=Image.Dither.FLOYDSTEINBERG)
    arr = np.array(bw, dtype=np.uint8)
    bits = (arr > 0).astype(np.uint8)
    packed = np.packbits(bits, axis=1, bitorder="little")
    return packed.tobytes()


def convert_all_photos(out_dir: str) -> list:
    os.makedirs(out_dir, exist_ok=True)
    patterns = ["media/*.jpg", "media/*.jpeg", "media/*.png", "media/*.webp"]
    files = []
    for pat in patterns:
        files.extend(glob.glob(pat))
    files = sorted(set(files))

    result = []
    for path in files:
        base = os.path.splitext(os.path.basename(path))[0]
        bin_name = f"{base}.bin"
        out_path = os.path.join(out_dir, bin_name)

        with Image.open(path) as img:
            data = pil_to_xbm_bytes(img)
        with open(out_path, "wb") as f:
            f.write(data)

        result.append(bin_name)
        print(f"[PHOTO] {path} -> {out_path} ({len(data)} bytes)")
    return result


def convert_all_videos(out_dir: str, target_fps: int = 8, max_frames: int = 180) -> list:
    os.makedirs(out_dir, exist_ok=True)
    patterns = ["media/*.mp4", "media/*.mov", "media/*.avi", "media/*.mkv"]
    files = []
    for pat in patterns:
        files.extend(glob.glob(pat))
    files = sorted(set(files))

    result = []
    for path in files:
        base = os.path.splitext(os.path.basename(path))[0]
        bin_name = f"{base}.bin"
        out_path = os.path.join(out_dir, bin_name)

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print(f"[WARN] Video acilmadi: {path}")
            continue

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or src_fps <= 1:
            src_fps = 25.0

        step = max(1, int(round(src_fps / float(target_fps))))
        frames_written = 0
        frame_idx = 0

        with open(out_path, "wb") as f:
            while cap.isOpened() and frames_written < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % step == 0:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    xbm_frame = pil_to_xbm_bytes(Image.fromarray(rgb))
                    if len(xbm_frame) == FRAME_BYTES:
                        f.write(xbm_frame)
                        frames_written += 1
                frame_idx += 1

        cap.release()
        result.append(bin_name)
        print(f"[VIDEO] {path} -> {out_path} ({frames_written} frames)")
    return result


def main() -> None:
    os.makedirs("oled", exist_ok=True)
    photos = convert_all_photos("oled/photos")
    videos = convert_all_videos("oled/videos", target_fps=8, max_frames=180)

    manifest = {
        "photos": photos,
        "videos": videos
    }
    with open("oled/manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Manifest updated:", manifest)


if __name__ == "__main__":
    main()
