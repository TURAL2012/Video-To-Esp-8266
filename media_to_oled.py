import json
import os
import cv2
import numpy as np
from PIL import Image, ImageOps

WIDTH = 128
HEIGHT = 64
FRAME_BYTES = (WIDTH * HEIGHT) // 8  # 1024 bytes

PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def pil_to_xbm_bytes(img: Image.Image) -> bytes:
    img = ImageOps.exif_transpose(img)
    gray = img.convert("L").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    bw = gray.convert("1", dither=Image.Dither.FLOYDSTEINBERG)
    arr = np.array(bw, dtype=np.uint8)
    bits = (arr > 0).astype(np.uint8)
    packed = np.packbits(bits, axis=1, bitorder="little")
    return packed.tobytes()


def save_photo_bin(src_path: str, dst_bin_path: str) -> bool:
    try:
        os.makedirs(os.path.dirname(dst_bin_path) or ".", exist_ok=True)
        with Image.open(src_path) as img:
            data = pil_to_xbm_bytes(img)
        if len(data) != FRAME_BYTES:
            return False
        with open(dst_bin_path, "wb") as f:
            f.write(data)
        print(f"[OK PHOTO] {src_path} -> {dst_bin_path}")
        return True
    except Exception as e:
        print(f"[ERR PHOTO] {src_path}: {e}")
        return False


def save_video_bin(src_path: str, dst_bin_path: str, target_fps: int = 8, max_frames: int = 180) -> bool:
    try:
        os.makedirs(os.path.dirname(dst_bin_path) or ".", exist_ok=True)
        cap = cv2.VideoCapture(src_path)
        if not cap.isOpened():
            print(f"[ERR VIDEO] Cannot open: {src_path}")
            return False

        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not src_fps or src_fps <= 1:
            src_fps = 25.0

        step = max(1, int(round(src_fps / float(target_fps))))
        frames_written = 0
        frame_idx = 0

        with open(dst_bin_path, "wb") as f:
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
        print(f"[OK VIDEO] {src_path} -> {dst_bin_path} ({frames_written} frames)")
        return frames_written > 0
    except Exception as e:
        print(f"[ERR VIDEO] {src_path}: {e}")
        return False


def scan_dir_media(src_dir: str, out_photo_dir: str, out_video_dir: str) -> tuple[list[str], list[str]]:
    photos = []
    videos = []

    if not os.path.isdir(src_dir):
        return photos, videos

    for entry in sorted(os.listdir(src_dir)):
        if entry.startswith("."):
            continue
        full_path = os.path.join(src_dir, entry)
        if not os.path.isfile(full_path):
            continue

        base, ext = os.path.splitext(entry)
        ext = ext.lower()
        bin_name = f"{base}.bin"

        if ext in PHOTO_EXTS:
            if save_photo_bin(full_path, os.path.join(out_photo_dir, bin_name)):
                photos.append(bin_name)
        elif ext in VIDEO_EXTS:
            if save_video_bin(full_path, os.path.join(out_video_dir, bin_name)):
                videos.append(bin_name)

    return photos, videos


def main() -> None:
    media_root = "media"
    oled_root = "oled"
    os.makedirs(media_root, exist_ok=True)
    os.makedirs(os.path.join(oled_root, "photos"), exist_ok=True)
    os.makedirs(os.path.join(oled_root, "videos"), exist_ok=True)

    root_photos, root_videos = scan_dir_media(
        media_root,
        os.path.join(oled_root, "photos"),
        os.path.join(oled_root, "videos"),
    )

    folders_data = []
    for entry in sorted(os.listdir(media_root)):
        if entry.startswith("."):
            continue
        sub_src = os.path.join(media_root, entry)
        if os.path.isdir(sub_src):
            sub_photos, sub_videos = scan_dir_media(
                sub_src,
                os.path.join(oled_root, "photos", entry),
                os.path.join(oled_root, "videos", entry),
            )
            folders_data.append({
                "name": entry,
                "photos": sub_photos,
                "videos": sub_videos,
            })

    manifest = {
        "photos": root_photos,
        "videos": root_videos,
        "folders": folders_data,
    }

    manifest_path = os.path.join(oled_root, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Updated:", manifest_path)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
