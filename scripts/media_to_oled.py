import json
import os
import subprocess
import cv2
import numpy as np
from PIL import Image, ImageOps

WIDTH, HEIGHT = 128, 64
FRAME_BYTES = (WIDTH * HEIGHT) // 8
PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
AUDIO_EXTS = {".mp3", ".wav", ".ogg", ".m4a", ".pcm"}

def img_to_xbm(img: Image.Image) -> bytes:
    img = ImageOps.exif_transpose(img).convert("L").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    bw = img.convert("1", dither=Image.Dither.FLOYDSTEINBERG)
    bits = (np.array(bw, dtype=np.uint8) > 0).astype(np.uint8)
    return np.packbits(bits, axis=1, bitorder="little").tobytes()

def convert_photo(src, dst):
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    with Image.open(src) as im:
        data = img_to_xbm(im)
    with open(dst, "wb") as f:
        f.write(data)

def convert_video(src, dst, fps=8, max_frames=180):
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        return False
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(src_fps / fps)))
    idx = written = 0
    with open(dst, "wb") as f:
        while cap.isOpened() and written < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                xbm = img_to_xbm(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                if len(xbm) == FRAME_BYTES:
                    f.write(xbm)
                    written += 1
            idx += 1
    cap.release()
    return written > 0

def convert_audio_pcm(src, dst):
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", src,
        "-f", "s16le", "-acodec", "pcm_s16le",
        "-ac", "2", "-ar", "44100", dst
    ]
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode == 0

def scan_folder(src_dir, rel_prefix, oled_root):
    node = {"name": os.path.basename(src_dir), "photos": [], "videos": [], "audio": [], "folders": []}
    entries = sorted(os.listdir(src_dir))
    for name in entries:
        if name.startswith("."):
            continue
        p = os.path.join(src_dir, name)
        base, ext = os.path.splitext(name)
        ext = ext.lower()
        if os.path.isdir(p):
            sub_rel = f"{rel_prefix}/{name}" if rel_prefix else name
            node["folders"].append(scan_folder(p, sub_rel, oled_root))
        elif ext in PHOTO_EXTS:
            out_rel = f"photos/{rel_prefix}/{base}.bin" if rel_prefix else f"photos/{base}.bin"
            convert_photo(p, os.path.join(oled_root, out_rel))
            node["photos"].append(f"{base}.bin")
        elif ext in VIDEO_EXTS:
            out_rel = f"videos/{rel_prefix}/{base}.bin" if rel_prefix else f"videos/{base}.bin"
            if convert_video(p, os.path.join(oled_root, out_rel)):
                node["videos"].append(f"{base}.bin")
        elif ext in AUDIO_EXTS:
            out_rel = f"audio/{rel_prefix}/{base}.pcm" if rel_prefix else f"audio/{base}.pcm"
            if convert_audio_pcm(p, os.path.join(oled_root, out_rel)):
                node["audio"].append(f"{base}.pcm")
    return node

def main():
    oled_root = "oled"
    os.makedirs("media", exist_ok=True)
    tree = scan_folder("media", "", oled_root)
    manifest = {
        "photos": tree["photos"],
        "videos": tree["videos"],
        "audio": tree["audio"],
        "folders": tree["folders"],
    }
    with open(os.path.join(oled_root, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

if __name__ == "__main__":
    main()
