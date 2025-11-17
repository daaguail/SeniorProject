from PIL import Image, ImageOps
import os
from tqdm import tqdm

def normalize_and_resize(src_dir, dest_dir, img_size=(224, 224)):
    os.makedirs(dest_dir, exist_ok=True)
    print("🎨 Normalizing + resizing all images (deep scan)...")

    for cls in os.listdir(src_dir):
        src_cls = os.path.join(src_dir, cls)
        dst_cls = os.path.join(dest_dir, cls)
        os.makedirs(dst_cls, exist_ok=True)

        for root, _, files in os.walk(src_cls):
            for file in tqdm(files, desc=f"Normalizing {cls}"):
                if not file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                src_path = os.path.join(root, file)
                dst_path = os.path.join(dst_cls, file)
                try:
                    img = Image.open(src_path)
                    img = ImageOps.exif_transpose(img)
                    img = img.convert("RGB").resize(img_size)
                    img.save(dst_path)
                except Exception as e:
                    print(f"⚠️ Skipped {src_path}: {e}")
                    continue
    print("✅ Normalization + resizing complete!")
