import os, hashlib
from PIL import Image
from tqdm import tqdm

def hash_image(image_path):
    with open(image_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def clean_dataset(src_dir, dest_dir, classes):
    os.makedirs(dest_dir, exist_ok=True)
    seen_hashes = set()
    print("🧹 Cleaning dataset (deep scan for all images)...")

    for cls in classes:
        src_cls = os.path.join(src_dir, cls)
        dst_cls = os.path.join(dest_dir, cls)
        os.makedirs(dst_cls, exist_ok=True)

        for root, _, files in os.walk(src_cls):
            for file in tqdm(files, desc=f"Scanning {cls}"):
                if not file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                src_path = os.path.join(root, file)
                try:
                    img = Image.open(src_path)
                    img.verify()
                    img = Image.open(src_path).convert("RGB")
                    img_hash = hash_image(src_path)
                    if img_hash not in seen_hashes:
                        seen_hashes.add(img_hash)
                        dst_path = os.path.join(dst_cls, file)
                        img.save(dst_path)
                except:
                    continue
    print("✅ Deep dataset cleaning done!")
