"""
Generate BLIP embeddings for all images in anno.json
"""

import os
import json
import numpy as np
import faiss
import torch
from tqdm import tqdm
from PIL import Image
from transformers import BlipProcessor, BlipForImageTextRetrieval

# Settings
MODEL_NAME = "Salesforce/blip-itm-base-coco"
DATA_DIR = "data"
OUTPUT_DIR = "data"
BATCH_SIZE = 32

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load BLIP model
print(f"Loading BLIP model: {MODEL_NAME}")
processor = BlipProcessor.from_pretrained(MODEL_NAME)
model = BlipForImageTextRetrieval.from_pretrained(MODEL_NAME).to(device)
model.eval()
model.half()

for p in model.parameters():
    p.requires_grad = False

print("Model loaded successfully!")

# Load anno.json to get all image paths
print("Loading anno.json...")
with open(os.path.join(DATA_DIR, "anno.json"), "r") as f:
    anno_data = json.load(f)

# Get unique image paths (preserve order for consistency)
seen = set()
image_paths = []
for entry in anno_data:
    img_path = entry.get("img_path")
    if img_path and img_path not in seen:
        image_paths.append(img_path)
        seen.add(img_path)

print(f"Found {len(image_paths)} unique images")

# Count Flickr vs MSCOCO
flickr_count = sum(1 for p in image_paths if 'flickr' in p.lower())
mscoco_count = sum(1 for p in image_paths if 'coco' in p.lower())
print(f"  - Flickr: {flickr_count} images")
print(f"  - MSCOCO: {mscoco_count} images")

# Generate embeddings
print(f"\nGenerating BLIP embeddings (batch_size={BATCH_SIZE})...")
all_embeddings = []

@torch.no_grad()
def encode_images_batch(image_paths_batch):
    """Encode a batch of images to BLIP embeddings"""
    images = []
    valid_indices = []

    for idx, img_path in enumerate(image_paths_batch):
        try:
            img = Image.open(img_path).convert("RGB")
            images.append(img)
            valid_indices.append(idx)
        except Exception as e:
            print(f"\n  Warning: Failed to load {img_path}: {e}")
            # Use a blank image as fallback
            images.append(Image.new("RGB", (224, 224), (0, 0, 0)))
            valid_indices.append(idx)

    if not images:
        return np.zeros((len(image_paths_batch), 256), dtype=np.float32)

    # Process images
    inputs = processor(images=images, return_tensors="pt", padding=True).to(device)
    inputs = {k: v.half() if v.dtype == torch.float32 else v for k, v in inputs.items()}

    # Get image features
    image_outputs = model.vision_model(pixel_values=inputs['pixel_values'])
    image_embeds = image_outputs.last_hidden_state[:, 0, :]  # [CLS] token

    # Optional: project through image projection layer if exists
    if hasattr(model, 'vision_proj'):
        image_embeds = model.vision_proj(image_embeds)

    # Normalize for cosine similarity
    image_embeds = torch.nn.functional.normalize(image_embeds, dim=-1)

    return image_embeds.cpu().numpy().astype(np.float32)

# Process in batches with progress bar
for i in tqdm(range(0, len(image_paths), BATCH_SIZE), desc="Encoding images"):
    batch_paths = image_paths[i:i + BATCH_SIZE]
    batch_embeds = encode_images_batch(batch_paths)
    all_embeddings.append(batch_embeds)

embeddings = np.vstack(all_embeddings)
print(f"\nGenerated embeddings shape: {embeddings.shape}")

# Verify Flickr embeddings are unique
flickr_indices = [i for i, p in enumerate(image_paths) if 'flickr' in p.lower()]
if flickr_indices:
    flickr_embeddings = embeddings[flickr_indices]
    unique_flickr = np.unique(flickr_embeddings, axis=0)
    print(f"Flickr unique embeddings: {len(unique_flickr)} / {len(flickr_indices)}")
    if len(unique_flickr) < len(flickr_indices) * 0.9:
        print("  ⚠️  Warning: Many Flickr embeddings are identical!")
    else:
        print("  ✓ Flickr embeddings look good!")

# Save embeddings and paths
embeddings_file = os.path.join(OUTPUT_DIR, "blip_global_image_embeddings.npy")
paths_file = os.path.join(OUTPUT_DIR, "blip_global_image_paths.json")

print(f"\nSaving to {embeddings_file}...")
np.save(embeddings_file, embeddings)

print(f"Saving to {paths_file}...")
with open(paths_file, "w") as f:
    json.dump(image_paths, f)

# Build FAISS index
print("\nBuilding FAISS index...")
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)  # Inner product (cosine similarity)
faiss.normalize_L2(embeddings)  # Normalize for cosine similarity
index.add(embeddings)

index_file = os.path.join(OUTPUT_DIR, "blip_faiss_index.bin")
print(f"Saving FAISS index to {index_file}...")
faiss.write_index(index, index_file)

print("\n" + "="*50)
print("✓ BLIP embedding generation completed!")
print(f"  - Embeddings: {embeddings_file}")
print(f"  - Paths: {paths_file}")
print(f"  - FAISS index: {index_file}")
print(f"  - Total images: {len(image_paths)}")
print("="*50)
