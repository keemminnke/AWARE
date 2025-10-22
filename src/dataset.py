"""Download dataset"""

import os
import json
import shutil
import argparse
import pandas as pd
import kagglehub
from kagglehub import KaggleDatasetAdapter
from datasets import load_dataset


class DatasetDownloader:
    """Download Kaggle dataset and organize folders"""

    def __init__(self, kaggle_path: str, download_path: str):
        self.kaggle_path = kaggle_path
        self.download_path = download_path

    def download(self):
        tmp_dir = kagglehub.dataset_download(self.kaggle_path, force_download=True)
        print(f"Downloaded dataset to temporary directory: {tmp_dir}")
        os.makedirs(self.download_path, exist_ok=True)

        for item in os.listdir(tmp_dir):
            src_path = os.path.join(tmp_dir, item)
            dst_path = os.path.join(self.download_path, item)
            shutil.move(src_path, dst_path)

        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(f"Moved dataset to: {self.download_path}")


class MSCOCOLoader:
    """Loading MSCOCO Dataset using Karpathy splits (Image&Caption)"""

    def __init__(self, data_dir="data/mscoco2014"):
        self.data_dir = data_dir

    def load(self):
        print("Loading Karpathy splits from Kaggle...")
        
        # Load karpathy-splits dataset_coco.json
        df = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            "shtvkumar/karpathy-splits",
            "dataset_coco.json",
        )
        
        print(f"Loaded {len(df)} records from Karpathy splits")
        print(f"Columns: {df.columns.tolist()}")
        
        image_entries = []
        img_id = 0
        
        # Karpathy splits format: each row is one image with 'images' dict
        for idx, row in df.iterrows():
            if 'images' in df.columns:
                # Get image info from current row
                img_info = row['images']
                
                # Get image metadata
                cocoid = img_info.get('cocoid') or img_info.get('imgid') or img_info.get('id')
                split = img_info.get('split', 'train')
                filename = img_info.get('filename', '')
                filepath = img_info.get('filepath', '')
                
                # Determine folder (train2014 or val2014)
                if 'train' in filepath.lower():
                    folder = 'train2014'
                elif 'val' in filepath.lower():
                    folder = 'val2014'
                else:
                    folder = 'train2014'  # default
                
                img_path = os.path.join(self.data_dir, folder, filename)
                
                # Extract captions
                captions = [sent['raw'] for sent in img_info.get('sentences', [])]
                
                if captions:
                    image_entries.append({
                        "img_id": img_id,
                        "img_path": img_path,
                        "captions": captions,
                        "dataset": "mscoco2014_karpathy",
                        "split": split,
                        "original_id": cocoid
                    })
                    img_id += 1
        
        # Print split statistics
        splits = {}
        for entry in image_entries:
            s = entry.get('split', 'unknown')
            splits[s] = splits.get(s, 0) + 1
        
        print(f"Loaded {len(image_entries)} MSCOCO images")
        print("Split distribution:")
        for s, count in sorted(splits.items()):
            print(f"  {s}: {count}")
        
        return image_entries


class FlickrLoader:
    """Loading Flickr Dataset using HuggingFace datasets"""

    def __init__(self, data_dir="data/flickr30k", start_idx=0):
        self.data_dir = data_dir
        self.start_idx = start_idx

    def load(self):
        print("Loading Flickr dataset from HuggingFace...")
        
        # Load Flickr 1k test split from HuggingFace
        ds = load_dataset("nlphuji/flickr_1k_test_image_text_retrieval")
        
        print(f"Loaded dataset with splits: {list(ds.keys())}")
        
        # Use test split
        test_split = ds['test']
        
        print(f"Test split size: {len(test_split)}")
        
        image_entries = []
        
        for idx, example in enumerate(test_split):
            # Extract image and captions
            image = example.get('image')  # PIL Image
            captions = example.get('caption', [])
            
            # If captions is a single string, convert to list
            if isinstance(captions, str):
                captions = [captions]
            
            # Save image to disk if not already saved
            img_filename = f"flickr_{idx:05d}.jpg"
            img_path = os.path.join(self.data_dir, img_filename)
            
            # Create directory if needed
            os.makedirs(self.data_dir, exist_ok=True)
            
            # Save image
            if image is not None and not os.path.exists(img_path):
                image.save(img_path)
            
            if captions:
                image_entries.append({
                    "img_id": idx + self.start_idx,
                    "img_path": img_path,
                    "captions": captions,
                    "dataset": "flickr_1k_test",
                })

        print(f"Loaded {len(image_entries)} Flickr images")
        return image_entries


class DatasetBuilder:
    """Merge two Dataset and Save as JSON"""

    def __init__(
        self,
        mscoco_loader: MSCOCOLoader,
        flickr_loader: FlickrLoader,
        output_path="data/anno.json",
    ):
        self.mscoco_loader = mscoco_loader
        self.flickr_loader = flickr_loader
        self.output_path = output_path

    def build(self):
        mscoco_entries = self.mscoco_loader.load()
        self.flickr_loader.start_idx = len(mscoco_entries)
        flickr_entries = self.flickr_loader.load()
        all_entries = mscoco_entries + flickr_entries

        with open(self.output_path, "w") as f:
            json.dump(all_entries, f, ensure_ascii=False, indent=2)

        print(f"Saved merged dataset to {self.output_path}")
        return self.output_path


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task", type=str, default="merge", choices=["download", "merge"]
    )
    parser.add_argument("--mscoco_path", type=str, default="data/mscoco2014")
    parser.add_argument("--flickr_path", type=str, default="data/flickr_1k")
    parser.add_argument("--output_path", type=str, default="data/anno.json")

    parser.add_argument(
        "--kaggle_path", type=str, default="adityajn105/flickr30k"
    )
    parser.add_argument("--download_path", type=str, default="data/flickr30k")
    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()

    if args.task == "download":
        downloader = DatasetDownloader(
            kaggle_path=args.kaggle_path, download_path=args.download_path
        )
        downloader.download()

    else:
        mscoco_loader = MSCOCOLoader(data_dir=args.mscoco_path)
        flickr_loader = FlickrLoader(data_dir=args.flickr_path)

        builder = DatasetBuilder(
            mscoco_loader, flickr_loader, output_path=args.output_path
        )
        builder.build()
