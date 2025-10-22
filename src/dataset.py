"""Download dataset"""

import os
import json
import shutil
import argparse
import pandas as pd
import kagglehub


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
    """Loading MSCOCO Dataset (Image&Caption)"""

    def __init__(self, data_dir="data/mscoco2014", coco_files=None):
        self.data_dir = data_dir
        if coco_files is None:
            coco_files = ["train2014", "val2014", "test2014"]
        self.coco_files = coco_files

    def load(self):
        image_entries = []
        json_files = []
        img_id = 0

        for f in os.listdir(os.path.join(self.data_dir, "annotations")):
            for version in self.coco_files:
                if f.startswith(f"captions_{version}") and f.endswith(".json"):
                    json_files.append(f)

        for file in json_files:
            file_path = os.path.join(self.data_dir, "annotations", file)
            folder_name = os.path.splitext(file)[0].split("_")[1]

            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            ann_dict = {}
            for ann in data.get("annotations", []):
                ann_dict.setdefault(ann["image_id"], []).append(ann["caption"])

            for img_info in data.get("images", []):
                _id = img_info["id"]
                img_path = os.path.join(
                    self.data_dir, folder_name, img_info["file_name"]
                )

                captions = ann_dict.get(_id, [])
                if not captions:
                    continue

                image_entries.append(
                    {
                        "img_id": img_id,
                        "img_path": img_path,
                        "captions": captions,
                        "dataset": "mscoco2014",
                    }
                )
                img_id += 1

        print(f"Loaded {len(image_entries)} MSCOCO images")
        return image_entries


class FlickrLoader:
    """Loading Flickr30K Dataset (Image&Caption)"""

    def __init__(self, data_dir="data/flickr30k", start_idx=0):
        self.data_dir = data_dir
        self.start_idx = start_idx

    def load(self):
        csv_path = os.path.join(self.data_dir, "captions.txt")
        df = pd.read_csv(
            csv_path,
            delimiter=",",
            header=0,
            names=None,
        )
        # Rename columns for consistency
        df.columns = ["image_name", "caption"]
        grouped = df.groupby("image_name")["caption"].apply(list).reset_index()

        image_entries = []
        for idx, row in grouped.iterrows():
            img_path = os.path.join(
                self.data_dir, "Images", row["image_name"]
            )
            image_entries.append(
                {
                    "img_id": idx + self.start_idx,
                    "img_path": img_path,
                    "captions": row["caption"],
                    "dataset": "flickr30k",
                }
            )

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
        "--task", type=str, default="download", choices=["download", "merge"]
    )
    parser.add_argument("--mscoco_path", type=str, default="data/mscoco2014")
    parser.add_argument(
        "--coco_files",
        type=str,
        nargs="+",
        default=["train2014", "val2014", "test2014"],
        choices=["train2014", "val2014", "test2014", "train2017", "val2017"],
    )
    parser.add_argument("--flickr_path", type=str, default="data/flickr30k")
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
        mscoco_loader = MSCOCOLoader(
            data_dir=args.mscoco_path, coco_files=args.coco_files
        )
        flickr_loader = FlickrLoader(data_dir=args.flickr_path)

        builder = DatasetBuilder(
            mscoco_loader, flickr_loader, output_path=args.output_path
        )
        builder.build()
