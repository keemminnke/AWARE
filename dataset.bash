#!/bin/bash
set -e  
 
if [ -z "$1" ] || [ -z "$2" ]; then
  echo "Usage: $0 <download_path> <venv_path>"
  exit 1
fi

download_path="$1" 
python_path="$2" 

mkdir -p "$download_path/flickr"
mkdir -p "$download_path/mscoco"

echo "=== 1. MSCOCO Dataset Download & Unzip ==="
coco_zips=("train2017.zip"). # ("train2017.zip" "val2017.zip")
coco_files=()

for file in "${coco_zips[@]}"; do
    coco_files+=("${file%.zip}")
done 

anno_file="annotations_trainval2017.zip"

for file in "${coco_zips[@]}"; do
    dest="$download_path/mscoco/$file"
    folder_name="${file%.zip}"   

    if [ ! -f "$dest" ] || [ ! -d "$download_path/mscoco/$folder_name" ]; then
        echo "Downloading $file..."
        wget "http://images.cocodataset.org/zips/$file" -O "$dest"
    else
        echo "$file already exists, skip download"
    fi

    if [ ! -d "$download_path/mscoco/$folder_name" ]; then
        echo "Unzipping $file..."
        unzip "$dest" -d "$download_path/mscoco/"
    else
        echo "$folder_name folder already exists, skip unzip"
    fi
done

anno_dest="$download_path/mscoco/$anno_file"
if [ ! -f "$anno_dest" ]; then
    wget "http://images.cocodataset.org/annotations/$anno_file" -O "$anno_dest"
else
    echo "$anno_file already exists, skip download"
fi
unzip -n "$anno_dest" -d "$download_path/mscoco/"

echo "=== 2. Flickr Dataset Download ===" 
if [ ! -f "$download_path/flickr/results.csv" ]; then
    "$python_path" src/dataset.py \
        --task "download" \
        --kaggle_path "hsankesara/flickr-image-dataset" \
        --download_path "$download_path/flickr"
else
    echo "Flickr dataset already exists, skip download"
fi
 
nested_folder="$download_path/flickr/flickr30k_images/flickr30k_images"
parent_folder="$download_path/flickr/flickr30k_images"

if [ -d "$nested_folder" ]; then
    mv "$nested_folder"/* "$parent_folder/"
    rm -rf "$nested_folder"
    echo "Flattened nested flickr30k_images folder."
fi

echo "=== 3. Merge Annotation ==="
"$python_path" src/dataset.py \
    --task "merge" \
    --coco_files "${coco_files[@]}" \
    --output_path "$download_path/anno.json"

echo "=== 4. Build Embedding ==="
"$python_path" src/embedding.py \
    --data_path "$download_path" \
    --output_dir "$download_path"
