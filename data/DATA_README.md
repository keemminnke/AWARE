## Visual-RAG Benchmark Dataset
Visual-RAG Benchmark Dataset 밑의 코드를 사용해 생성하면 됩니다.
MDRAG/data 경로에서 실행하도록 하세요
<br><br>

### Google Drive
tar 파일 받아서 train/에 풀면 됩니다.<br>
https://drive.google.com/drive/folders/1qox0PnnibMb4mV7agY_l32KmbZGxHlqR?usp=sharing
<br><br>

### 📂디렉토리 구조
```plaintext
project-root/
└── data/
    ├── train/                  # 사용하는 이미지 저장 폴더
    ├── files_to_extract_train.txt  # 사용하는 이미지 ID
    ├── train.tar.gz
    ├── train.json.tar.gz
    └── DATA_README.md          # 데이터 설명 파일
```
<br>

### 🚀 설치 및 실행 방법
만약, 이후에 다시 unzip해야하면 밑의 코드 필요

```bash
# 필요한 library 설치 (Ubuntu)
sudo apt update && sudo apt install -y awscli aria2 pigz pv jq python3 python3-venv

```
```bash
# 'MDRAG/data' root에서 실행
export DATA_DIR="$(pwd)"          # = MDRAG/data
export TAR_PATH="$DATA_DIR/train.tar.gz"
export TRAIN_JSON_TAR="$DATA_DIR/train.json.tar.gz"
export TRAIN_DIR="$DATA_DIR/train"

mkdir -p "$TRAIN_DIR"
```
```bash
# tar.gz 다운로드
aria2c -x16 -s16 -k1M -c \
  https://ml-inat-competition-datasets.s3.amazonaws.com/2021/train.tar.gz \
  https://ml-inat-competition-datasets.s3.amazonaws.com/2021/train.json.tar.gz

# 무결성 확인
echo "e0526d53c7f7b2e3167b2b43bb2690ed  train.tar.gz"      | md5sum -c -
echo "38a7bb733f7a09214d44293460ec0021  train.json.tar.gz" | md5sum -c -

# (선택) 메타 JSON만 추출 — 전체 이미지 추출은 하지 않습니다.
tar -xzf "$TRAIN_JSON_TAR" train.json

pv -s "$(stat -c %s "$TAR_PATH")" "$TAR_PATH" \
| pigz -dc \
| tar -C "$TRAIN_DIR" \
      -xvT "$DATA_DIR/files_to_extract_train.txt" \
      --overwrite --strip-components=1 -f -
```

```bash
# 확인했을때 98345개면 완료
find "$INAT_DIR/train" -type f -iname '*.jpg' | wc -l
```
