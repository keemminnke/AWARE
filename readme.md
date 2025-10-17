## T2IR + Dynamic Retrieval
SKKU DataScienceComputing 

### Install 
python 3.10.12
```
$ conda activate <venv>
$ pip install requirements.txt
```
#### torch error
requirements로 설치 안될 경우, cuda 버전 확인하고 다운받기
```
$ pip install --upgrade torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
$ pip install --upgrade transformers
```

### Download Dataset & Build Embedding
Using Dataset : MSCOCO 2017 train, Flickr30k
```
$ chmod +x ./dataset.bash
$ ./dataset.bash <download_path> <venv_path>
```
`<download_path>`: 데이터셋 저장 경로 "./data"로 통일 <br>
`<venv_path>`: 가상환경 경로

#### Examples
```
$ ./dataset.bash ./data /home/work/Storage_yjl/DRAG/drag
``` 

#### Output
```
data/
├── flickr/
│   ├── flickr30k_images/
│   └── results.csv
├── mscoco/
│   ├── annotations/
│   ├── train2017/ 
└── anno.json
└── clip_faiss_index.bin
└── clip_global_image_embeddings.npy
└── clip_global_image_paths.json
```
#### Annotation Format
`data/anno.json` 구조
```
[
  {
    "img_id": 0,
    "img_path": "data/mscoco/train2017/000000391895.jpg",
    "captions": [
      "A man with a red helmet on a small moped on a dirt road. ",
      "Man riding a motor bike on a dirt road on the countryside.",
      "A man riding on the back of a motorcycle.",
      "A dirt path with a young person on a motor bike rests to the foreground of a verdant area with a bridge and a background of cloud-wreathed mountains. ",
      "A man in a red shirt and a red hat is on a motorcycle on a hill side."
    ],
    "dataset": "mscoco"
  }
  , ...
] 
```

### Inference
- 동적 구현 필요
``` 
$ python main.py
```

### Evaluation
- 동적 구현 필요
``` 
$ python src/eval.py
```
#### Output
- `result/retrieval_results_CLIP.json`에 평가 결과 저장. (k = 1, 5, 10, 20, 30)
    - `recall@k` : Recall at top-k 
    - `ndcg@k` : Normalized Discounted Cumulative Gain at top-k
    - `hit@k` : Hit rate at top-k
    - `hit_count@k` : Number of hits at top-k 

### Directory tree
```
ROOT
├── data/  
│   ├── flickr/
│   │   ├── flickr30k_images/
│   │   └── results.csv
│   ├── mscoco/
│   │   ├── annotations/
│   │   ├── train2017/ 
│   └── anno.json
│   └── clip_faiss_index.bin
│   └── clip_global_image_embeddings.npy
│   └── clip_global_image_paths.json
│── src/
│   ├── dataset.py   
│   ├── dynamic.py      
│   ├── embedding.py    
│   ├── eval.py         
│   ├── metrics.py      
│   └── retrieval.py    
├── .gitignore
├── main.py
├── dataset.bash
├── readme.md
└── requirements.txt
```