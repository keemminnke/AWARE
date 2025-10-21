## T2IR
SKKU DataScienceComputing 

### Install 
python 3.10.12
```
$ conda activate <venv> 
$ pip install requirements.txt

or
$ source /home/work/Storage_yjl/MDRAG/t2ir/bin/activate
```

#### install torch 
```
$ pip install --upgrade torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
$ pip install --upgrade transformers
```
#### install clip 
```
pip install git+https://github.com/openai/CLIP.git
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
``` 
$ python main.py
```
#### Output
``` 
Caption: A man with a red helmet on a small moped on a dirt road. 
Retrieved 5 images
1. data/mscoco/train2017/000000562704.jpg (score: 0.2901)
2. data/mscoco/train2017/000000137281.jpg (score: 0.2889)
3. data/mscoco/train2017/000000195267.jpg (score: 0.2887)
4. data/mscoco/train2017/000000237568.jpg (score: 0.2830)
5. data/mscoco/train2017/000000293505.jpg (score: 0.2722)
``` 

### Evaluation 
evaluate mscoco dataset
``` 
$ python src/eval.py --dataset mscoco --n_sample 10 --use_gpu_faiss
```

evaluate flickr dataset
``` 
$ python src/eval.py --dataset flickr --n_sample 10 --use_gpu_faiss
```
#### Output
- `result/retrieval_results_CLIP_{dataset}.json`에 평가 결과 저장. (k = 1, 5, 10, 20, 30)
    - `recall@k` : Recall at top-k 
    - `ndcg@k` : Normalized Discounted Cumulative Gain at top-k
    - `hit@k` : Hit rate at top-k
    - `hit_count@k` : Number of hits at top-k 
``` 
=== Evaluated mscoco 5 dataset ===
+-----------+-------+---------+---------+---------+---------+
| Metric    |    @1 |      @5 |     @10 |     @20 |     @30 |
+===========+=======+=========+=========+=========+=========+
| recall    | 32    | 40      | 60      | 72      | 72      |
+-----------+-------+---------+---------+---------+---------+
| ndcg      | 32    | 36.0711 | 42.4853 | 45.6109 | 45.6109 |
+-----------+-------+---------+---------+---------+---------+
| hit       | 32    | 40      | 60      | 72      | 72      |
+-----------+-------+---------+---------+---------+---------+
| hit_count |  0.32 |  0.4    |  0.6    |  0.72   |  0.72   |
+-----------+-------+---------+---------+---------+---------+
[Eval Table] Saved to retrieval_results_CLIP_mscoco.json
```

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
│   │   └── val2017/
│   └── anno.json
├── src/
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