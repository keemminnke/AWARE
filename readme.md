## T2IR+Dynamic Retrieval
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

### Directory tree
```
├── 📁 data/ 
├── 📁 src/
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

