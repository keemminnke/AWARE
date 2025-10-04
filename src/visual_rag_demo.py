#!/usr/bin/env python
"""
Visual-RAG 데모 스크립트
논문의 핵심 기능을 시연하는 간단한 데모
"""
import os
import sys
import logging
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src import (
    setup_logging,
    create_sample_data,
    load_visual_rag_data,
    CLIPEmbeddingSystem,
    build_visual_rag_index,
    load_visual_rag_retriever,
    MLLMFactory,
    VisualRAGSystem,
    VisualRAGEvaluator
)

def create_demo_data():
    """데모용 샘플 데이터 생성"""
    print("데모용 샘플 데이터 생성 중...")
    
    # 샘플 데이터 생성
    sample_data = []
    
    # 다양한 종의 샘플 쿼리 생성
    species_data = [
        {
            "species": "Cardinal",
            "questions": [
                "Does this bird have a red crest?",
                "Is the cardinal's beak orange?",
                "Does this bird show bright red plumage?"
            ],
            "answers": ["yes", "red crest present", "bright red plumage visible"]
        },
        {
            "species": "Blue_Jay", 
            "questions": [
                "Does this bird have blue feathers?",
                "Is there a crest on the head?",
                "Does this bird show white markings?"
            ],
            "answers": ["yes", "blue feathers present", "white markings visible"]
        },
        {
            "species": "Robin",
            "questions": [
                "Does this bird have an orange breast?",
                "Is the robin's belly white?",
                "Does this bird show a red breast?"
            ],
            "answers": ["yes", "orange breast present", "red breast visible"]
        }
    ]
    
    for i, species_info in enumerate(species_data):
        for j, question in enumerate(species_info["questions"]):
            sample = {
                "id": f"demo_{i}_{j}",
                "question": question,
                "answers": species_info["answers"],
                "species": species_info["species"],
                "images": [
                    {
                        "path": f"demo_images/{species_info['species']}/clue_{j}.jpg",
                        "label": 1
                    },
                    {
                        "path": f"demo_images/{species_info['species']}/non_clue_{j}.jpg",
                        "label": 0
                    }
                ]
            }
            sample_data.append(sample)
    
    # JSONL 파일로 저장
    import json
    os.makedirs("demo_data", exist_ok=True)
    with open("demo_data/demo_visual_rag.jsonl", 'w', encoding='utf-8') as f:
        for sample in sample_data:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    
    print(f"데모 데이터 생성 완료: demo_data/demo_visual_rag.jsonl ({len(sample_data)}개 샘플)")
    return "demo_data/demo_visual_rag.jsonl"

def demo_embedding_system():
    """임베딩 시스템 데모"""
    print("\n" + "="*50)
    print("임베딩 시스템 데모")
    print("="*50)
    
    # CLIP 임베딩 시스템 생성
    print("CLIP 모델 로딩 중...")
    embedding_system = CLIPEmbeddingSystem(
        model_name="openai/clip-vit-large-patch14-336",
        device="auto"
    )
    
    # 텍스트 임베딩 테스트
    test_texts = [
        "a red bird with a crest",
        "a blue bird with white markings", 
        "a bird with orange breast"
    ]
    
    print("텍스트 임베딩 생성 중...")
    text_embeddings = embedding_system.encode_text(test_texts)
    print(f"텍스트 임베딩 형태: {text_embeddings.shape}")
    
    # 유사도 계산
    print("텍스트 간 유사도 계산...")
    for i, text1 in enumerate(test_texts):
        for j, text2 in enumerate(test_texts):
            if i != j:
                similarity = embedding_system.compute_similarity(
                    text_embeddings[i:i+1], 
                    text_embeddings[j:j+1]
                )[0]
                print(f"'{text1}' vs '{text2}': {similarity:.3f}")
    
    return embedding_system

def demo_mllm_system():
    """MLLM 시스템 데모"""
    print("\n" + "="*50)
    print("MLLM 시스템 데모")
    print("="*50)
    
    # MLLM 생성
    print("MLLM 모델 로딩 중...")
    mllm = MLLMFactory.create_mllm("Qwen/Qwen2-VL-2B-Instruct")
    
    # 프롬프트 포맷팅 테스트
    test_question = "What color is this bird?"
    test_images = ["demo_image1.jpg", "demo_image2.jpg"]
    
    prompt = mllm.format_prompt(test_question, test_images)
    print(f"생성된 프롬프트:\n{prompt}")
    
    return mllm

def demo_retrieval_system(embedding_system):
    """검색 시스템 데모"""
    print("\n" + "="*50)
    print("검색 시스템 데모")
    print("="*50)
    
    # 더미 이미지 경로 생성 (실제로는 존재하지 않음)
    dummy_image_paths = [
        "demo_images/Cardinal/clue_0.jpg",
        "demo_images/Cardinal/non_clue_0.jpg", 
        "demo_images/Blue_Jay/clue_0.jpg",
        "demo_images/Blue_Jay/non_clue_0.jpg",
        "demo_images/Robin/clue_0.jpg",
        "demo_images/Robin/non_clue_0.jpg"
    ]
    
    # 더미 종 정보
    species_info = [
        {"species": "Cardinal", "label": 1},
        {"species": "Cardinal", "label": 0},
        {"species": "Blue_Jay", "label": 1}, 
        {"species": "Blue_Jay", "label": 0},
        {"species": "Robin", "label": 1},
        {"species": "Robin", "label": 0}
    ]
    
    print("더미 인덱스 구축 중...")
    # 실제로는 더미 이미지이므로 임베딩 생성은 건너뛰고 메타데이터만 생성
    print("인덱스 구축 완료 (더미 데이터)")
    
    return None  # 실제 검색기는 이미지가 필요하므로 None 반환

def demo_evaluation_system():
    """평가 시스템 데모"""
    print("\n" + "="*50)
    print("평가 시스템 데모")
    print("="*50)
    
    # 검색 메트릭 테스트
    from src.evaluation_system import RetrievalMetrics
    
    retrieval_metrics = RetrievalMetrics()
    
    # 더미 검색 결과
    relevant_indices = [0, 2, 4]  # 관련 이미지 인덱스
    retrieved_indices = [0, 1, 2, 3, 4, 5]  # 검색된 이미지 인덱스
    
    print("검색 메트릭 계산:")
    for k in [1, 3, 5]:
        recall = retrieval_metrics.recall_at_k(relevant_indices, retrieved_indices, k)
        precision = retrieval_metrics.precision_at_k(relevant_indices, retrieved_indices, k)
        hit = retrieval_metrics.hit_at_k(relevant_indices, retrieved_indices, k)
        ndcg = retrieval_metrics.ndcg_at_k(relevant_indices, retrieved_indices, k)
        
        print(f"  k={k}: Recall={recall:.3f}, Precision={precision:.3f}, Hit={hit:.3f}, NDCG={ndcg:.3f}")
    
    # gCUE 메트릭 테스트
    from src.evaluation_system import GCUEMetrics
    
    print("\ngCUE 메트릭 계산:")
    a_k = 0.8  # 1-in-k 정확도
    a_gt = 0.9  # GT clue 정확도
    a_z = 0.3  # Zero-shot 정확도
    a_nc = 0.2  # Non-clue 정확도
    
    gcue = GCUEMetrics.calculate_gcue(a_k, a_gt, a_z, a_nc, lambda_=0.5)
    robustness = GCUEMetrics.calculate_robustness(a_k, a_gt, a_z, a_nc)
    
    print(f"  gCUE: {gcue:.3f}")
    print(f"  Robustness: {robustness:.3f}")

def demo_full_pipeline():
    """전체 파이프라인 데모"""
    print("\n" + "="*50)
    print("전체 파이프라인 데모")
    print("="*50)
    
    # 1. 데이터 생성
    jsonl_path = create_demo_data()
    
    # 2. 데이터 로더 생성
    print("데이터 로더 생성 중...")
    data_loader = load_visual_rag_data(jsonl_path)
    
    # 3. 임베딩 시스템 생성
    embedding_system = demo_embedding_system()
    
    # 4. MLLM 시스템 생성
    mllm = demo_mllm_system()
    
    # 5. 평가 시스템 데모
    demo_evaluation_system()
    
    print("\n전체 파이프라인 데모 완료!")
    print("실제 이미지가 있다면 다음 명령으로 전체 실험을 실행할 수 있습니다:")
    print(f"python main.py --jsonl {jsonl_path} --full --num-queries 10")

def main():
    """메인 함수"""
    print("Visual-RAG 데모 시작")
    print("이 데모는 논문의 핵심 기능을 시연합니다.")
    
    # 로깅 설정
    setup_logging("INFO")
    
    try:
        demo_full_pipeline()
    except Exception as e:
        print(f"데모 실행 중 오류 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
