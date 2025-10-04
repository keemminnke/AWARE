"""
Test script for Visual-RAG Retrieval System
시스템이 제대로 작동하는지 간단히 테스트합니다.
"""

import os
import sys
import json
import time

# Add src to path
sys.path.append("src")

from retrieval_system import RetrievalSystem
from evaluation_metrics import RetrievalEvaluator


def test_basic_functionality():
    """Test basic functionality of the retrieval system"""

    print("Testing Visual-RAG Retrieval System...")

    # Initialize system
    print("1. Initializing retrieval system...")
    retrieval_system = RetrievalSystem(
        data_path="data", device="cpu"
    )  # Use CPU for testing

    # Load data
    print("2. Loading dataset...")
    queries = retrieval_system.load_data()
    print(f"   Loaded {len(queries)} queries")

    if len(queries) == 0:
        print("   ERROR: No queries loaded!")
        return False

    # Test first query
    first_query = queries[0]
    print(f"   First query: {first_query['question'][:100]}...")
    print(f"   Number of images: {len(first_query['images'])}")

    # Initialize retrievers (CLIP only for testing)
    print("3. Initializing CLIP retriever...")
    try:
        retrieval_system.initialize_retrievers()
        print("   CLIP retriever initialized successfully!")
    except Exception as e:
        print(f"   ERROR: Failed to initialize CLIP: {e}")
        return False

    # Test text encoding
    print("4. Testing text encoding...")
    try:
        clip_retriever = retrieval_system.retrievers["CLIP"]
        text_embedding = clip_retriever.encode_text("test query")
        print(f"   Text embedding shape: {text_embedding.shape}")
    except Exception as e:
        print(f"   ERROR: Text encoding failed: {e}")
        return False

    # Test image encoding (first few images)
    print("5. Testing image encoding...")
    try:
        image_paths = list(first_query["images"].keys())[:3]  # Test first 3 images
        for i, image_path in enumerate(image_paths):
            full_path = os.path.join("data", "train", image_path)
            if os.path.exists(full_path):
                image_embedding = clip_retriever.encode_image(full_path)
                print(f"   Image {i+1} embedding shape: {image_embedding.shape}")
                break
        print("   Image encoding test completed!")
    except Exception as e:
        print(f"   ERROR: Image encoding failed: {e}")
        return False

    # Test embedding extraction for first query only
    print("6. Testing embedding extraction (first query only)...")
    try:
        # Extract embeddings for first query only
        query_embeddings = []
        query_paths = []

        for image_path, label in first_query["images"].items():
            full_path = os.path.join("data", "train", image_path)
            if os.path.exists(full_path):
                embedding = clip_retriever.encode_image(full_path)
                query_embeddings.append(embedding)
                query_paths.append(full_path)

        print(f"   Extracted {len(query_embeddings)} embeddings")

        # Test search within species
        print("7. Testing search within species...")
        retrieval_system.image_embeddings["CLIP"] = {0: np.array(query_embeddings)}
        retrieval_system.image_paths["CLIP"] = {0: query_paths}

        retrieved_paths, scores = retrieval_system.search_within_species(
            "CLIP", first_query["question"], 0, k=5
        )

        print(f"   Retrieved {len(retrieved_paths)} images")
        print(f"   Top scores: {scores[:3]}")

    except Exception as e:
        print(f"   ERROR: Embedding extraction failed: {e}")
        return False

    # Test evaluation metrics
    print("8. Testing evaluation metrics...")
    try:
        evaluator = RetrievalEvaluator()

        # Get relevant items (label=1)
        relevant_items = []
        for image_path, label in first_query["images"].items():
            if label == 1:
                full_path = os.path.join("data", "train", image_path)
                if full_path in query_paths:
                    relevant_items.append(full_path)

        print(f"   Found {len(relevant_items)} relevant items")

        # Test metrics
        recall_5 = evaluator.recall_at_k(retrieved_paths, relevant_items, 5)
        ndcg_5 = evaluator.ndcg_at_k(retrieved_paths, relevant_items, 5)
        hit_5 = evaluator.hit_at_k(retrieved_paths, relevant_items, 5)

        print(f"   Recall@5: {recall_5:.4f}")
        print(f"   NDCG@5: {ndcg_5:.4f}")
        print(f"   Hit@5: {hit_5:.4f}")

    except Exception as e:
        print(f"   ERROR: Evaluation metrics failed: {e}")
        return False

    print("\n✅ All tests passed! The retrieval system is working correctly.")
    return True


def test_data_structure():
    """Test data structure and loading"""

    print("Testing data structure...")

    # Check if data files exist
    required_files = ["data/v2_anno.jsonl", "data/train"]

    for file_path in required_files:
        if not os.path.exists(file_path):
            print(f"   ERROR: Required file/directory not found: {file_path}")
            return False
        else:
            print(f"   ✓ Found: {file_path}")

    # Check data content
    try:
        with open("data/v2_anno.jsonl", "r") as f:
            lines = f.readlines()
            print(f"   ✓ Found {len(lines)} queries in v2_anno.jsonl")

            # Check first query structure
            import json

            first_query = json.loads(lines[0])
            required_keys = ["images", "question", "answer"]
            for key in required_keys:
                if key not in first_query:
                    print(f"   ERROR: Missing key '{key}' in query data")
                    return False
            print(f"   ✓ Query structure is correct")

    except Exception as e:
        print(f"   ERROR: Failed to read data: {e}")
        return False

    # Check train directory
    train_files = []
    for root, dirs, files in os.walk("data/train"):
        train_files.extend([os.path.join(root, f) for f in files if f.endswith(".jpg")])
        if len(train_files) > 100:  # Don't count all files
            break

    print(f"   ✓ Found {len(train_files)} image files (showing first 100)")

    return True


if __name__ == "__main__":
    import numpy as np

    print("=" * 60)
    print("Visual-RAG Retrieval System Test")
    print("=" * 60)

    # Test 1: Data structure
    print("\nTest 1: Data Structure")
    print("-" * 30)
    if not test_data_structure():
        print("❌ Data structure test failed!")
        sys.exit(1)

    # Test 2: Basic functionality
    print("\nTest 2: Basic Functionality")
    print("-" * 30)
    if not test_basic_functionality():
        print("❌ Basic functionality test failed!")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("🎉 All tests passed! The system is ready for evaluation.")
    print("=" * 60)
