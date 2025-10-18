"""Dynamic T2IR inference code"""

from src.retrieval import RetrievalSystem


def initialize(retrieval_name: str, output_path: str):
    retrieval_system = RetrievalSystem(
                                        device="cuda",
                                        use_gpu_faiss=args.use_gpu_faiss
                                        )

    queries = retrieval_system.load_data()
    retrieval_system.initialize_retrievers()

    retrieval_system.load_embeddings_and_paths(retrieval_name)
    retrieval_system.load_faiss_index(retrieval_name, output_path)

    return queries, retrieval_system


if __name__ == "__main__":
    retrieval_name, dataset, output_path = "CLIP", "mscoco", "data"
    queries, rt_system = initialize(retrieval_name, output_path)

    # Inference Code
    if queries:
        first_query = queries[0]["captions"][0]  # one sample data
        print(f"Caption: {first_query}")

        # retrieved_paths, scores = rt_system.search_global("CLIP", first_query, k=5)
        retrieved_paths, scores = rt_system.search_by_dataset(
            "CLIP", first_query, dataset, k=5
        )

        print(f"Retrieved {len(retrieved_paths)} images")
        for i, (path, score) in enumerate(zip(retrieved_paths, scores)):
            print(f"{i+1}. {path} (score: {score:.4f})")
