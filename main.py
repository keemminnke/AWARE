"""dynamic visual-RAG inference"""

from src.mllm import MLLM
from src.dynamic import AttnWeightRAG
from src.retrieval import RetrievalSystem


def initialize(retrieval_name: str, output_path: str):
    retrieval_system = RetrievalSystem()

    queries = retrieval_system.load_data()
    retrieval_system.initialize_retrievers()

    retrieval_system.load_embeddings_and_paths(retrieval_name)
    retrieval_system.load_faiss_index(retrieval_name, output_path)

    mllm_models = MLLM("Qwen2.5-VL-7B-Instruct", retrieval_system.device)

    return queries, retrieval_system, mllm_models


if __name__ == "__main__":
    retrieval_name, output_path = "CLIP", "data"
    queries, rt_system, mllm_model = initialize(retrieval_name, output_path)

    if queries:
        first_query = queries[0]
        print(f"Query: {first_query['question']}")

        # generate first answer
        answer = mllm_model.generate_answer(first_query["question"], [], "zero_shot")
        print(answer)

        # DRAGIN (RIND, QFS)
        dragin_model = AttnWeightRAG(args)
        last_counter = copy(dragin_model.counter)
        batch = data[i]
        pred = dragin_model.inference(batch["question"], batch["demo"], batch["case"])
        pred = pred.strip()
        ret = {
            "qid": batch["qid"],
            "prediction": pred,
        }
        if args.use_counter:
            ret.update(dragin_model.counter.calc(last_counter))
        output_file.write(json.dumps(ret) + "\n")

        # # Retrieval image
        # retrieved_imgs, scores = rt_system.search_within_species(
        #     "CLIP", first_query["question"], 0, k=5
        # )
        # print(f"Retrieved {len(retrieved_imgs)} images")
        # for i, (path, score) in enumerate(zip(retrieved_paths, scores)):
        #     print(f"{i+1}. {path} (score: {score:.4f})")

        # # generate final answer
        # for mode in ["zero_shot", "single_gt_clue", "multi-image"]:
        #     answer = mllm_model.generate_answer(
        #         first_query["question"], retrieved_paths, mode
        #     )
        #     print(f"{mode} -> {answer}")
