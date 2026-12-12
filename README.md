# RAG_Analysis

**A Comparative Analysis of Chunking, Retrieval, and Reranking Strategies for Retrieval-Augmented Generation**

Retrieval-augmented generation (RAG) can only answer well if the right passages are retrieved. This project treats the retrieval side of RAG as a set of machine-learning design choices and measures each one on [QASPER](https://huggingface.co/datasets/allenai/qasper), a dataset of questions about NLP research papers with human-annotated evidence paragraphs.

We compare **3 chunkers × 3 first-stage retrievers × 5 rerankers = 45 pipelines**, and fine-tune our own cross-encoder reranker on QASPER's training split.

Course project for Machine Learning at the University of Connecticut, by Medha Bhatnagar, Madison Cyrus and Ananya Jonnakuti.

---

## Pipeline

| Stage | Options compared |
|---|---|
| **1. Chunking** | Paragraph · Fixed-size (200-word window, 40-word overlap) · Section-aware (200/40 window that never crosses a section boundary) |
| **2. Retrieval** | Dense (`all-MiniLM-L6-v2` + FAISS) · BM25 (`rank_bm25`) · Hybrid (reciprocal rank fusion, k = 60) |
| **3. Reranking** (top 20 → top 5) | None · Zero-shot cross-encoder (`ms-marco-MiniLM-L-6-v2`) · **Fine-tuned cross-encoder** (ours) · `Qwen3-Reranker-8B` (4-bit) · Gemini listwise reranker |
| **4. Generation** (optional) | `Qwen2.5-3B-Instruct` answers from the top 5 chunks with citations |

### Fine-tuned reranker

- **Data:** QASPER train split only (800 training / 88 dev papers), so no evaluation papers are seen.
- **Examples:** positives are chunks that contain the annotated evidence; hard negatives are the top BM25 chunks that do not; random negatives are added for easy cases. This gives 26,370 training pairs, 20.3% positive.
- **Training:** binary cross-entropy, 2 epochs, batch size 16, learning rate 2e-5 with 10% linear warmup. The checkpoint with the lowest dev loss is kept.
- **Learning curve:** retrained on 10%, 25%, 50% and 100% of the data with 3 seeds each.

### Evaluation

- **Questions:** 30 validation papers, 81 questions scored identically on every pipeline.
- **Metrics:** Recall@5, Precision@5, MRR, nDCG@5 (the main metric), F1@5 and latency.
- **Significance:** paired Wilcoxon signed-rank tests with bootstrap 95% confidence intervals and Holm correction.

---

## Key results

Mean nDCG@5 over the 9 chunker × retriever combinations (n = 81 questions):

| Reranker | nDCG@5 | MRR | Recall@5 | Time / question |
|---|---|---|---|---|
| None | 0.335 | 0.378 | 0.419 | — |
| Cross-encoder (zero-shot) | 0.460 | 0.520 | 0.542 | 0.07 s |
| **Cross-encoder (fine-tuned)** | **0.539** | **0.620** | **0.589** | **0.07 s** |
| Qwen3-Reranker-8B (4-bit) | 0.565 | 0.631 | 0.642 | 7.5 s |
| Gemini (listwise) | 0.635 | 0.712 | 0.672 | 1.1 s (API) |

- **Reranking is the biggest lever.** Every reranker significantly beats no reranking.
- **Fine-tuning helps.** It improves the cross-encoder by +0.079 nDCG@5 (Holm-adjusted p = 0.031), on all 9 configurations, at no extra inference cost.
- **The small fine-tuned model is about as good as an 8B one.** The 22.7M-parameter fine-tuned model is statistically tied with the 8B Qwen reranker and about 109× faster.
- **Most of the fine-tuning gain needs only half the data.** 50% of the training pairs reach the same nDCG@5 as 100%.
- **Chunking and search matter less.** Section-aware chunking and hybrid search lead before reranking, but those differences are small. After reranking, the choice of retriever barely matters.
- **Best overall pipeline:** section-aware + hybrid + Gemini, nDCG@5 0.695.
- **Best fully local pipeline:** section-aware + dense + fine-tuned cross-encoder, nDCG@5 0.596.

---

## Repository contents

| File / folder | What it is |
|---|---|
| `RAG_pipeline_without_generation.ipynb` | Main notebook: Stages 1–3, fine-tuning, learning curve, significance tests, error analysis (retrieval only) |
| `RAG_Pipeline.ipynb` | Full pipeline including Stage 4 answer generation |
| `chunking.ipynb` | Stage 1 notebook (chunking) |
| `retrieval.ipynb` | Stage 2 notebook (retrieval) |
| `Pipeline_Analysis_Results/` | Saved outputs from our run (result tables and figures) |

---

## How to run

1. Open `RAG_pipeline_without_generation.ipynb` in Google Colab.
2. Go to **Runtime → Change runtime type → T4 GPU**. Qwen3-Reranker-8B (4-bit) and the fine-tuning need an NVIDIA GPU, and do not work on a TPU.
3. In the 🔑 **Secrets** panel, add `LLM_API_KEY` (a Gemini API key) and switch on *Notebook access*. No other keys are needed: all Hugging Face models and the dataset are public.
4. Run all cells, and **keep the tab open** while it runs. Colab secrets can only be read while the notebook is open in the browser.

Everything is saved to Google Drive under `MyDrive/rag_analysis_results/`: CSVs of every result table, the figures, the experiment configuration, the fine-tuned model and a resumable reranking checkpoint. If the session disconnects, run the notebook again. It reuses the saved model and checkpoint, so it only recomputes what is missing.

**Approximate run time on a T4:**
- Qwen reranking: about 1.5 hours
- Learning curve: 40–60 minutes
- Everything else: a few minutes

To skip Qwen or Gemini, remove them from `RERANKER_METHODS` in the reranking configuration cell.

---

## Notes and limitations

- **Small sample.** 30 papers and 81 questions, so only differences of roughly 0.08 nDCG@5 are reliably detected within a single configuration.
- **Strict relevance labels.** A chunk is relevant only if it contains (or is contained in) an annotated evidence paragraph almost word for word.
- **Uneven chunk lengths.** Section-aware chunks are about 2× longer, which favours them under top-5 metrics.
- **Hardware affects fine-tuning.** Results repeat exactly on the same hardware, but differ by about 0.01 nDCG@5 between a T4 GPU and a TPU.

---

## References

- Lewis et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *NeurIPS*.
- Dasigi et al. (2021). A dataset of information-seeking questions and answers anchored in research papers. *NAACL*.
- Reimers & Gurevych (2019). Sentence-BERT. *EMNLP-IJCNLP*.
- Robertson & Zaragoza (2009). The probabilistic relevance framework: BM25 and beyond.
- Cormack, Clarke & Büttcher (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR*.
- Nogueira & Cho (2019). Passage re-ranking with BERT. arXiv:1901.04085.
- Sun et al. (2023). Is ChatGPT good at search? Investigating large language models as re-ranking agents. *EMNLP*.
- Zhang et al. (2025). Qwen3 Embedding: Advancing text embedding and reranking through foundation models. arXiv:2506.05176.
