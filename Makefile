PYTHON ?= python3
OUT_DIR ?= data/normalized

.PHONY: help install normalize articles merge rebuild clean-index test eval run

help:
	@echo "Targets:"
	@echo "  make install      - install runtime and ingestion dependencies"
	@echo "  make rebuild      - normalize books+mcp, ingest articles, merge manifests/chunks"
	@echo "  make clean-index  - remove cached FAISS indexes so they rebuild"
	@echo "  make test         - run automated unit tests"
	@echo "  make eval         - run offline retrieval evaluation benchmark"
	@echo "  make run          - run the Streamlit app"

install:
	$(PYTHON) -m pip install -r requirements.txt

normalize:
	RAG_OUT_DIR=$(OUT_DIR) $(PYTHON) scripts/normalize_all.py

articles:
	RAG_OUT_DIR=$(OUT_DIR) $(PYTHON) scripts/ingest_articles.py

merge:
	$(PYTHON) scripts/merge_chunks.py \
	  --out $(OUT_DIR)/chunks.jsonl \
	  --out-manifest $(OUT_DIR)/manifest.json \
	  --manifest $(OUT_DIR)/manifest_books.json \
	  --manifest $(OUT_DIR)/manifest_articles.json \
	  $(OUT_DIR)/chunks_books.jsonl \
	  $(OUT_DIR)/chunks_articles.jsonl

rebuild: normalize articles merge

clean-index:
	rm -f $(OUT_DIR)/index_books.faiss $(OUT_DIR)/index_articles.faiss \
	      data/cache/index_books.faiss data/cache/index_articles.faiss

test:
	$(PYTHON) -m pytest -v

eval:
	$(PYTHON) evals/retrieval_eval.py --top-k 3 --min-hit-rate 0.85

run:
	streamlit run app.py
