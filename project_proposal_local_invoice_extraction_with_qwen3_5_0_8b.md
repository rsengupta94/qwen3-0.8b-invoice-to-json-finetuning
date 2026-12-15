# Project Proposal: Teaching a Tiny Local Vision Model to Beat Frontier AI on Strict PDF Data Extraction

## 1. Problem Statement

Companies receive millions of business PDFs—such as invoices, purchase orders, and financial forms—every day. Before that information can enter an accounting or operations database, someone or something has to read each page and turn it into clean, structured data (JSON) that follows strict rules.

Today, teams using large hosted AI models (like Gemini or Claude) for this job run into three major problems:

* **Unreliable structure:** Frontier models still break strict schemas, invent values for missing fields instead of leaving them blank (`null`), or lose track of messy table rows.

* **Privacy risks:** Finance, legal, and operations teams do not want to send sensitive vendor bills, prices, and customer records to third-party cloud APIs.

* **High cost and slow speed:** Running giant cloud models on thousands of routine documents adds up quickly in both API bills and wait time.

**The core question this project answers:** Can a tiny, open-source vision model (**0.8 billion parameters**), fully fine-tuned locally on a **36 GB MacBook**, beat top hosted frontier models (Gemini / Claude) on turning unseen business PDFs into strict, accurate JSON?

## 2. Why This Problem (and Why It Matters)

* **Real-world business impact:** Turning messy PDFs into clean database records is one of the highest-volume enterprise AI workloads today. A tiny model that runs privately on local hardware solves cost, speed, and data-privacy barriers at once.

* **Genuinely generative, not simple sorting:** Unlike basic text classification, the model must visually read page layouts, parse multi-column tables, follow a strict JSON schema, and know when to output `null` for missing details.

* **No separate text-scraping step:** Older pipelines ran an OCR tool first to scrape raw text, losing table layout and visual structure. Using a small vision-language model lets one model read the page image directly and output JSON.

* **100% objective scoring:** There is no need for subjective human opinion or an AI judge to grade "writing quality." Code can automatically check valid JSON, field accuracy, table accuracy, and whether the model made up missing fields.

* **Clear portfolio gap:** Most public demos fine-tune larger 2B–8B models on easy receipt datasets. Almost nobody has published a fair, honest test of a fully fine-tuned sub-1B vision model against Gemini and Claude on **unseen company layouts**.

## 3. Locked Scope & Constraints

* **Base Model:** `Qwen/Qwen3.5-0.8B` (Apache 2.0 license, built-in vision and OCR, supports Apple Silicon via MLX).

* **Training Method:** **Full fine-tuning** (updating the model's weights directly rather than using LoRA).

* **Hardware:** Single **MacBook Pro with M3 Pro and 36 GB unified memory** (all training and local testing happen on this machine).

* **Primary Dataset:** **DocILE** — 6,680 real, human-annotated business invoices and orders spanning over 1,000 distinct company layouts (not synthetic templates or AI-generated labels).

* **Deliverables:** A publicly released fine-tuned model on Hugging Face and a clear portfolio article documenting the problem, the fair benchmark against hosted frontier models, and the results.

## 4. High-Level Approach

1. **Convert PDFs to page images:** Render each PDF page into a clean image so the vision model can read text, layout, and tables directly.

2. **Prepare an honest train/validation/test split:** Separate documents by **company layout**, never randomly, so the model is tested strictly on document layouts it has never seen during training.

3. **Define the exact JSON target:** Map the dataset's human labels into a clean, practical JSON format where every missing field is explicitly set to `null`.

4. **Build the automated scorecard first:** Write Python scripts to clean minor formatting differences (like `$1,200.00` vs. `1200.00` or date formats) across all models, then measure exact JSON validity, field accuracy, and hallucination rate (guessing when the answer is `null`).

5. **Run a fair 4-way benchmark on the same unseen test set:** Compare base `Qwen3.5-0.8B` with instructions only, base `Qwen3.5-0.8B` with instructions plus a few examples, hosted frontier model(s) (Gemini / Claude) given equal prompt-tuning effort, and the fully fine-tuned `Qwen3.5-0.8B`.

6. **Train, iterate on validation, and test once:** Tune training choices only on the validation set, then score all four models one final time on the held-out test set.

## 5. Additional Things to Cover During Solutioning

* **Target fields:** Pick headers only or headers + line items, and lock 12–15 fields.

* **Page scope:** Decide whether to filter to single-page PDFs for predictable memory use.

* **Full fine-tuning on 36 GB Mac:** Choose the framework, vision-encoder training mode, image resolution, and batch/memory settings.

* **Thinking mode:** Test on validation whether built-in reasoning helps accuracy enough for the extra tokens.

* **Layout split:** Use DocILE layout clusters so test vendors never leak into training.

* **Scoring & normalization:** Align formatting cleanup across all models, and score JSON value + `null` safety (not box coordinates).

* **Test set size:** Use ~200–400 unseen docs so any win beats chance, and score once at the end.

* **Data setup:** Request the free DocILE token early (optional `CORD-v2` smoke test).

* **Reference papers:** Collect the 2023–2026 DocILE and VLM extraction studies for the article.

## Appendix: Why Schema-Strict Key-Value JSON with Null Safety Over Table-Structure Parsing

* **Schema-strict key-value JSON with null safety:** Outputs exact required field names and types with `null` for missing values rather than guessing, giving databases clean business facts ready for downstream use.

* **Table-structure parsing:** Focuses on turning visual rows and columns into grid markup (such as HTML tables) rather than labeling specific business fields or testing whether missing values are left `null`.