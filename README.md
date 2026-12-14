# ICT-NLP at SemEval-2026 Task 1: Humor Generation via RAG-based Augmentation and Multi-LLM Internal-External Voting

[![Paper](https://img.shields.io/badge/Paper-ACL%20Anthology-b31b1b.svg)](https://aclanthology.org/2026.semeval-1.247/)
[![DOI](https://img.shields.io/badge/DOI-10.18653%2Fv1%2F2026.semeval--1.247-blue.svg)](https://doi.org/10.18653/v1/2026.semeval-1.247)

Official implementation of team **ICT-NLP** for **SemEval-2026 Task 1 (MWAHAHA): Subtask A — Chinese Humor Generation** ([Paper](https://aclanthology.org/2026.semeval-1.247/)).

Our system achieved an ELO score of **1052** (95% CI: `[1009, 1094]`) on the Chinese track of Subtask A, ranking **1st (tied)** among all participating teams.

## Method Overview

The pipeline consists of four main stages corresponding to Section 3 of our paper:

1. **RAG-based Data Augmentation (`step1.py`)**: Uses `qwen-max` with web search enabled on Alibaba Cloud Bailian (DashScope) to retrieve and summarize news content (~200 Chinese characters) for each news headline.
2. **Humor Generation Mode Unification (`step2.py`)**: Extracts dual-source keywords (one from the news headline and one from the news summary) and performs LLM-driven associative expansion (3 associations per keyword, forming two sets of 4 words = 8 words total), unifying news-headline and keyword-pair generation into a single workflow.
3. **Candidate Joke Generation (`step3.py`)**: Generates candidate jokes in parallel using four LLMs (`qwen-max`, `deepseek-v3.2`, `kimi-k2-thinking`, `glm-4.7`) under multi-source semantic constraints (autonomous word-pair selection, 16 humor styles from Appendix B Table 1, and 140–160 Chinese characters length constraint). Includes built-in JSON fallback parsing and Chinese quotation mark normalization.
4. **Two-Stage Internal–External Voting (`step4_evaluate.py` & `step5.py`)**:
   - **Internal Voting (`step4_evaluate.py`)**: All four generating LLMs anonymously evaluate the shuffled candidate jokes across seven dimensions (comprehensibility, offensiveness, joke detectability, funniness, creativity, relevance, and fluency) and cast hard votes.
   - **External Arbitration (`step5.py`)**: Candidates receiving `> 50%` of internal votes (`>= 3/4` votes) are accepted directly. Low-consensus cases (`<= 50%`, i.e., `<= 2/4` votes, consistent with Figure 1 of the paper) are arbitrated blindly in randomized order by a third-party model (`gpt-5.2`).

## Repository Structure

```text
ICT-NLP-SemEval2026-Task1/
├── README.md
├── requirements.txt
├── raw_data/
│   └── mwahaha_test/                 # Official SemEval-2026 Task 1 test TSV files
├── data/
│   └── eval.json                     # Formatted Chinese Subtask A test set (275 headlines + 25 keyword pairs)
├── output/                           # Generated intermediate JSONs and final submission TSV
└── script/
    ├── step1.py                      # Stage 1: RAG-based news summary generation (Qwen-Max web search)
    ├── step2.py                      # Stage 2: Dual-source keyword extraction & associative expansion
    ├── step3.py                      # Stage 3: Multi-LLM candidate joke generation (4 models)
    ├── step4_evaluate.py             # Stage 4a: Multi-LLM anonymous randomized internal voting
    ├── step4_analyze_results.py      # Statistics for Stage 4 internal voting results
    ├── step5.py                      # Stage 4b: Third-party anonymous external arbitration (GPT-5.2)
    ├── step5_analyze_results.py      # Statistics for Stage 5 final selection & arbitration breakdown
    └── step5_submit.py               # Export final jokes to official SemEval TSV submission format
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Keys

Steps 1–4 use the Alibaba Cloud Bailian (DashScope) API, and Step 5 uses the OpenAI API:

```bash
# Linux / macOS
export DASHSCOPE_API_KEY="your-dashscope-api-key"
export OPENAI_API_KEY="your-openai-api-key"

# Windows PowerShell
$env:DASHSCOPE_API_KEY="your-dashscope-api-key"
$env:OPENAI_API_KEY="your-openai-api-key"
```

All scripts also support passing `--api-key` directly via command-line arguments.

## Usage

Run the full pipeline from the repository root (every API script supports `--resume` for incremental checkpointing and automatic recovery):

```bash
# Step 1: Retrieve news summaries for headline inputs
python script/step1.py --resume

# Step 2: Extract dual-source keywords and generate associations
python script/step2.py --resume

# Step 3: Generate candidate jokes with all four LLMs
python script/step3.py --resume
# Or run specific models only:
# python script/step3.py --models qwen-max deepseek-v3.2 --resume

# Step 4: Multi-LLM anonymous randomized internal voting
python script/step4_evaluate.py --seed 42 --resume
python script/step4_analyze_results.py

# Step 5: Third-party external arbitration (GPT-5.2) for <= 50% (<= 2/4) vote cases
python script/step5.py --seed 42 --resume
python script/step5_analyze_results.py

# Export final submission TSV (output/step5_submit.tsv)
python script/step5_submit.py
```

## Citation

If you find this repository helpful, please cite our system paper and the SemEval-2026 Task 1 overview paper:

**System Paper**

```bibtex
@inproceedings{shen-etal-2026-ict,
    title = "{ICT}-{NLP} at {S}em{E}val-2026 Task 1: Humor Generation via {RAG}-based Augmentation and Multi-{LLM} Internal-External Voting",
    author = "Shen, Wutao  and
      Huang, Liyuan  and
      He, Jiawei  and
      Li, Lin  and
      Zhang, Jin",
    editor = "Kochmar, Ekaterina  and
      Ghosh, Debanjan  and
      North, Kai  and
      Komachi, Mamoru  and
      Zampieri, Marcos",
    booktitle = "Proceedings of the 20th {I}nternational {W}orkshop on {S}emantic {E}valuation (2026)",
    month = jul,
    year = "2026",
    address = "San Diego, California, USA",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.semeval-1.247/",
    doi = "10.18653/v1/2026.semeval-1.247",
    pages = "1965--1972",
    ISBN = "979-8-89176-414-9",
    abstract = "This paper presents the system we developed for SemEval-2026 Task 1: Humor Generation. The task focuses on developing systems capable of generating genuinely humorous content under various constraints. In this work, we propose using a Retrieval-Augmented Generation approach to preprocess news headlines and obtain summaries of news content. Furthermore, we employ a unified humor generation mode to adapt to the two types of generation constraints. Finally, we conduct an internal-external voting process to produce the final optimal joke output. Our approach achieves competitive performance in this task: it ranks 1st (tied) among all participating teams in the Chinese track of Subtask A."
}
```

**Shared Task Overview Paper**

```bibtex
@inproceedings{castro-etal-2026-semeval,
    title = "{S}em{E}val-2026 Task 1: {MWAHAHA}, Models Write Automatic Humor And Humans Annotate",
    author = "Castro, Santiago  and
      Chiruzzo, Luis  and
      G{\'o}ngora, Santiago  and
      Deng, Naihao  and
      Rahili, Salar  and
      Sastre, Ignacio  and
      Ros{\'a}, Aiala  and
      Amoroso, Victoria  and
      Rey, Guillermo  and
      Moncecchi, Guillermo  and
      Meaney, J. A.  and
      Prada, Juan Jos{\'e}  and
      Mihalcea, Rada",
    editor = "Kochmar, Ekaterina  and
      Ghosh, Debanjan  and
      North, Kai  and
      Komachi, Mamoru  and
      Zampieri, Marcos",
    booktitle = "Proceedings of the 20th {I}nternational {W}orkshop on {S}emantic {E}valuation (2026)",
    month = jul,
    year = "2026",
    address = "San Diego, California, USA",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.semeval-1.454/",
    doi = "10.18653/v1/2026.semeval-1.454",
    pages = "3797--3822",
    ISBN = "979-8-89176-414-9",
    abstract = "We present SemEval-2026 Task 1: MWAHAHA (Models Write Automatic Humor And Humans Annotate), the first shared task on general-purpose humor generation. Systems must produce short jokes in English, Spanish, and Chinese under lexical or topical constraints (Subtask A) and generate humorous captions for GIFs (Subtask B). To discourage memorization and ensure fairness, all jokes must meet specific criteria, such as using infrequent word pairs or relating to recent news headlines. Evaluation is conducted through pairwise human preference judgments in a Chatbot Arena-style setting, yielding Elo-based rankings. The task attracted 309 registered users, with 37 teams submitting systems to the evaluation phase. Participating systems employ a wide range of NLP techniques, including generate-then-rank pipelines, reinforcement learning, parameter-efficient fine-tuning, retrieval-augmented generation, humor-theory-grounded prompting, and persona-based strategies. Our Gemini 2.5 Flash baseline, using simple prompts, tied for first place in all subtasks, and the majority of elaborate multi-stage pipelines only marginally surpassed it with overlapping confidence intervals. More work is necessary to outperform the simple usage of state-of-the-art large language models. We release all evaluation data, prompts, and leaderboard results to support future research in computational humor generation."
}
```

