import os

from dotenv import load_dotenv

load_dotenv()


def _env_keys(*names):
    """Collect non-empty API keys from the given env var names, in order."""
    return [v for v in (os.environ.get(n) for n in names) if v]


MODES_MAP = {
    'eligible_modes': [
        'rag', 'labeled_rag', 'recursive_labeled_rag'
    ]
}

# Question-sample seed. Overridable so the entire matrix can be re-run on a
# second, disjoint sample (seed 43/44 files are already generated) to show the
# results are not an artifact of one 500-question draw.
QUESTION_SEED = int(os.environ.get("REGLAR_QUESTION_SEED", 42))

DATA_MAP = {
    '2WikiMultihopQA': {
        'name': 'wiki_data',
        'path': './Data/2WikiMultihopQA/wiki_data_huggingface.json',
        # 'path': './Data/2WikiMultihopQA/para_with_hyperlink.jsonl',
        'huggingface': 'framolfese/2WikiMultihopQA',
        'extentions': [
            'huggingface',
            'full-label',
        ],
        'questions': {
            'fname':
            lambda count, random_state:
            f'./Data/2WikiMultihopQA/Questions/questions_{count}_seed{random_state}.json',
            'count':
            500,
            'random_state':
            QUESTION_SEED,
            'distribution': {
                "bridge_comparison": 0.21,
                "compositional": 0.46,
                "inference": 0.02,
                "comparison": 0.31
            },
            # These questions are removed from the dataset due to various issues (e.g., incorrect answers, ambiguous questions, etc.)
            'black_list': [
                'Where was the director of film The Man Who Went Out born?',
                'Are Hajjiabad, Nur and Ebrahim Bay both located in the same country?',
                'Are both Taj Khatun, West Azerbaijan and Landewednack located in the same country?',
                'Are both villages, Zamanabad, Saveh and Papadindar-E Olya, located in the same country?',
            ],
        },
    },
    'HotpotQA': {
        'name': 'hotpot',
        'path': './Data/HotpotQA/hotpot_huggingface.json',
        'huggingface': 'hotpot_qa',
        'extentions': ['huggingface', 'full-label'],
        'questions': {
            'fname': lambda count, random_state:
            f'./Data/HotpotQA/Questions/questions_{count}_seed{random_state}.json',
            'count': 500,
            'random_state': QUESTION_SEED,
            'distribution': {
                "comparison": 0.20,
                "bridge": 0.80,
            },
            'black_list': [],
        },
    },
    'MuSiQue': {
        'name': 'musique',
        'path': './Data/MuSiQue/musique_huggingface.json',
        'huggingface': 'dgslibisey/MuSiQue',
        'extentions': ['huggingface', 'full-label'],
        'questions': {
            'fname': lambda count, random_state:
            f'./Data/MuSiQue/Questions/questions_{count}_seed{random_state}.json',
            'count': 500,
            'random_state': QUESTION_SEED,
            'distribution': {
                "2hop": 0.72,
                "3hop": 0.22,
                "4hop": 0.06,
            },
            'black_list': [],
        },
    },
}

CHROMADB_MAP = {
    'data_file': lambda dataset:
    f'./Data/{dataset}/{DATA_MAP[dataset]["name"]}_{DATA_MAP[dataset]["extentions"][0]}-mapping.jsonl',
    'chromadb_path': lambda dataset:
    f'./Data/{dataset}/ChromaDB-{DATA_MAP[dataset]["extentions"][0]}',
    'collection_name': 'rag',
    # Phase 2.5 frozen config (dev-set selection, see DECISIONS.md):
    # chunk=256/overlap=25/mpnet beat every other candidate on mean dev F1
    # (0.3520 vs baseline 0.3249). k_max/entity_cap showed no real signal
    # at this dev sample size and stay at their pre-Phase-2.5 defaults.
    'max_tokens': 256,
    'overlap_words': 25,
    'batch_size': 500,
    'embedding_model': 'all-mpnet-base-v2',
    'embedding_batch_size': 50000,
    'k_min': 5,
    'k_max': 15,
    # Baseline/RAG k sweep. Kept to three points to hold the run count down.
    # The old sweep topped out at 15 and the Phase 2.5 dev search put best-k
    # AT that maximum in 8 of 15 (method, dataset) cells, i.e. baselines were
    # capped below their optimum. REGLAR retrieves 5.4-8.0 distinct documents
    # per question, so even the smallest point here (10) gives baselines more
    # evidence than our method uses — no baseline is handicapped, and 30 is
    # well past where any of them peaked.
    # 5 is REGLAR's median document count, so it gives a MATCHED-budget
    # comparison; 10/20/30 give baselines strictly more evidence than our
    # method uses. Reporting both prevents a win being attributable to budget.
    'k': [5, 10, 20, 30],
}

# unused since graph removal — kept for potential future work
GRAPH_MAP = {
    "edges_path":
    lambda dataset:
    f'./Data/{dataset}/{DATA_MAP[dataset]["name"]}-{DATA_MAP[dataset]["extentions"][0]}-edges.jsonl',
    "graph_path":
    lambda dataset:
    f'./Data/{dataset}/{DATA_MAP[dataset]["name"]}-{DATA_MAP[dataset]["extentions"][0]}-graph.pickle',
}

LLM_MAP = {
    "temperature": 0.0,
    # Reasoning budget for gpt-5-* readers. The default spends hundreds of
    # tokens thinking per answer: 40s/question end-to-end, plus empty responses
    # when reasoning exhausts the token budget. Measured on 20 real 2Wiki
    # questions (conv mode): minimal EM 0.600 / 3.8s, low EM 0.900 / 3.3s,
    # default EM 0.850 / ~40s. "low" keeps full quality at ~12x the default
    # speed; "minimal" removes reasoning entirely and costs 30 EM points, so it
    # is not an option. Ignored by non-reasoning models.
    "reasoning_effort": "low",
    "max_tokens": 512,
    "openrouter": {
        'default':
        "openai/gpt-4.1-mini",
        'models': {
            "openai/gpt-5-nano": {
                "pricing": {
                    "input_per_token": 0.05 / 1_000_000,
                    "output_per_token": 0.40 / 1_000_000,
                }
            },
            # Open-weight secondary reader. Qwen3-8B and Qwen2.5-7B are the
            # two dominant open-weight readers in 2026 literature; Qwen3 is the
            # forward-looking pick and is reachable via OpenRouter.
            "qwen/qwen3-8b": {
                "pricing": {
                    "input_per_token": 0.12 / 1_000_000,
                    "output_per_token": 0.45 / 1_000_000,
                }
            },
            "meta-llama/llama-3.3-70b-instruct": {
                "pricing": {
                    "input_per_token": 0.10 / 1_000_000,
                    "output_per_token": 0.32 / 1_000_000,
                }
            },
            "openai/gpt-4.1-mini": {
                "pricing": {
                    "input_per_token": 0.40 / 1_000_000,
                    "output_per_token": 1.60 / 1_000_000,
                }
            },
            "google/gemini-2.0-flash-001": {
                "pricing": {
                    "input_per_token": 0.10 / 1_000_000,
                    "output_per_token": 0.40 / 1_000_000,
                }
            },
            "google/gemini-2.0-flash-lite-001": {
                "pricing": {
                    "input_per_token": 0.10 / 1_000_000,
                    "output_per_token": 0.40 / 1_000_000,
                }
            },
            "google/gemini-2.5-flash-lite": {
                "pricing": {
                    "input_per_token": 0.10 / 1_000_000,
                    "output_per_token": 0.40 / 1_000_000,
                }
            },
            "openai/gpt-oss-120b": {
                "pricing": {
                    "input_per_token": 0.039 / 1_000_000,
                    "output_per_token": 0.18 / 1_000_000,
                }
            },
        },
        "api_keys": _env_keys("OPENROUTER_API_KEY_1", "OPENROUTER_API_KEY_2"),
    },
    "huggingface": {
        'default': "openai/gpt-oss-120b:groq",
        'models': {
            "openai/gpt-oss-120b:groq": {
                "pricing": {
                    "input_per_token": 0.039 / 1_000_000,
                    "output_per_token": 0.18 / 1_000_000,
                }
            },
            "deepseek-ai/DeepSeek-V3.2": {
                "pricing": {
                    "input_per_token": 0.252 / 1_000_000,
                    "output_per_token": 0.378 / 1_000_000,
                }
            },
            "meta-llama/Llama-3.1-8B-Instruct": {
                "pricing": {
                    "input_per_token": 0.02 / 1_000_000,
                    "output_per_token": 0.05 / 1_000_000,
                }
            },
        },
        "api_keys": _env_keys("HF_API_KEY_1"),
    },
    "openai": {
        'default': "gpt-4.1-mini",
        'models': {
            "gpt-4.1-mini": {
                "pricing": {
                    "input_per_token": 0.40 / 1_000_000,
                    "output_per_token": 1.60 / 1_000_000,
                }
            },
        },
        'api_keys': _env_keys("OPENAI_API_KEY", "OPENAI_API_KEY2"),
    },
    "ollama": {
        'default': 'llama3.3:70b',
        'models': {
            "llama3.3:70b": {
                "pricing": {
                    "input_per_token": 0 / 1_000_000,
                    "output_per_token": 0 / 1_000_000,
                }
            },
        },
        'api_keys': _env_keys("OLLAMA_API_KEY_1"),
    },
    # Local Claude Code CLI, billed to the interactive subscription rather than
    # per-token API credits. For EXPLORATORY runs only — see DECISIONS.md: the
    # CLI reader has extended thinking enabled and a different serving stack, so
    # its numbers are not interchangeable with the API readers used for
    # reportable results.
    # Marginal spend is zero (subscription), but cost is still accounted at
    # OpenRouter list price for the equivalent model so cost columns stay
    # comparable across providers. Verified against the OpenRouter model API
    # 2026-08-14: haiku-4.5 $1.00/$5.00 per M, sonnet-4.5 $3.00/$15.00 per M.
    "claude_cli": {
        'default': 'haiku',
        'models': {
            "haiku": {
                "pricing": {
                    "input_per_token": 1.00 / 1_000_000,
                    "output_per_token": 5.00 / 1_000_000,
                }
            },
            "sonnet": {
                "pricing": {
                    "input_per_token": 3.00 / 1_000_000,
                    "output_per_token": 15.00 / 1_000_000,
                }
            },
        },
        'api_keys': ['local-cli'],
    },
    "gemini": {
        'default':
        'gemini-2.0-flash',
        'models': {
            "gemini-2.0-flash": {
                "pricing": {
                    "input_per_token": 0.10 / 1_000_000,
                    "output_per_token": 0.40 / 1_000_000,
                }
            },
        },
        'api_keys': _env_keys("GEMINI_API_KEY_1", "GEMINI_API_KEY_2",
                              "GEMINI_API_KEY_3", "GEMINI_API_KEY_4"),
    }
}

# This plan (see PLAN_SONNET.md) runs everything through OpenRouter only.
# The huggingface/openai/ollama/gemini provider blocks above are kept dormant
# (client code untouched) but their api_keys are intentionally empty unless
# the corresponding env vars are set — those keys are considered old/unused.

# One model throughout the pipeline (extraction and reading) — simpler to
# describe and defend than mixing two model families inside one method.
ENTITY_EXTRACTION_MAP = {
    "provider": "openrouter",
    "model": "openai/gpt-4.1-mini",
}

METRICS_MAP = {
    "rag_judge": {
        "provider": "openrouter",
        "model": "openai/gpt-4.1-mini",
        "base_url": "https://openrouter.ai/api/v1",
        "threshold": 0.5,
        "sample_size": None,
    },
    "enabled": {
        # Lexical / operational
        "exact_match": True,
        "f1": True,
        "recall@k": True,
        "abstention_rate": True,
        "latency": True,
        "tokens": True,
        "cost": True,
        # DeepEval RAG quality (each True flag ≈ 1 judge call per item)
        "rag_faithfulness": False,
        "rag_answer_relevancy": False,
        "rag_contextual_precision": False,
        "rag_contextual_recall": False,
        "rag_contextual_relevancy": False,
    },
}

PRINT_UPDATES = False
