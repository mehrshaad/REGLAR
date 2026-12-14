import os
from .dependencies import *
import config
from config import ENTITY_EXTRACTION_MAP, LLM_MAP
from LabelRAG.llm_clients import create_ollama_client, create_gemini_client, create_openai_client, create_huggingface_client, create_openrouter_client, create_claude_cli_client
from LabelRAG.llm_utils import get_token_count, calculate_llm_cost

# Disable SSL warnings like in first code
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

load_dotenv()


class EntityExtractionAgent:

    def __init__(self,
                 dataset: str,
                 llm_provider: str = ENTITY_EXTRACTION_MAP['provider'],
                 llm_model: str = ENTITY_EXTRACTION_MAP['model'],
                 check_existing: bool = True):
        self.dataset = dataset
        self.llm_provider = llm_provider.lower()
        self.check_existing = check_existing

        # Per-question call accounting. Reset by the caller (main.py) before
        # each question; extract_entities() accumulates into these on every
        # real LLM call it makes (recursive extraction calls this same
        # method internally, so they accumulate here too) so the full
        # lifecycle cost of a question is never undercounted.
        self.session_llm_calls = 0
        self.session_cache_hits = 0
        self.session_token_usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0
        }
        self.session_cost = {
            "input_cost": 0.0,
            "output_cost": 0.0,
            "total_cost": 0.0
        }

        # Create LLM client based on type
        if self.llm_provider == "ollama":
            self.llm, self.llm_model = create_ollama_client(llm_model)
        elif self.llm_provider == "openai":
            self.llm, self.llm_model = create_openai_client(llm_model)
        elif self.llm_provider == "gemini":
            self.llm, self.llm_model = create_gemini_client(llm_model)
        elif self.llm_provider == "huggingface":
            self.llm, self.llm_model = create_huggingface_client(llm_model)
        elif self.llm_provider == "openrouter":
            self.llm, self.llm_model = create_openrouter_client(llm_model)
        elif self.llm_provider == "claude_cli":
            self.llm, self.llm_model = create_claude_cli_client(llm_model)
        else:
            raise ValueError(
                f"Unsupported LLM type: {llm_provider}. Use 'ollama', 'gemini', "
                f"'openai', 'huggingface', 'openrouter', or 'claude_cli' instead."
            )

        # Cache is keyed by prompt text only, so an alternate recursive prompt
        # must not reuse the default prompt's cached extractions — otherwise an
        # A/B of two prompts silently compares a prompt against itself.
        _variant = os.environ.get('RECURSIVE_PROMPT_VARIANT', '').strip()
        _suffix = f'_{_variant}' if _variant else ''
        # Parallel shards are separate processes writing the same cache file;
        # give each its own and merge afterwards (Scripts/run_parallel.py).
        _shard = os.environ.get('REGLAR_SHARD_ID', '')
        if _shard != '':
            _suffix += f'_shard{_shard}'
        self.saved_entities_path = f'./Data/{self.dataset}/ExtractedEntities/{self.llm_provider}_{self.llm_model.split("/")[-1].split(":")[0].strip().lower()}{_suffix}_entities.json'
        self._load_prompt(dataset=dataset)
        self._load_entities()

        cprint(
            f"EntityExtractionAgent initialized with {self.llm_provider} model: {self.llm_model}",
            'cyan')

    def _load_prompt(self, dataset: str) -> None:

        def load_file(filename: str, fallback: str) -> str:
            try:
                with open(filename, 'r') as file:
                    return file.read()
            except FileNotFoundError:
                cprint(
                    f"{dataset} customized Entity Extraction prompt file not found at: {filename}\nUsing default prompt...",
                    'yellow')
                try:
                    with open(fallback, 'r') as file:
                        return file.read()
                except FileNotFoundError:
                    raise (colored(f"Prompt file not found at: {fallback}",
                                   'red'))

        self.system_prompt_question = load_file(
            f'./Prompts/EntityExtraction/question_{dataset}.txt',
            './Prompts/EntityExtraction/question.txt')

        # RECURSIVE_PROMPT_VARIANT selects an alternate recursive prompt for
        # A/B tests (e.g. "d1" -> recursive_d1_<dataset>.txt). Empty = the
        # default prompt. Set by the ablation runner, not by normal runs.
        variant = os.environ.get('RECURSIVE_PROMPT_VARIANT', '').strip()
        prefix = f'recursive_{variant}_' if variant else 'recursive_'
        self.system_prompt_entity = load_file(
            f'./Prompts/EntityExtraction/{prefix}{dataset}.txt',
            f'./Prompts/EntityExtraction/{prefix.rstrip("_")}.txt'
            if variant else './Prompts/EntityExtraction/recursive.txt')

    def _prepare_prompt_question(self, question: str) -> str:
        return f"{self.system_prompt_question}\n\nQ: {question}\nEntities:"

    def _prepare_prompt_content(self, content: str) -> str:
        return f"{self.system_prompt_entity}\n\nQuestion: {content}\nEntities:"

    def _load_entities(self) -> None:
        if not self.check_existing:
            self.entities = {}
            return
        try:
            with open(self.saved_entities_path, 'r', encoding='utf-8') as f:
                self.entities = json.load(f)
            cprint(f"Loaded entities from {self.saved_entities_path}", 'green')
        except FileNotFoundError:
            cprint(
                f"No saved entities found at {self.saved_entities_path}. Starting fresh.",
                'yellow')
            self.entities = {}
        except Exception as e:
            cprint(f"Error loading entities: {e}", 'red')
            self.entities = {}

    def save_entities(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.saved_entities_path),
                        exist_ok=True)
            with open(self.saved_entities_path, 'w', encoding='utf-8') as f:
                json.dump(self.entities, f)
            if config.PRINT_UPDATES:
                cprint(f"Entities saved to {self.saved_entities_path}", 'green')
        except Exception as e:
            cprint(f"Error saving entities: {e}", 'red')

    def _check_entities(self, question: str) -> list:
        return self.entities.get(question, False)

    def reset_session_accounting(self) -> None:
        """Zero the per-question call/token/cost counters. Call once
        before starting work on a new question."""
        self.session_llm_calls = 0
        self.session_cache_hits = 0
        self.session_token_usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0
        }
        self.session_cost = {
            "input_cost": 0.0,
            "output_cost": 0.0,
            "total_cost": 0.0
        }

    def _record_call(self, prompt: str, response: str,
                     cached: bool = False) -> None:
        """Accumulate token usage/cost for one extraction call. Mirrors
        LabelRAG._get_token_usage's model-name normalization and counts
        tokens of whatever string came back (error message or real
        entities) — same convention the reader-side accounting already
        uses, for consistency.

        Cache hits are billed too (`cached=True`): the cache is a re-run
        convenience, so skipping them made a method's reported cost depend
        on how many earlier runs had warmed the cache rather than on the
        work the method actually requires. `session_cache_hits` still
        records how many were served from cache."""
        model = self.llm_model.split('/')[-1].lower().strip()
        input_tokens = get_token_count(prompt, model)
        output_tokens = get_token_count(response, model)

        self.session_llm_calls += 1
        self.session_token_usage["input_tokens"] += input_tokens
        self.session_token_usage["output_tokens"] += output_tokens
        self.session_token_usage["total_tokens"] += input_tokens + output_tokens

        pricing = LLM_MAP[self.llm_provider]["models"][self.llm_model]["pricing"]
        cost = calculate_llm_cost(pricing=pricing,
                                  input_tokens=input_tokens,
                                  output_tokens=output_tokens)
        self.session_cost["input_cost"] += cost["input_cost"]
        self.session_cost["output_cost"] += cost["output_cost"]
        self.session_cost["total_cost"] += cost["total_cost"]

    def extract_entities(self, question: str = None, content: str = None):
        # Prepare the complete prompt

        if question:
            if self.check_existing:
                entities = self._check_entities(question)
                if entities:
                    self.session_cache_hits += 1
                    self._record_call(
                        self._prepare_prompt_question(question=question),
                        str(entities), cached=True)
                    return entities
            full_prompt = self._prepare_prompt_question(question=question)

        elif content:
            if self.check_existing:
                entities = self._check_entities(content)
                if entities:
                    self.session_cache_hits += 1
                    self._record_call(
                        self._prepare_prompt_content(content=content),
                        str(entities), cached=True)
                    return entities
            question = content
            full_prompt = self._prepare_prompt_content(content=content)
        else:
            return [""]

        try:
            # Call the LLM
            response = self.llm._call(full_prompt)
            self._record_call(full_prompt, response)
            # Handle error responses
            if response.startswith("Error:"):
                cprint(f"LLM returned error: {response}", 'red')
                return [""]
            try:
                s = response.strip().strip("[]")
                entities = [item.strip() for item in s.split(",")]
                self.entities[question] = entities
                return entities
            except:
                self.entities[question] = response.strip()
                return [response.strip()]

        except Exception as e:
            # Basic error handling for API or network issues
            cprint(f"Error during entity extraction: {e}", 'red')
            return [""]

    def extract_entities_with_params(self,
                                     question: str,
                                     max_tokens: int = 500,
                                     temperature: float = 0.1) -> str:
        """
        Extracts entities with custom parameters.
        
        Args:
            question (str): The input text/question.
            max_tokens (int): Maximum tokens in response.
            temperature (float): Temperature for generation.
            
        Returns:
            str: The raw content containing extracted entities.
        """
        # Note: For Ollama, max_tokens and temperature are hardcoded in create_ollama_client
        # For Gemini, they're also hardcoded. You would need to modify the functions
        # to accept these as parameters if you want dynamic control.

        # For now, we just use the default method
        # To add parameter support, you would need to modify the _call methods
        # or pass parameters differently

        cprint(
            "Note: max_tokens and temperature parameters are not currently supported with the provided client functions.",
            'yellow')
        return self.extract_entities(question)
