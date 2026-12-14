from config import LLM_MAP

from .dependencies import *

load_dotenv()
multiprocessing.freeze_support()
warnings.filterwarnings("ignore")


def create_sbert_mpnet(model):
    model_path = f"sentence-transformers/{model}"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        cprint(f"Using GPU: {torch.cuda.get_device_name(0)}", 'cyan')

    return HuggingFaceEmbeddings(
        model_name=model_path,
        model_kwargs={
            "device": device,
            # "torch_dtype": torch.float16 if device == "cuda" else torch.float32
        },
        encode_kwargs={
            "normalize_embeddings": True,  # Critical for ChromaDB
            "batch_size": 64,  # Optimal for most GPUs
            "convert_to_tensor": True,  # Reduces CPU-GPU transfers
            "tokenizer":
            AutoTokenizer.from_pretrained(model_path)  # Moved here
        })


def create_huggingface_client(model: str = "default"):
    if model == "default":
        model = LLM_MAP['huggingface']['default']

    # Multiple API keys for rotation
    api_keys = LLM_MAP['huggingface']['api_keys']
    if not api_keys:
        raise ValueError(
            "No api_keys for HuggingFace are defined in constants file.")
    # Track which API keys have hit usage limits
    limited_keys = set()
    current_api_key = 0

    # Initialize client with first API key
    client = InferenceClient(
        base_url="https://router.huggingface.co",
        api_key=api_keys[current_api_key],
        # bill_to="BrockUniversity",
    )

    class HuggingFaceLLM(LLM):

        def _call(self, prompt: str, stop=None) -> str:
            nonlocal current_api_key, client, limited_keys

            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[{
                        "role": "user",
                        "content": prompt
                    }],
                    max_tokens=LLM_MAP.get("max_tokens", 500),
                    temperature=LLM_MAP.get("temperature", 0.7),
                )
                return response.choices[0].message.content.strip()

            except Exception as e:
                error_str = str(e)
                cprint(f"HuggingFace Error: {error_str}", 'red')
                # Check for various error conditions
                is_rate_limit = "429" in error_str
                is_quota_exceeded = any(term in error_str.lower() for term in [
                    "quota", "limit", "usage limit", "monthly limit",
                    "free limit"
                ])
                is_payment_required = any(term in error_str for term in [
                    "402", "Payment Required", "payment required", "subscribe",
                    "pre-paid"
                ])
                is_novita_limit = "novita" in error_str.lower() and (
                    "limit" in error_str.lower()
                    or "free" in error_str.lower())

                if is_rate_limit or is_quota_exceeded or is_payment_required or is_novita_limit:
                    cprint(f"Detected limit/payment error, rotating key...",
                           'red')

                    # Mark current key as limited
                    limited_keys.add(current_api_key)
                    # Find next available key (not in limited_keys)
                    original_key = current_api_key
                    attempts = 0

                    while attempts < len(api_keys):
                        # Try next key
                        current_api_key = (current_api_key + 1) % len(api_keys)
                        attempts += 1

                        # If we've tried all keys, clear limited keys and start over
                        if len(limited_keys) >= len(api_keys):
                            cprint(
                                "All keys limited, resetting limited_keys and trying again...",
                                'yellow')
                            limited_keys.clear()
                            # Use original key as fallback
                            current_api_key = original_key
                            break

                        # If this key is not limited, use it
                        if current_api_key not in limited_keys:
                            break

                    # Recreate client with new API key
                    client = InferenceClient(
                        base_url="https://router.huggingface.co",
                        api_key=api_keys[current_api_key],
                    )

                    # Retry the call with new key
                    return self._call(prompt, stop)

                # For other errors, return error message
                return f"Error: {error_str}"

        @property
        def _llm_type(self) -> str:
            return "huggingface_inference_llm"

    cprint(f"HuggingFace client created with model: {model}", 'light_green')
    return HuggingFaceLLM(), model


def create_ollama_client(model: str = "default"):
    if model == 'default':
        model = LLM_MAP['ollama']['default']

    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    class OllamaLLM(LLM):

        def _call(self, prompt, stop=None):
            url = os.getenv("OLLAMA_API_URL", "http://localhost:11434/v1/chat/completions")
            headers = {
                "Authorization": f"bearer {LLM_MAP['ollama']['api_keys'][0]}",
                "Content-Type": "application/json"
            }
            payload = {
                "model": model,
                "messages": [{
                    "role": "user",
                    "content": prompt
                }],
                "max_tokens": LLM_MAP["max_tokens"],
                "temperature": LLM_MAP["temperature"],
            }

            try:
                resp = requests.post(url,
                                     headers=headers,
                                     json=payload,
                                     verify=False)

                if resp.status_code != 200:
                    raise ValueError(
                        f"API request failed with status code {resp.status_code}"
                    )

                response_data = resp.json()

                # Check if response contains valid choices
                if "choices" not in response_data or not response_data[
                        "choices"]:
                    raise ValueError("Invalid model or empty response.")

                raw_output = response_data["choices"][0].get(
                    "message", {}).get("content", "No response content found.")

                # Post-process to get only the final answer
                match = re.search(r"(?i)^Answer:\s*(.+)$", raw_output.strip(),
                                  re.MULTILINE)
                return match.group(1).strip() if match else raw_output.strip()

            except Exception as e:
                # Print or log the error
                cprint(f"Error occurred: {str(e)}", 'red')
                return "Error: The model name or API request is invalid."

        @property
        def _llm_type(self):
            return "ollama_llm"

    cprint(f"Ollama model loaded: {model}", 'light_green')
    return OllamaLLM(), model


def create_openai_client(model: str = "default"):
    if model == 'default':
        model = LLM_MAP['openai']['default']
    client = OpenAI(api_key=LLM_MAP['openai']['api_keys'][0])

    class ChatGPTLLM(LLM):

        def _call(self, prompt, stop=None, model=model):
            messages = [{"role": "user", "content": prompt}]
            try:
                kwargs = {}
                effort = LLM_MAP.get("reasoning_effort")
                if effort and "gpt-5" in model:
                    kwargs["reasoning_effort"] = effort

                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=LLM_MAP["max_tokens"],
                    temperature=LLM_MAP["temperature"],
                    **kwargs)

                if not response.choices:
                    raise ValueError("Invalid model or empty response.")

                return response.choices[0].message.content
            except Exception as e:
                # Print or log the error
                cprint(f"Error occurred: {str(e)}", 'red')
                if "429" in str(e):
                    cprint("Rate limit exceeded, retrying in 30 seconds...",
                           'yellow')
                    time.sleep(30)
                    return self._call(prompt, stop)
                return "Error: The model name or API request is invalid."

        @property
        def _llm_type(self):
            return "chatgpt_llm"

    cprint(f"OpenAI model loaded: {model}", 'light_green')
    return ChatGPTLLM(), model


def create_openrouter_client(model: str = "default"):

    if model == "default":
        model = LLM_MAP["openrouter"]["default"]

    # Spread parallel shards across the configured keys (round-robin by shard
    # id) so concurrent workers do not all bill and rate-limit one key.
    # Unsharded runs keep using the first key exactly as before.
    _keys = LLM_MAP['openrouter']['api_keys']
    if not _keys:
        raise ValueError("No api_keys for OpenRouter are defined.")
    _key_index = int(os.environ.get('REGLAR_SHARD_ID', 0) or 0) % len(_keys)

    client = OpenAI(api_key=_keys[_key_index],
                    base_url="https://openrouter.ai/api/v1")

    class OpenRouterLLM(LLM):

        def _call(self, prompt, stop=None, model=model):

            messages = [{"role": "user", "content": prompt}]

            try:
                kwargs = {}
                effort = LLM_MAP.get("reasoning_effort")
                if effort and "gpt-5" in model:
                    kwargs["reasoning_effort"] = effort

                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=LLM_MAP["max_tokens"],
                    temperature=LLM_MAP["temperature"],
                    **kwargs)

                if not response.choices:
                    raise ValueError("Empty response from OpenRouter.")

                content = response.choices[0].message.content
                # Reasoning models (gpt-5-*) return null content when the
                # token budget is spent on reasoning. Without this guard the
                # caller stringifies None and records the literal answer
                # "None" — a silent corruption rather than a visible error.
                if content is None or not str(content).strip():
                    finish = getattr(response.choices[0], "finish_reason", "?")
                    cprint(
                        f"Empty content from {model} (finish_reason={finish}); "
                        f"retrying once with a larger budget.", "yellow")
                    retry = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        max_tokens=max(LLM_MAP["max_tokens"] * 4, 2048),
                        temperature=LLM_MAP["temperature"],
                        **kwargs)
                    content = (retry.choices[0].message.content
                               if retry.choices else None)
                    if content is None or not str(content).strip():
                        return "Error: empty response content."

                return content

            except Exception as e:

                cprint(f"Error occurred: {str(e)}", "red")

                if "429" in str(e):
                    cprint("Rate limit exceeded, retrying in 30 seconds...",
                           "yellow")
                    time.sleep(30)
                    return self._call(prompt, stop)

                return "Error: Invalid model or API request."

        @property
        def _llm_type(self):
            return "openrouter_llm"

    cprint(f"OpenRouter model loaded: {model}", "light_green")

    return OpenRouterLLM(), model


def create_claude_cli_client(model: str = "default"):
    """Reader backed by the local Claude Code CLI (subscription-billed).

    EXPLORATORY USE ONLY — it remains a different serving stack from the API
    readers, so never mix `claude_cli` and `openrouter` results inside one
    comparison.

    Thinking budget is set by `CLAUDE_CLI_THINKING` (default 2000). Counter-
    intuitively, do NOT set it to 0: with no thinking budget the model
    deliberates inside its ANSWER, returning multi-paragraph explanations
    where the task wants a span, which destroys EM/F1. With a budget the
    deliberation goes to thinking tokens and the answer comes back terse.
    Measured on a context-lacking question: budget 0 -> 208-token essay;
    budget 2000 -> "Information not provided in the given context."

    The prompt goes over stdin (contexts run to thousands of tokens, past
    safe argv limits). `--system-prompt` plus
    `--exclude-dynamic-system-prompt-sections` strips Claude Code's own agent
    preamble so the model sees only our prompt; tools are disabled so it cannot
    take actions.
    """
    if model == "default":
        model = LLM_MAP["claude_cli"]["default"]

    # Provider-specific system prompt. With thinking disabled this model
    # otherwise reasons in its OUTPUT — it returned multi-paragraph
    # explanations where the task wants a span, which would destroy EM/F1.
    # The API providers get no system prompt (everything is in the user
    # message), so this is one more reason claude_cli results are not
    # interchangeable with theirs. The task instructions themselves still
    # come from Prompts/RAG/prompt.txt; this only enforces output shape.
    # claude_cli exists so exploration is cheap; its worth depends entirely on
    # whether a conclusion drawn with it survives the API run. It is never a
    # source of reported results.
    _COMMON = (
        "You are an extractive question-answering engine.\n"
        "Output ONLY the final answer span. Obey these rules absolutely:\n"
        "- No explanation, no reasoning, no preamble, no restating the "
        "question, no mention of documents or context.\n"
        "- For yes/no questions output exactly 'yes' or 'no'.\n"
        "- Always commit to a best answer. Never say you cannot determine it, "
        "never say information is missing, never output 'Unknown'.\n"
        "Your entire response is parsed as the answer string.")

    _MODE_RULES = {
        "gpt": (
            "- Answer with the span from the context that answers the "
            "question. Prefer the shortest form, but keep the phrasing as it "
            "appears in the source rather than paraphrasing or abbreviating "
            "it.\n"
            "- Do not add qualifiers the question did not ask for, but do not "
            "strip words that are part of the name or phrase itself.\n"
            "- Never exceed 20 words."),
    }
    _MODE = os.environ.get("CLAUDE_CLI_MODE", "gpt").strip().lower()
    if _MODE not in _MODE_RULES:
        raise ValueError(f"CLAUDE_CLI_MODE must be one of "
                         f"{sorted(_MODE_RULES)}, got {_MODE!r}")
    _rules = _MODE_RULES[_MODE]
    _READER_SYSTEM = (_COMMON.split("Your entire response")[0]
                      + _rules + "\n"
                      + "Your entire response is parsed as the answer string.")

    _TIMEOUT = int(os.environ.get("CLAUDE_CLI_TIMEOUT", "180"))

    class ClaudeCLILLM(LLM):

        def _call(self, prompt, stop=None, model=model):
            cmd = [
                "claude", "-p", "--model", model,
                "--output-format", "json",
                "--system-prompt", _READER_SYSTEM,
                "--exclude-dynamic-system-prompt-sections",
                "--disallowed-tools",
                "Bash,Read,Write,Edit,Glob,Grep,WebFetch,WebSearch,Task",
            ]
            env = dict(os.environ)
            env["MAX_THINKING_TOKENS"] = os.environ.get(
                "CLAUDE_CLI_THINKING", "2000")

            for attempt in range(3):
                try:
                    proc = subprocess.run(cmd,
                                          input=prompt,
                                          capture_output=True,
                                          text=True,
                                          timeout=_TIMEOUT,
                                          env=env)
                    if proc.returncode != 0:
                        raise RuntimeError(
                            (proc.stderr or "claude cli failed")[:200])

                    payload = json.loads(proc.stdout)
                    if payload.get("is_error"):
                        raise RuntimeError(str(payload.get("result"))[:200])

                    # Stash usage so the caller can record real token counts
                    # instead of re-estimating them with a foreign tokenizer.
                    usage = payload.get("usage", {}) or {}
                    self.__dict__["last_usage"] = {
                        "input_tokens": usage.get("input_tokens", 0),
                        "output_tokens": usage.get("output_tokens", 0),
                        "reported_cost": payload.get("total_cost_usd", 0.0),
                    }
                    return (payload.get("result") or "").strip()

                except subprocess.TimeoutExpired:
                    cprint(f"Claude CLI timeout (attempt {attempt + 1}/3)",
                           "yellow")
                except Exception as e:
                    cprint(f"Claude CLI error: {str(e)[:150]}", "red")
                    time.sleep(2 * (attempt + 1))

            return "Error: Claude CLI call failed."

        @property
        def _llm_type(self):
            return "claude_cli_llm"

    cprint(f"Claude CLI model loaded: {model}", "light_green")

    return ClaudeCLILLM(), model


def create_gemini_client(model='gemini-2.0-flash'):
    if model == 'default':
        model = LLM_MAP['gemini']['default']

    api_keys = LLM_MAP['gemini']['api_keys']
    if not api_keys:
        raise ValueError(
            "No api_keys for Gemini are defined in constants file.")

    current_api_key = 0

    client = genai.Client(api_key=api_keys[current_api_key])

    class GeminiLLM(LLM):

        def _call(self, prompt, stop=None):
            nonlocal current_api_key, client
            time.sleep(2.5)

            try:
                # New client API: use client.models.generate_content
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        max_output_tokens=LLM_MAP["max_tokens"],
                        temperature=LLM_MAP["temperature"],
                        # You’ll need to update safety settings to the new schema if you want them
                    ),
                )

                # The response structure is also a bit different in the new SDK.
                # Often you’ll get text via a helper like:
                text = ""
                for part in response.candidates[0].content.parts:
                    if hasattr(part, "text"):
                        text += part.text

                return text.strip()

            except Exception as e:
                cprint(f"Gemini Error: {str(e)}", 'red')
                if "429" in str(e):
                    cprint("Rate limit exceeded, rotating key...", 'yellow')
                    current_api_key = (current_api_key + 1) % len(api_keys)
                    client = genai.Client(api_key=api_keys[current_api_key])
                    time.sleep(30)
                    return self._call(prompt, stop)
                return f"Error: {str(e)}"

        @property
        def _llm_type(self):
            return "gemini_llm"

    cprint(f"Gemini model loaded: {model}", 'light_green')
    return GeminiLLM(), model
