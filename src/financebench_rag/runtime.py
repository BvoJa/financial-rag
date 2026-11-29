"""Local model integrations and bounded structured generation."""

import json
import os
import urllib.request
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ollama import Client
from tokenizers import Tokenizer

from .common import canonical_model_show, file_hash, fingerprint, write_json
from .data import download

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
EMBED_MODEL = "qwen3-embedding:0.6b"
GEN_MODEL = "qwen3.5:4b"
NUM_CTX = 16384
NUM_PREDICT = 1024
EVAL_NUM_PREDICT = 4096
QUERY_INSTRUCTION = "Instruct: Given a financial question, retrieve relevant passages from financial reports that answer the question.\nQuery: "
TOKENIZER_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
TOKENIZER_URL = f"https://huggingface.co/Qwen/Qwen3.5-4B/resolve/{TOKENIZER_REVISION}/tokenizer.json"


class FinancialEmbeddings(OllamaEmbeddings):
    def embed_query(self, text):
        return super().embed_query(QUERY_INSTRUCTION + text)


def embeddings():
    return FinancialEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL,
                               num_ctx=8192, keep_alive=-1, client_kwargs={"timeout": 600})


def chat(num_predict=NUM_PREDICT):
    return ChatOllama(model=GEN_MODEL, base_url=OLLAMA_URL, temperature=0,
                      seed=42, num_ctx=NUM_CTX, num_predict=num_predict,
                      num_thread=int(os.environ.get("RAG_CPU_THREADS", "4")),
                      reasoning=False, keep_alive=-1, repeat_penalty=1.0,
                      client_kwargs={"timeout": 600})


def model_identity():
    client = Client(host=OLLAMA_URL, timeout=120)
    installed = {m.model: m for m in client.list().models}
    identities = {}
    for name, bounds in ((EMBED_MODEL, (500_000_000, 800_000_000)),
                         (GEN_MODEL, (3_500_000_000, 5_000_000_000))):
        if name not in installed:
            raise ValueError(f"Required local model missing. Run: ollama pull {name}")
        info = canonical_model_show(client.show(name).model_dump(mode="json", by_alias=True))
        count = info["model_info"].get("general.parameter_count", 0)
        if not bounds[0] <= count <= bounds[1]:
            raise ValueError(f"Unexpected parameter count for {name}: {count}")
        if name == GEN_MODEL and not info["details"]["quantization_level"].startswith("Q4"):
            raise ValueError("Generation requires 4-bit Qwen3.5-4B; refusing model substitution")
        identities[name] = {"digest": installed[name].digest, "show": info}
    with urllib.request.urlopen(OLLAMA_URL + "/api/version", timeout=30) as response:
        version = json.load(response)
    return {"server": version, "models": identities}


class StructuredModel:
    def __init__(self, cache_dir):
        path = Path(cache_dir) / "qwen35-tokenizer.json"
        if not path.exists():
            download(TOKENIZER_URL, path)
        self.tokenizer = Tokenizer.from_file(str(path))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.tokenizer_sha256 = file_hash(path)
        self.llm = chat()
        self.failure_dir = Path(cache_dir).parent / "generation_failures"

    def token_count(self, prompt):
        # Reserve chat-template overhead; the content tokenizer matches the generation model.
        return 256 + sum(len(self.tokenizer.encode(m.content, add_special_tokens=False).ids)
                         for m in prompt.to_messages())

    def fits(self, prompt, num_predict=NUM_PREDICT):
        return self.token_count(prompt) + num_predict <= NUM_CTX

    def invoke(self, prompt, schema, num_predict=NUM_PREDICT):
        if not self.fits(prompt, num_predict):
            raise ValueError("Prompt exceeds context budget; refusing silent Ollama truncation")
        llm = self.llm if num_predict == NUM_PREDICT else chat(num_predict)
        output = llm.with_structured_output(schema, method="json_schema", include_raw=True).invoke(prompt)
        raw = output["raw"]
        metadata = raw.response_metadata
        if metadata.get("done_reason") == "length" or output.get("parsing_error") or output.get("parsed") is None:
            write_json(self.failure_dir / (fingerprint(prompt.to_string()) + ".json"),
                       {"schema": schema.__name__, "prompt": prompt.to_string(), "raw_content": raw.content,
                        "response_metadata": metadata, "num_predict": num_predict})
        if metadata.get("done_reason") == "length":
            raise ValueError(f"Generation exhausted {num_predict} tokens")
        if output.get("parsing_error") or output.get("parsed") is None:
            raise ValueError(f"Invalid structured response: {raw.content!r}")
        return output["parsed"], metadata


def evidence_prompt(question):
    # This function is evaluation-only. Generation never calls it.
    return json.dumps({"question": question["question"], "gold_answer": question["answer"],
                       "supporting_evidence": [{"doc_id": e["doc_name"],
                                                "page_index": e["evidence_page_num"],
                                                "text": e["evidence_text"]}
                                               for e in question["evidence"]]}, ensure_ascii=False)


def prompt_template(system, schema):
    # Ollama's schema constrains decoding; the model also needs the field definitions in its prompt.
    system += "\n\nReturn only JSON matching this schema. Keep explanations concise.\n" + json.dumps(schema.model_json_schema())
    return ChatPromptTemplate.from_messages([("system", "{instructions}"), ("human", "{payload}")]).partial(instructions=system)
