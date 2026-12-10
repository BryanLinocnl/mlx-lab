"""Executor local ou via SSH. O processo de treino sobrevive ao fechamento do painel."""
import copy
import base64
import io
import random
import urllib.parse
import urllib.request
import collections
import contextlib
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
import unicodedata
from pathlib import Path

HOME = Path(os.environ.get("MLX_LAB_HOME", Path.home() / ".mlx-lab"))
ENGINE = "conversa-softmax-v1"
# O playground lê isto para decidir o que mostrar. Um motor novo (generativo,
# imagem, áudio) só precisa declarar o que aceita e devolver "parts" no generate.
CAPABILITIES = {
    ENGINE: dict(
        kind="Classificador de respostas",
        summary="Escolhe, entre as respostas vistas no treino, a mais provável para a pergunta.",
        input=["text"], output=["text"],
        system=False, tools=False, multiturn=False, structured=False, code_execution=False,
        sampling=["temperature", "seed", "top_k", "max_output_tokens", "stop"],
    ),
}
EXAMPLES = [
    ("Oi", "Olá! Como posso ajudar?"), ("Bom dia", "Olá! Como posso ajudar?"),
    ("Olá, tudo bem?", "Olá! Como posso ajudar?"), ("Preciso de ajuda", "Qual é a sua dúvida?"),
    ("Pode me ajudar?", "Qual é a sua dúvida?"), ("Tenho uma dúvida", "Qual é a sua dúvida?"),
    ("Obrigado", "De nada!"), ("Valeu pela ajuda", "De nada!"),
    ("Tchau", "Até a próxima!"), ("Até amanhã", "Até a próxima!"),
]


def save(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def load(path):
    return json.loads(path.read_text())


def catalog():
    HOME.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(HOME / "projects.db")
    db.execute("CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, path TEXT UNIQUE NOT NULL)")
    return db


def locate(project_id):
    with catalog() as db:
        row = db.execute("SELECT path FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        raise ValueError("Projeto desconhecido.")
    return Path(row[0])


def lexical_words(text, version=1):
    text = text.casefold()
    if version == 2:
        text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return re.findall(r"\w+", text)


def features(text, version=1):
    words = lexical_words(text, version)
    result = collections.Counter(["<bias>"] + words)
    if version == 2:
        for word in words:
            padded = "^" + word + "$"
            for n in (3, 4):
                for i in range(len(padded)-n+1):
                    result["c:" + padded[i:i+n]] += 0.25
        for a, b in zip(words, words[1:]):
            result["b:" + a + " " + b] += 0.5
    return result


def logits(weights, words):
    return [sum(row.get(w, 0) * n for w, n in words.items()) for row in weights]


def softmax(values):
    peak = max(values)
    probs = [math.exp(x - peak) for x in values]
    total = sum(probs)
    return [p / total for p in probs]


def scores(weights, words):
    logits = [sum(row.get(w, 0) * n for w, n in words.items()) for row in weights]
    peak = max(logits)
    probs = [math.exp(x - peak) for x in logits]
    total = sum(probs)
    return [p / total for p in probs]


PAIR_KEYS = [("pergunta", "resposta"), ("prompt", "response"), ("prompt", "completion"),
             ("question", "answer"), ("instruction", "output"), ("input", "output"),
             ("query", "response"), ("text", "label"), ("sentence", "label"),
             ("problem", "solution"), ("query", "answer"), ("question", "response"), ("instruction", "response"), ("texto", "rotulo"), ("texto", "classe"), ("texto", "categoria"), ("text", "intent")]


def pair_of(record, conversational=False):
    """Aceita os formatos mais comuns do Hugging Face e devolve (entrada, saída)."""
    if not isinstance(record, dict):
        raise ValueError()
    for turns_key in ("messages", "conversations"):
        turns = record.get(turns_key)
        if isinstance(turns, list):
            role = lambda t: str(t.get("role", t.get("from", ""))).lower()
            text = lambda t: t.get("content", t.get("value"))
            if conversational:
                normalized = []
                roles = {"user":"user", "human":"user", "assistant":"assistant", "gpt":"assistant", "bot":"assistant", "system":"system"}
                for t in turns:
                    if not isinstance(t, dict) or role(t) not in roles or not isinstance(text(t), str):
                        raise ValueError("Turno incompatível")
                    r, content = roles[role(t)], text(t)
                    if not content.strip():
                        if r == "system":
                            continue
                        raise ValueError("Turno vazio")
                    if r == "system" and normalized:
                        raise ValueError("Sistema fora do início da conversa")
                    normalized.append(dict(role=r, content=content))
                end = next((i for i in range(len(normalized)-1, 0, -1)
                            if normalized[i]["role"] == "assistant" and normalized[i-1]["role"] == "user"), None)
                if end is None:
                    raise ValueError("Conversa sem resposta")
                return normalized[:end], normalized[end]["content"]

            users = [i for i, t in enumerate(turns) if isinstance(t, dict) and role(t) in ("user", "human")]
            for i in users:
                nxt = next((t for t in turns[i + 1:] if isinstance(t, dict) and role(t) in ("assistant", "gpt", "bot")), None)
                if nxt:
                    return text(turns[i]), text(nxt)
            raise ValueError()
    for q, r in PAIR_KEYS:
        if q in record and r in record:
            question, answer = record[q], record[r]
            if q == "instruction" and isinstance(record.get("input"), str) and record["input"].strip():
                question = question + "\n\n" + record["input"]
            if isinstance(answer, (int, bool)):
                answer = str(answer)
            return question, answer
    raise ValueError()


def read_pairs(raw, conversational=False):
    return read_pairs_stream(io.StringIO(raw), allow_demo=True, conversational=conversational)


class Pairs(list):
    """Lista de exemplos com a contagem de registros descartados na importação."""
    skipped = 0


MAX_SKIPPED = 0.10


def read_pairs_stream(stream, allow_demo=False, conversational=False):
    first = stream.read(1)
    while first and first.isspace():
        first = stream.read(1)
    if not first:
        if allow_demo:
            return EXAMPLES
        raise ValueError("Dataset vazio.")
    stream.seek(0)
    if first == "[":
        try:
            records = enumerate(json.load(stream), 1)
        except json.JSONDecodeError:
            raise ValueError("JSON inválido.") from None
    else:
        def lines():
            for index, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        yield index, json.loads(line)
                    except json.JSONDecodeError:
                        yield index, None
        records = lines()
    pairs, skipped, first_bad, total = Pairs(), 0, None, 0
    for index, record in records:
        total += 1
        try:
            pair = pair_of(record, conversational)
            q, a = pair
            if not ((isinstance(q, str) and q.strip() or conversational and isinstance(q, list) and q) and isinstance(a, str) and a.strip()):
                raise ValueError()
            pairs.append(pair)
        except (KeyError, ValueError, TypeError, AttributeError):
            # Registros isolados quebrados não derrubam o dataset; muitos indicam formato errado.
            skipped += 1
            first_bad = first_bad or index
    if not pairs and not skipped:
        raise ValueError("Dataset vazio.")
    if skipped > total * MAX_SKIPPED:
        raise ValueError(f"{skipped} de {total} registros incompatíveis (o primeiro é o {first_bad}). Use pergunta/resposta, "
                         "prompt/response, question/answer, problem/solution, instruction/output, text/label ou messages.")
    pairs.skipped = skipped
    return pairs


def upload_dir(root, token):
    if not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{32}", token):
        raise ValueError("Identificador de envio inválido.")
    p = root / (".mlx-upload-" + token)
    if p.is_symlink() or not p.is_dir():
        raise ValueError("Envio não encontrado.")
    return p


def project_root(value, create=False):
    root = Path(value).expanduser()
    if not root.is_absolute():
        raise ValueError("Informe um caminho absoluto no executor.")
    try:
        if create:
            root.mkdir(parents=True, exist_ok=True)
        if not root.is_dir():
            raise ValueError("O caminho não é uma pasta existente no executor.")
    except OSError as exc:
        raise ValueError(f"Não foi possível criar a pasta {root}: {exc.strerror}") from exc
    return root


def upload_action(req):
    root = project_root(req["root"], create=req["action"] == "upload_begin")
    if req["action"] == "upload_begin":
        size = req["size"]
        if type(size) is not int or size <= 0:
            raise ValueError("Arquivo vazio ou tamanho inválido.")
        if size > shutil.disk_usage(root).free:
            raise ValueError("Espaço insuficiente no destino.")
        token = uuid.uuid4().hex
        p = root / (".mlx-upload-" + token)
        p.mkdir(mode=0o700)
        save(p / "manifest.json", {"size": size})
        (p / "data").touch(exist_ok=False)
        return {"upload": token}
    p = upload_dir(root, req["upload"])
    if req["action"] == "upload_cancel":
        (p / "data").unlink()
        (p / "manifest.json").unlink()
        p.rmdir()
        return {"ok": True}
    data = base64.b64decode(req["data"], validate=True)
    size = load(p / "manifest.json")["size"]
    with (p / "data").open("ab") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        offset = f.tell()
        if req["offset"] != offset or offset + len(data) > size:
            raise ValueError("Segmento de arquivo fora de ordem ou incompleto.")
        f.write(data)
    return {"received": offset + len(data)}


def uploaded_file(root, token):
    p = upload_dir(root, token)
    f = p / "data"
    if f.stat().st_size != load(p / "manifest.json")["size"]:
        raise ValueError("O envio do arquivo ainda não terminou.")
    return f


def hub_address(url):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname != "huggingface.co" or parsed.netloc != "huggingface.co":
        raise ValueError("Informe um link HTTPS público de huggingface.co.")
    return parsed.path.strip("/")


class HubRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urllib.parse.urlsplit(newurl)
        host = url.hostname or ""
        if url.scheme != "https" or not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))):
            raise ValueError("Redirecionamento externo ao Hugging Face.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def hub_read(url):
    with urllib.request.build_opener(HubRedirect()).open(url, timeout=10) as response:
        data = response.read()
    return data.decode("utf-8-sig")


def hub_resolve(url, dataset):
    path = hub_address(url)
    prefix = "datasets/" if path.startswith("datasets/") else ""
    parts = path.removeprefix(prefix).rstrip("/").split("/")
    if len(parts) < 2 or any(part in ("", ".", "..") for part in parts):
        raise ValueError("Informe o repositório ou o link do arquivo.")
    repo = "/".join(parts[:2])
    if len(parts) == 2:
        kind = "datasets" if prefix else "models"
        info = json.loads(hub_read(f"https://huggingface.co/api/{kind}/{repo}"))
        suffix = (".jsonl", ".json", ".parquet") if dataset else ("checkpoint.json",)
        files = [f["rfilename"] for f in info["siblings"] if f["rfilename"].endswith(suffix)]
        if dataset and len(files) > 1:
            train = [f for f in files if re.search(r"(?:^|/|[-_])train(?:[-_.]|$)", f, re.I)]
            if len(train) == 1:
                files = train
        if len(files) != 1:
            if dataset:
                choices = ", ".join(files[:10])
                raise ValueError("Selecione o arquivo específico do dataset (idioma ou divisão). "
                                 + ("Arquivos disponíveis: " + choices if choices else "Nenhum JSONL, JSON ou Parquet encontrado."))
            raise ValueError("Cole o link do checkpoint.json específico.")
        resource = info["sha"] + "/" + urllib.parse.quote(files[0])
    elif len(parts) >= 5 and parts[2] in ("resolve", "blob", "raw"):
        resource = "/".join(parts[3:])
    else:
        raise ValueError("Abra o arquivo no Hugging Face e copie o link.")
    return f"https://huggingface.co/{prefix}{repo}/resolve/{resource}"


def hub_file(url, dataset):
    return hub_read(hub_resolve(url, dataset))


def hub_pairs(url, root, conversational=False):
    with tempfile.TemporaryDirectory(prefix=".mlx-import-", dir=root) as tmp:
        target = Path(tmp) / "dataset"
        with urllib.request.build_opener(HubRedirect()).open(hub_resolve(url, True), timeout=60) as response, target.open("wb") as f:
            shutil.copyfileobj(response, f, length=1024*1024)
        return file_pairs(target, root, conversational)


def file_pairs(path, root, conversational=False):
    with path.open("rb") as f:
        parquet = f.read(4) == b"PAR1"
    if not parquet:
        with path.open(encoding="utf-8-sig") as f:
            return read_pairs_stream(f, conversational=conversational)
    # Leitor em ambiente isolado, sem instalar o runtime de treino inteiro.
    HOME.mkdir(parents=True, exist_ok=True)
    env = HOME / "parquet-v1"
    python = env / "bin/python"
    with (HOME / ".parquet-install.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if not (env / ".ready").exists():
            if not python.exists():
                subprocess.run([sys.executable, "-m", "venv", str(env)], check=True,
                               stdout=sys.stderr)
            subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check",
                            "pyarrow"], check=True, stdout=sys.stderr)
            (env / ".ready").touch()
    code = """import json, sys
import pyarrow.parquet as pq
for batch in pq.ParquetFile(sys.argv[1]).iter_batches(batch_size=512):
    for row in batch.to_pylist():
        print(json.dumps(row, ensure_ascii=False, default=str))
"""
    with tempfile.TemporaryFile(dir=root) as converted:
        subprocess.run([str(python), "-c", code, str(path)], stdout=converted, check=True)
        converted.seek(0)
        with io.TextIOWrapper(converted, encoding="utf-8") as f:
            return read_pairs_stream(f, conversational=conversational)


def split_validation(pairs):
    groups = collections.defaultdict(list)
    seen = {}
    for question, answer in pairs:
        key = " ".join(question.casefold().split())
        if key in seen:
            if seen[key] != answer:
                raise ValueError("Há uma pergunta com respostas conflitantes no dataset.")
            continue
        seen[key] = answer
        groups[answer].append((question, answer))
    rng = random.Random(42)
    training, validation = [], []
    for group in groups.values():
        rng.shuffle(group)
        count = max(1, len(group) // 5) if len(group) > 1 else 0
        validation.extend(group[:count])
        training.extend(group[count:])
    if not validation:
        raise ValueError("Para validar, inclua duas perguntas distintas com a mesma resposta.")
    rng.shuffle(training)
    return training, validation


LLM = "transformer-causal-v1"
CAPABILITIES[LLM] = dict(kind="Transformer gerador de texto",
    summary="Prevê o próximo token a partir da conversa e dos pesos aprendidos.",
    input=["text"], output=["text"], system=True, multiturn=True, tools=False,
    structured=False, code_execution=False, sampling=CAPABILITIES[ENGINE]["sampling"] + ["repetition_penalty"])


def llm_python():
    """Provisiona o runtime isolado apenas para projetos generativos."""
    env = HOME / "llm-v1"
    python = env / "bin/python"
    with (HOME / ".llm-install.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if not (env / ".ready").exists():
            if not python.exists():
                subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)
            pip = [str(python), "-m", "pip", "install", "--disable-pip-version-check"]
            if platform.system() == "Linux":
                subprocess.run(pip + ["--index-url", "https://download.pytorch.org/whl/cpu",
                                      "torch>=2.6,<3"], check=True, stdout=sys.stderr)
            subprocess.run(pip + ["torch>=2.6,<3", "transformers==4.57.6", "peft==0.18.1"],
                           check=True, stdout=sys.stderr)
            (env / ".ready").touch()
    return python


def pair_key(pair):
    return json.dumps(pair, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def expand_thread(pair):
    question, answer = pair
    if isinstance(question, str):
        yield question, answer
        return
    turns = question + [dict(role="assistant", content=answer)]
    for i, turn in enumerate(turns):
        if i and turn["role"] == "assistant" and turns[i-1]["role"] == "user":
            prefix = turns[:i]
            yield (prefix[0]["content"] if len(prefix) == 1 else prefix), turn["content"]


# Arquiteturas para treino do zero. params ≈ 12·camadas·dim² + vocab·dim.
LLM_SIZES = {
    "teste":   dict(label="Teste · 0,4 M", n_layer=2,  n_embd=96,  n_head=4,  vocab=1024),
    "pequeno": dict(label="Pequeno · 7 M", n_layer=6,  n_embd=256, n_head=8,  vocab=8192),
    "medio":   dict(label="Médio · 34 M",  n_layer=8,  n_embd=512, n_head=8,  vocab=16384),
    "grande":  dict(label="Grande · 98 M", n_layer=12, n_embd=768, n_head=12, vocab=16384),
}
MAX_VALIDATION = 256


def llm_data(pairs, auto, limit=None, max_valid=None):
    # Split before expanding turns, so a thread stays on one side.
    pairs = list({pair_key(p): p for p in pairs}.values())
    random.Random(42).shuffle(pairs)
    if limit:
        pairs = pairs[:limit]
    if auto and len(pairs) < 2:
        raise ValueError("Inclua duas conversas distintas para validar o aprendizado.")
    # Validação fixa e pequena: medida 4× por época, não pode custar mais que o treino.
    n = min(max_valid or MAX_VALIDATION, max(1, len(pairs) // 5)) if auto else 0
    def expand(items):
        return list({pair_key(p): p for row in items for p in expand_thread(row)}.values())
    train = expand(pairs[n:])
    train_keys = {pair_key(p) for p in train}
    valid = [p for p in expand(pairs[:n]) if pair_key(p) not in train_keys]
    if not train or auto and not valid:
        raise ValueError("Dataset sem exemplos distintos suficientes para treino e validação.")
    return train, valid


def hub_model_params(repo):
    info = json.loads(hub_read(f"https://huggingface.co/api/models/{repo}"))
    return (info.get("safetensors") or {}).get("total")


def int_option(req, key, low, high, default=None):
    value = req.get(key)
    if value in (None, ""):
        return default
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"Valor inválido para {key}: use um inteiro entre {low} e {high}.")
    return value


def create_llm(req, pairs, auto, epochs, root, name):
    limit = int_option(req, "max_examples", 2, 10_000_000)
    threads = int_option(req, "threads", 1, os.cpu_count() or 1, min(4, os.cpu_count() or 1))
    size = req.get("size") or "teste"
    if req["mode"] == "train" and size not in LLM_SIZES:
        raise ValueError("Tamanho de modelo desconhecido.")
    base = req.get("model_repo", "").strip().removeprefix("https://huggingface.co/").strip("/")
    parent = None
    if req["mode"] == "adapt":
        if req.get("parent_id"):
            parent = locate(req["parent_id"])
            state = load(parent / "checkpoint.json")
            if state["engine"] != LLM or not state.get("snapshot"):
                raise ValueError("Escolha um gerador com checkpoint treinado.")
        elif not re.fullmatch(r"[\w.-]+/[\w.-]+", base) or any(x in (".", "..") for x in base.split("/")):
            raise ValueError("Informe o repositório público do modelo, por exemplo HuggingFaceTB/SmolLM2-135M-Instruct.")
    elif req["mode"] != "train":
        raise ValueError("Modalidade desconhecida.")
    base_params = dtype = None
    if req["mode"] == "adapt":
        if parent:
            pmeta = load(parent / "project.json")
            base_params, dtype = pmeta.get("base_params"), pmeta.get("dtype")
        else:
            base_params = hub_model_params(base)
        # Em CPUs sem BF16 nativo, FP32 pode ser mais rápido; meça no hardware disponível.
        dtype = dtype or "float32"
        if base_params:
            need = base_params * (2 if dtype == "bfloat16" else 4) * 1.3 + 2 * 2**30
            free = memory_available()
            # Mantém margem para os outros serviços em execução na máquina.
            if free is not None and need > free * 0.7:
                raise ValueError(f"Memória insuficiente com folga: a base precisa de ~{need/2**30:.0f} GiB e o executor "
                                 f"tem {free/2**30:.0f} GiB disponíveis (limite de 70% para não afetar outros serviços).")
    # Em bases de bilhões de parâmetros cada validação custa minutos por exemplo.
    data, valid = llm_data(pairs, auto, limit, 64 if (base_params or 0) > 1e9 else None)
    pid = uuid.uuid4().hex
    p = root / ("mlx-" + pid[:12])
    p.mkdir()
    try:
        if parent:
            # Copia o estado publicado. O filho permanece utilizável se o pai for removido.
            with snapshot_lock(parent, False):
                state = load(parent / "checkpoint.json")
                shutil.copytree(parent / state["snapshot"], p / "seed", ignore=shutil.ignore_patterns("training.pt"))
                if (parent / "base").exists():
                    shutil.copytree(parent / "base", p / "base")
        save(p / "dataset.json", data)
        if valid:
            save(p / "validation.json", valid)
        save(p / "project.json", dict(id=pid, name=name, mode=req["mode"], engine=LLM, task="intent" if categorical_task(pairs) else None,
             auto=auto, total=None if epochs is None else len(data)*epochs, per_epoch=len(data), created=time.time(),
             arch_size=size if req["mode"] == "train" else None, threads=threads, dtype=dtype,
             base_params=base_params, max_examples=limit,
             model_repo=base if not parent else "", base_label=(load(parent/"project.json")["name"] if parent else base),
             dataset_label=req.get("dataset_url") or req.get("dataset_name") or "Conversas de exemplo",
             data_report=dict(source_rows=len(pairs), skipped=getattr(pairs, "skipped", 0), unique_source_rows=len({pair_key(p) for p in pairs}), train=len(data), validation=len(valid), multiturn=sum(isinstance(q,list) for q,_ in data+valid))))
        save(p / "checkpoint.json", dict(engine=LLM, step=0, loss=None))
        with catalog() as db:
            db.execute("INSERT INTO projects VALUES (?,?)", (pid, str(p)))
    except Exception:
        shutil.rmtree(p)
        raise
    return pid


@contextlib.contextmanager
def snapshot_lock(p, exclusive):
    with (p / ".snapshot.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield


def llm_load(p, state, training):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from peft import LoraConfig, PeftModel, get_peft_model
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    meta = load(p / "project.json")
    dtype = getattr(torch, meta.get("dtype") or "float32")
    arch = LLM_SIZES[meta.get("arch_size") or "teste"]
    torch.set_num_threads(max(1, min(int(meta.get("threads") or 4), os.cpu_count() or 1)))
    saved = p / state.get("snapshot", "seed")
    if saved.is_dir():
        tok = AutoTokenizer.from_pretrained(saved)
        if (saved / "adapter_config.json").exists():
            model = AutoModelForCausalLM.from_pretrained(p / "base", use_safetensors=True, dtype=dtype)
            model = PeftModel.from_pretrained(model, saved, is_trainable=training)
        else:
            model = AutoModelForCausalLM.from_pretrained(saved, use_safetensors=True)
    elif meta["mode"] == "adapt":
        if not (p / "base").is_dir():
            base = meta["model_repo"]
            model = AutoModelForCausalLM.from_pretrained(base, use_safetensors=True, dtype=dtype)
            tok = AutoTokenizer.from_pretrained(base, revision=model.config._commit_hash)
            with tempfile.TemporaryDirectory(dir=p) as tmp:
                target = Path(tmp) / "base"
                model.save_pretrained(target)
                tok.save_pretrained(target)
                target.rename(p / "base")
        else:
            model = AutoModelForCausalLM.from_pretrained(p/"base", use_safetensors=True, dtype=dtype)
            tok = AutoTokenizer.from_pretrained(p/"base")
        if training:
            model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules="all-linear"))
    else:
        t = Tokenizer(models.BPE())
        t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        t.decoder = decoders.ByteLevel()
        t.train_from_iterator((text for q,a in load(p/"dataset.json") for text in ([q] if isinstance(q,str) else [m["content"] for m in q]) + [a]),
            trainers.BpeTrainer(vocab_size=arch["vocab"], special_tokens=["<pad>", "<fim>"],
                                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
        tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<fim>", pad_token="<pad>")
        model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=512, n_embd=arch["n_embd"],
            n_head=arch["n_head"], n_layer=arch["n_layer"], bos_token_id=None, eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id, resid_pdrop=0, attn_pdrop=0, embd_pdrop=0))
    if tok.eos_token_id is None:
        raise ValueError("A base precisa de um token de fim de resposta.")
    return model, tok


def prompt_ids(tok, turns):
    if tok.chat_template:
        return tok.apply_chat_template(turns, tokenize=True, add_generation_prompt=True)
    names = {"user":"Usuário", "assistant":"Assistente", "system":"Sistema"}
    prompt = "".join(names[t["role"]] + ": " + t["content"] + "\n" for t in turns) + "Assistente:"
    return tok.encode(prompt, add_special_tokens=False)


def categorical_task(pairs):
    labels = collections.Counter(a for _, a in pairs)
    return (2 <= len(labels) <= 128 and min(labels.values()) >= 2 and
            all(re.fullmatch(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+", a) for a in labels))


def intent_task(meta):
    return meta.get("task") == "intent" or "JuliaRezende521/imob-ai-intent-dataset-pt" in (meta.get("dataset_label") or "")


def context_pair(tok, pair):
    q, a = pair
    turns = [dict(role="user", content=q)] if isinstance(q, str) else q
    prefix = prompt_ids(tok, turns)
    # Ensure every supervised token has a preceding context token.
    if not prefix:
        prefix = [tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id]
    answer = tok.encode(a, add_special_tokens=False) + [tok.eos_token_id]
    return prefix, answer


def response_windows(prefix, answer, context=512):
    """Each answer token (including the genuine EOS) is supervised exactly once.
    Long answers continue using a rolling context, without a fabricated EOS.
    """
    if context < 2 or not prefix or not answer:
        raise ValueError("Contexto ou sequência inválida.")
    history = prefix + answer
    start = len(prefix)
    # First window can hold the whole prompt if it fits; reserve room for response.
    while start < len(history):
        keep = min(start, max(1, context // 2)) if (start >= context or start != len(prefix)) else start
        left = start - keep
        end = min(len(history), left + context)
        ids = history[left:end]
        yield ids, [-100]*keep + history[start:end]
        start = end


def exact_labels(model, tok, valid, context=512):
    """Compare generated whole labels, not teacher-forced tokens."""
    import torch
    hits = 0
    with torch.inference_mode():
        for pair in valid:
            prefix, expected_ids = context_pair(tok, pair)
            prefix = prefix[-max(1, context-32):]
            x = torch.tensor([prefix])
            output = model.generate(input_ids=x, attention_mask=torch.ones_like(x),
                                    max_new_tokens=min(32, context-len(prefix)), do_sample=False,
                                    pad_token_id=tok.eos_token_id)
            actual = tok.decode(output[0, len(prefix):].tolist(), skip_special_tokens=True).strip()
            expected = tok.decode(expected_ids, skip_special_tokens=True).strip()
            hits += actual == expected
    return hits / len(valid)


def live_progress(p, phase, step=None, **details):
    save(p/"progress.json", dict(phase=phase, step=step, updated=time.time(), **details))


def llm_train(p):
    import torch
    torch.manual_seed(42)
    st = load(p/"checkpoint.json")
    meta = load(p/"project.json")
    live_progress(p, "Carregando modelo e adaptador", st["step"])
    model, tok = llm_load(p, st, True)
    opt = torch.optim.AdamW((v for v in model.parameters() if v.requires_grad),
                            lr=0.0003 if meta["mode"] == "adapt" else 0.001)
    if st.get("snapshot"):
        prev = torch.load(p/st["snapshot"]/"training.pt", weights_only=True)
        opt.load_state_dict(prev["optimizer"])
        torch.set_rng_state(prev["rng"])
    st.update(params=sum(v.numel() for v in model.parameters()), vocab=len(tok))

    context = min(512, getattr(model.config, "max_position_embeddings", None) or 512)
    data = load(p/"dataset.json")
    valid = load(p/"validation.json") if meta["auto"] else []
    report = dict(meta.get("data_report") or dict(train=len(data), validation=len(valid)))
    prep = p/"preparation.json"
    if not prep.exists():
        live_progress(p, "Preparando dados", st["step"])
        report.update(context=context, long_examples=0, windows=0, target_tokens=0)
        for pair in data + valid:
            prefix, answer = context_pair(tok, pair)
            report["long_examples"] += len(prefix)+len(answer)>context
            report["target_tokens"] += len(answer)
            report["windows"] += sum(1 for _ in response_windows(prefix, answer, context))
            if (p/".pause").exists():
                return
        save(prep, report)

    large = (meta.get("base_params") or 0) > 1e9

    saved_step = st["step"]

    def report_live(phase, **details):
        # Keep every unsaved sample until the next durable checkpoint.
        pending = [point for point in st.get("history", []) if point[0] > saved_step]
        live_progress(p, phase, st["step"], history=pending, **details)

    def run_example(pair, training):
        prefix, answer = context_pair(tok, pair)
        errors = hits = tokens = 0
        windows = response_windows(prefix, answer, context)
        for i, (ids, labels) in enumerate(windows, 1):
            if training and large:
                report_live("Treinando exemplo", window=i, loss=st.get("loss"), ema=st.get("ema"))
            x, y = torch.tensor([ids]), torch.tensor([labels])
            out = model(input_ids=x, labels=y)
            loss = out.loss
            if not torch.isfinite(loss):
                raise ValueError("Perda não finita durante treino ou validação.")
            count = (y[:,1:] != -100).sum().item()
            if training:
                (loss * (count / len(answer))).backward()
            errors += loss.item()*count
            hits += (out.logits[:,:-1].argmax(-1) == y[:,1:]).sum().item()
            tokens += count
        return errors, hits, tokens

    total = meta["total"]
    exact_task = intent_task(meta)
    def publish(improved):
        # Publica pesos e cursor juntos. Leitores mantêm a versão anterior até a troca.
        report_live("Salvando checkpoint", loss=st.get("loss"), ema=st.get("ema"))
        target = Path(tempfile.mkdtemp(prefix="pesos-", dir=p))
        model.save_pretrained(target)
        tok.save_pretrained(target)
        torch.save(dict(optimizer=opt.state_dict(), rng=torch.get_rng_state()), target/"training.pt")
        with snapshot_lock(p, True):
            st["snapshot"] = target.name
            if improved:
                st["best_snapshot"] = target.name
            st["resume_snapshot"] = target.name
            if st.get("reason") and st.get("best_snapshot"):
                st["snapshot"] = st["best_snapshot"]
            if st.get("ema") is not None:
                record_history(st, st["ema"])

            save(p/"checkpoint.json",st)
            for old in p.glob("pesos-*"):
                if old.name not in (st["snapshot"], st.get("best_snapshot"), st.get("resume_snapshot")):
                    shutil.rmtree(old)

    while not reached_limit(st["step"], total) and not (p/".pause").exists() and not (p/".finish").exists():
        if large or st["step"] == saved_step:
            report_live("Treinando exemplo", loss=st.get("loss"), ema=st.get("ema"))
        model.train()
        opt.zero_grad()
        errors, hit, count = run_example(data[st["step"] % len(data)], True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
        st["step"] += 1
        st["loss"] = errors/count
        st["ema"] = st.get("ema",st["loss"])*0.95 + st["loss"]*0.05
        st["epoch_loss"] = st.get("epoch_loss", 0) + st["loss"]
        st["hits"] = st.get("hits",0) + hit
        st["tokens"] = st.get("tokens",0) + count
        end_epoch = st["step"] % len(data) == 0
        improved = False
        if large or st["step"] == 1 or st["step"] % HISTORY_INTERVAL == 0:
            record_history(st, st["ema"])
            report_live("Treinando", loss=st["loss"], ema=st["ema"])
        check_validation = bool(valid) and validation_due(st["step"], len(data))
        if check_validation:
            report_live("Validando", loss=st["loss"], ema=st["ema"])
            model.eval()
            errors = hits = tokens = 0
            with torch.no_grad():
                for pair in valid:
                    err, hit, count = run_example(pair, False)
                    errors += err
                    hits += hit
                    tokens += count
            val = errors/tokens
            record_validation(st, val, hits/tokens)
        if end_epoch and valid:
            epoch = st["step"]//len(data)
            st.setdefault("evals",[]).append([epoch,st["step"],st["epoch_loss"]/len(data),val,
                                                hits/tokens,st["hits"]/st["tokens"]])
            exact = exact_labels(model, tok, valid, context) if exact_task else None
            if exact_task:
                st.setdefault("exact_evals", []).append([epoch, exact])
                improved = (exact, -val) > (st.get("best_exact", -1), -st.get("best_loss", math.inf))
                significant = (exact > st.get("reference_exact", -1) or
                               (exact == st.get("reference_exact", -1) and
                                val < st.get("reference_loss", math.inf)*(1-MIN_GAIN)))
            else:
                improved = val < st.get("best_loss", math.inf)
                significant = val < st.get("reference_loss", math.inf)*(1-MIN_GAIN)
            if improved:
                st.update(best_loss=val, best_epoch=epoch, best_step=st["step"], best_acc=hits/tokens)
                if exact_task:
                    st["best_exact"] = exact
            if significant:
                st.update(reference_loss=val, stale=0)
                if exact_task:
                    st["reference_exact"] = exact
            else:
                st["stale"] = st.get("stale",0)+1
            update_training_warning(st)
        if end_epoch:
            st.update(epoch_loss=0, hits=0, tokens=0)
        if reached_limit(st["step"], total):
            st.setdefault("reason", f"Limite de {total//len(data)} época(s)")
        if (p/".finish").exists():
            st["reason"] = "Encerrado pelo usuário"
        if not (check_validation or end_epoch or (large and st["step"] == 1) or st["step"] % 32 == 0 or (p/".pause").exists() or st.get("reason")):
            continue
        publish(improved)
        saved_step = st["step"]
        if st.get("reason"):
            break
    if st["step"] != saved_step:
        publish(False)
    if (p/".finish").exists() and not st.get("reason"):
        finish_checkpoint(p, st)


def llm_answer(p, req, emit=None, cancelled=lambda: False):
    import torch
    started = time.perf_counter()
    meta = load(p/"project.json")
    os.environ.setdefault("HF_HOME", str(p.parent / ".mlx-hf-cache"))
    if emit: emit("Carregando o modelo…",0)
    if cancelled(): raise ValueError("Geração interrompida.")
    ensure_inference_memory(meta)
    with snapshot_lock(p, False):
        st = load(p/"checkpoint.json")
        if not inference_ready(p, st):
            raise ValueError("Treino do zero: aguarde o primeiro checkpoint.")
        model, tok = llm_load(p, st, False)
    loaded = time.perf_counter()
    turns = []
    intent = intent_task(load(p/"project.json"))
    tools = normalize_tools(req.get("tools") or []) if not intent else []
    ignored = ["tools"] if req.get("tools") and not tools else []
    messages = req.get("messages", [])
    if intent:
        # O objetivo é classificar uma mensagem isolada, tal como na validação.
        # Não condicionar a categoria anterior nem misturar instruções alheias.
        if len(messages)>1:
            ignored.append("history")
        if req.get("system"):
            ignored.append("system")
        messages = [m for m in messages if m.get("role") == "user"][-1:]
    elif req.get("system"):
        turns.append(dict(role="system",content=req["system"]))
    for m in messages:
        role = m.get("role")
        if role in ("user","assistant","tool"):
            txt, attached = content_text(m.get("content",""))
            if attached:
                raise ValueError("O gerador aceita mensagens de texto.")
            turn = dict(role=role,content=txt)
            if role == "assistant" and m.get("tool_calls"):
                turn["tool_calls"] = [dict(type="function", function=dict(name=c["name"], arguments=c["args"])) for c in m["tool_calls"]]
            if role == "tool":
                turn.update(name=m.get("name"), tool_call_id=m.get("tool_call_id"))
            turns.append(turn)
    if not turns or turns[-1]["role"] not in ("user","tool"):
        raise ValueError("Envie uma pergunta ou o resultado de uma função.")
    s = req.get("settings") or {}
    prefix, tool_protocol = inference_prompt(tok,turns,tools)
    context = min(4096, getattr(model.config,"max_position_embeddings",None) or 512)
    n = min(32 if intent else 2048, max(1,int(s.get("max_output_tokens") or (32 if intent else 512))),context-len(prefix))
    if n < 1:
        raise ValueError(f"A conversa ultrapassou o contexto disponível de {context} tokens. Inicie uma nova conversa.")
    temp = float(s.get("temperature") or 0)
    sample = dict(temperature=temp, top_k=max(1,int(s.get("top_k") or 5))) if temp>0 else {}
    # Padrão 1,2: medido contra loops de frase sem bloquear trechos legítimos (ex.: código).
    rep = 1.0 if intent else min(2.0, max(1.0, float(s.get("repetition_penalty") or 1.2)))
    if s.get("seed") not in ("", None):
        torch.manual_seed(int(s["seed"]))
    model.eval()
    from transformers import TextStreamer, StoppingCriteria, StoppingCriteriaList, StopStringCriteria, LogitsProcessor, LogitsProcessorList
    class Stream(TextStreamer):
        def __init__(self):
            super().__init__(tok, skip_prompt=True, skip_special_tokens=True)
            self.first = None
            self.ids = []
            self.text = ""
            self.last_logits = None
            self.token_probs = []
        def put(self, value):
            if not self.next_tokens_are_prompt:
                if self.first is None:
                    self.first = time.perf_counter()
                selected = value.reshape(-1).tolist()
                self.ids.extend(selected)
                if self.last_logits is not None:
                    for token in selected:
                        self.token_probs.append(float(self.last_logits[0,token].item()))
                    self.last_logits = None
            super().put(value)
        def on_finalized_text(self, text, stream_end=False):
            self.text += text
            if emit:
                emit(self.text if not tools else "", len(self.ids))
    class Capture(LogitsProcessor):
        def __call__(self,input_ids,scores):
            stream.last_logits = scores.detach().float().log_softmax(-1)
            return scores
    class Cancel(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return cancelled()
    stream = Stream()
    criteria = [Cancel()]
    stops = [x for x in s.get("stop",[]) if isinstance(x,str) and x]
    if stops:
        criteria.append(StopStringCriteria(tok, stops))
    gen_start = time.perf_counter()
    with torch.inference_mode():
        ids = torch.tensor([prefix])
        result = model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=n,
                                do_sample=temp>0,repetition_penalty=rep,pad_token_id=tok.eos_token_id,
                                streamer=stream, logits_processor=LogitsProcessorList([Capture()]), stopping_criteria=StoppingCriteriaList(criteria), **sample)
    end = time.perf_counter()
    output = result[0,len(prefix):].tolist()
    text = tok.decode(output,skip_special_tokens=True)
    eos = model.generation_config.eos_token_id or tok.eos_token_id
    eos = eos if isinstance(eos,list) else [eos]
    if tools:
        text = decode_tool_output(tok,output,eos)
    finish = "cancelled" if cancelled() else "stop" if output and output[-1] in eos else "max_tokens"
    for stop in stops:
        if stop in text:
            text, finish = text.split(stop,1)[0], "stop_sequence"
    parts = parse_tool_parts(text, tools) if tools else [dict(type="text",text=text)]
    if any(part["type"]=="tool_call" for part in parts):
        finish = "tool_call"
    step = st.get("best_step", st["step"]) if st.get("reason") and st.get("best_snapshot") else st["step"]
    trace = inference_trace(p, st, meta, "transformers")
    trace.update(input_ids=prefix, output_ids=output, selected_token_logprobs=stream.token_probs, logprob_note="Log-probabilidades após processadores de logits e antes da amostragem.", settings=s, tools=tools, tool_protocol=tool_protocol,
                 architecture=model.config.model_type, dtype=str(model.dtype),
                 experts=getattr(model.config,"num_experts",None), experts_per_token=getattr(model.config,"num_experts_per_tok",None),
                 parameter_count=sum(x.numel() for x in model.parameters()),
                 tensor_groups=[dict(name=name,shape=list(t.shape),dtype=str(t.dtype)) for name,t in model.named_parameters()])
    return dict(engine=LLM, step=step, parts=parts, finish=finish, trace=trace,
                usage=dict(input_tokens=len(prefix),output_tokens=len(output)),
                timings=dict(load_ms=round((loaded-started)*1000,2),
                             ttft_ms=round((stream.first-started)*1000,2) if stream.first else None,
                             tokens_per_second=round((len(output)-1)/(end-stream.first),2) if stream.first and len(output)>1 and end>stream.first else None),
                latency_ms=round((end-started)*1000,2), ignored=ignored)


def create(req):
    name = req["name"].strip()
    if not name or len(name) > 100:
        raise ValueError("Informe um nome válido para o projeto.")
    root = project_root(req["root"], create=True)
    policy = req.get("stop_policy", "epochs" if "epochs" in req else "learning")
    if policy not in ("epochs", "learning"):
        raise ValueError("Escolha o critério de parada.")
    auto = policy == "learning"
    # Modo automático não tem teto implícito. Um teto explícito continua
    # aceito pela API, inclusive para reproduzir experimentos antigos.
    epochs = req.get("epochs")
    if not auto or epochs is not None:
        if isinstance(epochs, bool) or not isinstance(epochs, int) or not 1 <= epochs <= 10000:
            raise ValueError("Use de 1 a 10.000 épocas inteiras.")
    engine = req.get("engine", ENGINE)
    if req.get("dataset_url"):
        pairs = hub_pairs(req["dataset_url"], root, conversational=engine == LLM)
    elif req.get("dataset_upload"):
        pairs = file_pairs(uploaded_file(root, req["dataset_upload"]), root, conversational=engine == LLM)
    else:
        raw = req.get("dataset", "")
        if not raw.strip() and req.get("dataset_file"):
            raise ValueError("Dataset vazio.")
        pairs = read_pairs(raw, conversational=engine == LLM)
    if engine == LLM:
        return create_llm(req, pairs, auto, epochs, root, name)
    if engine != ENGINE:
        raise ValueError("Motor desconhecido.")
    validation = []
    if auto:
        pairs, validation = split_validation(pairs)
    labels = sorted({answer for _, answer in pairs})
    weights = [{} for _ in labels]
    feature_version = 2
    if req["mode"] == "adapt":
        if req.get("base_url"):
            base = json.loads(hub_file(req["base_url"], False))
        elif req.get("base_upload"):
            base = load(uploaded_file(root, req["base_upload"]))
        elif req.get("base_data"):
            base = json.loads(req["base_data"])
        else:
            base = load(Path(req["base"]).expanduser())
        if not isinstance(base, dict) or base.get("engine") != ENGINE:
            raise ValueError("Checkpoint incompatível com o motor de conversa.")
        feature_version = base.get("feature_version", 1)
        if feature_version not in (1, 2):
            raise ValueError("Versão de atributos incompatível.")
        original = dict(zip(base["labels"], base["weights"], strict=True))
        if not original or not all(isinstance(label, str) and isinstance(row, dict) and
                                   all(isinstance(v, (float, int)) and math.isfinite(v) for v in row.values())
                                   for label, row in original.items()):
            raise ValueError("Pesos ou respostas inválidos no checkpoint.")
        labels = sorted(set(labels) | original.keys())
        weights = [original.get(label, {}) for label in labels]
    elif req["mode"] != "train":
        raise ValueError("Modalidade desconhecida.")
    project_id = uuid.uuid4().hex
    p = root / ("mlx-" + project_id[:12])
    p.mkdir()
    save(p / "dataset.json", pairs)
    if validation:
        save(p / "validation.json", validation)
    if req.get("dataset_url"):
        dataset_label = req["dataset_url"]
    elif req.get("dataset_file"):
        dataset_label = req.get("dataset_name") or "Arquivo local"
    else:
        dataset_label = "Conversas de exemplo"
    base_label = None
    if req["mode"] == "adapt":
        base_label = (req.get("base_label") or req.get("base_url") or
                      ("Arquivo local" if req.get("base_data") or req.get("base_upload") else req.get("base")))
    save(p / "project.json", dict(id=project_id, name=name, mode=req["mode"], auto=auto, total=None if epochs is None else epochs*len(pairs),
                                  engine=ENGINE, task="intent" if categorical_task(pairs+validation) else None, dataset_label=dataset_label, base_label=base_label, per_epoch=len(pairs),
                                  created=time.time()))
    save(p / "checkpoint.json", dict(engine=ENGINE, feature_version=feature_version, labels=labels, weights=weights, step=0, loss=None))
    with catalog() as db:
        db.execute("INSERT INTO projects VALUES (?,?)", (project_id, str(p)))
    return project_id


def lock(p, name):
    f = (p / name).open("a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def active(p):
    handle = lock(p, ".worker")
    if handle is None:
        return True
    handle.close()
    return False


def reached_limit(step, total):
    return total is not None and step >= total


MIN_GAIN = 0.03
PATIENCE = 5
HISTORY_INTERVAL = 16
VALIDATIONS_PER_EPOCH = 4


def validation_due(step, per_epoch):
    # Frações da época, incluindo o fim; sem duplicar pontos em épocas curtas.
    return step > 0 and step % per_epoch in {
        ((i * per_epoch + VALIDATIONS_PER_EPOCH - 1) // VALIDATIONS_PER_EPOCH) % per_epoch
        for i in range(1, VALIDATIONS_PER_EPOCH + 1)
    }


def record_validation(state, loss, accuracy):
    history = state.setdefault("val_history", [])
    point = [state["step"], round(loss, 6), accuracy]
    if history and history[-1][0] == point[0]:
        history[-1] = point
    else:
        history.append(point)


def record_history(state, loss):
    history = state.setdefault("history", [])
    point = [state["step"], round(loss, 6)]
    if history and history[-1][0] == point[0]:
        history[-1] = point
    else:
        history.append(point)


def update_training_warning(state):
    evals = state.get("evals", [])
    rising = (len(evals) >= 3 and evals[-1][3] > evals[-2][3] > evals[-3][3]
              and evals[-1][3] > min(e[3] for e in evals)*1.01)
    if rising:
        state["warning"] = "A validação piorou duas épocas seguidas. Possível overfitting; você pode encerrar e preservar o melhor checkpoint."
    elif state.get("stale", 0) >= PATIENCE:
        state["warning"] = "Ganho de validação abaixo de 3% em cinco épocas. Você já pode encerrar; o treino continua até sua decisão."
    else:
        state.pop("warning", None)


def finish_checkpoint(p, state):
    """Finaliza sem perder o estado que será necessário para continuar."""
    state.setdefault("reason", "Encerrado pelo usuário")
    if state.get("engine") == LLM:
        if state.get("snapshot"):
            state.setdefault("resume_snapshot", state["snapshot"])
        if state.get("best_snapshot"):
            state["snapshot"] = state["best_snapshot"]
    else:
        if state.get("best_weights") is not None:
            state["resume_weights"] = copy.deepcopy(state["weights"])
            state["weights"] = copy.deepcopy(state["best_weights"])
    if state.get("ema") is not None:
        record_history(state, state["ema"])
    with snapshot_lock(p, True):
        save(p/"checkpoint.json", state)


def reopen_training(p, state, meta):
    """Reabre o mesmo projeto. Checkpoints antigos podem ter descartado a última versão."""
    if not (state.get("reason") or reached_limit(state["step"], meta["total"])):
        raise ValueError("O treino ainda não foi concluído. Use Retomar.")
    note = None
    best_step = state.get("best_step")
    if state.get("engine") == LLM:
        snap = state.get("resume_snapshot") or state.get("snapshot")
        if not snap or not (p/snap/"training.pt").is_file():
            raise ValueError("Este checkpoint não possui o estado do otimizador para continuar. Use Pós-treinar.")
        state["snapshot"] = snap
        legacy_best = not state.get("resume_snapshot") and state.get("best_snapshot") == snap
    else:
        legacy_best = "resume_weights" not in state and best_step is not None
        if "resume_weights" in state:
            state["weights"] = state.pop("resume_weights")
        elif best_step is not None:
            state.setdefault("best_weights", copy.deepcopy(state["weights"]))
    if legacy_best and best_step is not None and best_step < state["step"]:
        state["step"] = best_step
        state["history"] = [x for x in state.get("history", []) if x[0] <= best_step]
        state["evals"] = [x for x in state.get("evals", []) if x[1] <= best_step]
        state["val_history"] = [x for x in state.get("val_history", []) if x[0] <= best_step]
        state["exact_evals"] = [x for x in state.get("exact_evals", []) if x[0] <= state.get("best_epoch", 0)]
        for k in ("epoch_loss", "epoch_hits", "hits", "tokens"):
            state.pop(k, None)
        if state.get("history"):
            state["ema"] = state["history"][-1][1]
        note = f"Retomado do melhor checkpoint disponível (passo {best_step}); o estado posterior não existia nesta versão."
    if meta["auto"]:
        meta["total"] = None
    else:
        # Fixed budget remains fixed; the explicit continuation adds one epoch.
        meta["total"] = state["step"] + (meta.get("per_epoch") or len(load(p/"dataset.json")))
    state.pop("reason", None)
    state.pop("warning", None)
    state["stale"] = 0
    for k in ("reference_loss", "reference_acc", "reference_exact"):
        state.pop(k, None)
    if note:
        state["continuation_note"] = note
    # Save checkpoint first: a crash before manifest write still permits a safe retry.
    with snapshot_lock(p, True):
        save(p/"checkpoint.json", state)
        save(p/"project.json", meta)


def train(p):
    data = load(p / "dataset.json")
    state = load(p / "checkpoint.json")
    meta = load(p / "project.json")
    total = meta["total"]
    validation = load(p / "validation.json") if meta.get("auto") else []
    targets = {label: i for i, label in enumerate(state["labels"])}
    weights = state["weights"]
    per_epoch = len(data)
    while not reached_limit(state["step"], total) and not (p / ".pause").exists() and not (p/".finish").exists():
        question, answer = data[state["step"] % len(data)]
        words = features(question, state.get("feature_version", 1))
        probabilities = scores(weights, words)
        target = targets[answer]
        hit = probabilities.index(max(probabilities)) == target
        for i, row in enumerate(weights):
            delta = 0.05 * (int(i == target) - probabilities[i])
            for word, count in words.items():
                row[word] = row.get(word, 0) + delta * count
        state["loss"] = -math.log(max(probabilities[target], 1e-30))
        ema = state.get("ema")
        state["ema"] = state["loss"] if ema is None else 0.98 * ema + 0.02 * state["loss"]
        state["epoch_loss"] = state.get("epoch_loss", 0.0) + state["loss"]
        state["epoch_hits"] = state.get("epoch_hits", 0) + int(hit)
        state["step"] += 1
        if state["step"] % HISTORY_INTERVAL == 0:
            record_history(state, state["ema"])
        check_validation = bool(validation) and validation_due(state["step"], per_epoch)
        if check_validation:
            epoch = state["step"] // per_epoch
            losses, hits = [], 0
            for q, a in validation:
                probs = scores(weights, features(q, state.get("feature_version", 1)))
                losses.append(-math.log(max(probs[targets[a]], 1e-30)))
                hits += probs.index(max(probs)) == targets[a]
            loss = sum(losses) / len(losses)
            accuracy = hits / len(validation)
            record_validation(state, loss, accuracy)
        if validation and state["step"] % per_epoch == 0:
            evals = state.setdefault("evals", [])
            evals.append([epoch, state["step"], round(state.pop("epoch_loss") / per_epoch, 5), round(loss, 5),
                          round(accuracy, 4), round(state.pop("epoch_hits") / per_epoch, 4)])
            # Melhor checkpoint: maior acerto na validação; empate decidido pela menor perda.
            if (accuracy, -loss) > (state.get("best_acc", -1.0), -state.get("best_loss", math.inf)):
                state.update(best_loss=loss, best_step=state["step"], best_epoch=epoch, best_acc=accuracy,
                             best_weights=copy.deepcopy(weights))
            # Conta como aprendizado: acerto subiu, ou a perda caiu pelo menos MIN_GAIN desde a última melhora.
            if (accuracy > state.get("reference_acc", -1.0) or
                    (accuracy >= state.get("reference_acc", -1.0) and
                     loss < state.get("reference_loss", math.inf) * (1 - MIN_GAIN))):
                state.update(reference_loss=loss, reference_acc=accuracy, stale=0)
            else:
                state["stale"] = state.get("stale", 0) + 1
            update_training_warning(state)
        if check_validation or state["step"] % 32 == 0 or state["step"] % per_epoch == 0:
            record_history(state, state["ema"])
            save(p / "checkpoint.json", state)
        if (p/".finish").exists():
            break
    if reached_limit(state["step"], total) or (p/".finish").exists():
        state["reason"] = "Encerrado pelo usuário" if (p/".finish").exists() else f"Limite de {total // per_epoch} época(s)"
        finish_checkpoint(p, state)
        return
    if state.get("ema") is not None:
        record_history(state, state["ema"])
    save(p / "checkpoint.json", state)


def folder_size(p):
    size = 0
    for f in p.rglob("*"):
        with contextlib.suppress(FileNotFoundError):
            if f.is_file():
                size += f.stat().st_size
    return size


def evaluation_report(p, state):
    path = p / "evaluation.json"
    if not path.is_file():
        return None
    report = load(path)
    if report.get("checkpoint_step") != state.get("best_step", state["step"]):
        return None
    return report


def summary(p, project_id=None):
    if not p.is_dir():
        return dict(id=project_id, missing=True, name=p.name, status="Pasta indisponível", path=str(p))
    meta = load(p / "project.json")
    state = load(p / "checkpoint.json")
    status = "Pronto"
    if active(p):
        status = "Salvando" if (p / ".pause").exists() or (p/".finish").exists() else "Treinando"
    elif state.get("reason") or reached_limit(state["step"], meta["total"]):
        status = "Concluído"
    elif (p / "error.json").exists():
        status = "Erro"
    elif state["step"] or (p / ".pause").exists():
        status = "Pausado"
    meta = {k: v for k, v in meta.items() if k != "engine"}
    if (p/"preparation.json").is_file():
        meta["data_report"] = load(p/"preparation.json")
    if not meta.get("per_epoch"):
        meta["per_epoch"] = len(load(p / "dataset.json"))
    progress = None
    if status in ("Treinando", "Salvando"):
        with contextlib.suppress(OSError, ValueError):
            progress = load(p/"progress.json")
    return dict(**meta, path=str(p), step=state["step"], loss=state["loss"], status=status, progress=progress,
                evals=state.get("evals", []), val_history=state.get("val_history", []), exact_evals=state.get("exact_evals", []), best_exact=state.get("best_exact"), evaluation=evaluation_report(p, state), best_epoch=state.get("best_epoch"), best_acc=state.get("best_acc"),
                reason=state.get("reason"), warning=state.get("warning"), continuation_note=state.get("continuation_note"), stale=state.get("stale"), patience=PATIENCE, best_loss=state.get("best_loss"), best_step=state.get("best_step"),
                ema=state.get("ema"), history=state.get("history", []), answers=len(state.get("labels", [])),
                updated=(p / "checkpoint.json").stat().st_mtime, size=folder_size(p),
                checkpoint=str(p / "checkpoint.json"), engine=state.get("engine", ENGINE),
                error=load(p / "error.json") if status=="Erro" else None)


def folders():
    found = [str(Path.home())]
    for volume in sorted(Path("/Volumes").glob("*")):
        if volume.is_symlink() or not volume.is_mount():
            continue
        lab = volume / "AXYOMA-Lab"
        found.append(str(lab if lab.is_dir() else volume))
    return found


def memory_total():
    with contextlib.suppress(ValueError, OSError, AttributeError):
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return None


def cpu_ticks():
    """Return cumulative busy and total ticks for the whole executor."""
    with contextlib.suppress(OSError, ValueError, IndexError, AttributeError):
        if platform.system() == "Linux":
            fields = Path("/proc/stat").read_text().splitlines()[0].split()
            ticks = list(map(int, fields[1:9]))  # Guest time already counts as user time.
            total = sum(ticks)
            return [total - ticks[3] - ticks[4], total]
        if platform.system() == "Darwin":
            import ctypes
            lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            ticks = (ctypes.c_uint * 4)()
            count = ctypes.c_uint(4)
            if lib.host_statistics(lib.mach_host_self(), 3, ticks, ctypes.byref(count)) == 0:
                return [sum(ticks) - ticks[2], sum(ticks)]
    return None


def memory_available():
    with contextlib.suppress(OSError, ValueError, KeyError, subprocess.SubprocessError):
        if platform.system() == "Linux":
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
        if platform.system() == "Darwin":
            report = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=2)
            pages = dict(re.findall(r"^Pages (free|inactive|speculative):\s+(\d+)", report, re.M))
            return sum(int(pages[k]) for k in ("free", "inactive", "speculative")) * os.sysconf("SC_PAGE_SIZE")
    return None


def content_text(content):
    if isinstance(content, str):
        return content, False
    if isinstance(content, list):
        texts = [part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"]
        others = any(isinstance(part, dict) and part.get("type") != "text" for part in content)
        return "\n".join(texts), others
    return "", False


def model_info(p):
    meta = load(p / "project.json")
    state = load(p / "checkpoint.json")
    engine = state.get("engine", ENGINE)
    samples = []
    for name in ("validation.json", "dataset.json"):
        if (p / name).exists():
            samples += [q if isinstance(q,str) else next(m["content"] for m in reversed(q) if m["role"] == "user") for q, _ in load(p / name)]
    seen, unique = set(), []
    for q in samples:
        if q not in seen:
            seen.add(q)
            unique.append(q)
    intent_dataset = intent_task(meta)
    capabilities = dict(CAPABILITIES.get(engine, {}))
    if intent_dataset:
        capabilities.update(system=False, multiturn=False)
    elif engine == LLM:
        template = ""
        for d in [p/state.get("snapshot","seed"),p/"base"]:
            if (d/"tokenizer_config.json").exists():
                template = str(load(d/"tokenizer_config.json").get("chat_template",""))
                break
        capabilities["tools"] = True
        capabilities["tool_protocol"] = "native" if "tool_call" in template and "tools" in template else "prompt"
    params = state.get("params") if engine == LLM else sum(len(row) for row in state["weights"])
    vocab = state.get("vocab") if engine == LLM else len({w for row in state["weights"] for w in row if w != "<bias>" and ":" not in w})
    return dict(id=meta["id"], name=meta["name"], mode=meta["mode"], engine=engine,
                capabilities=capabilities, step=state["step"],
                task="intent" if intent_dataset else None, best_exact=state.get("best_exact"), evaluation=evaluation_report(p, state),
                best_loss=state.get("best_loss"), best_step=state.get("best_step"), reason=state.get("reason"),
                best_epoch=state.get("best_epoch"), best_acc=state.get("best_acc"),
                labels=state.get("labels", [])[:200], answers=len(state.get("labels", [])), params=params, vocab=vocab,
                samples=unique[:6], dataset_label=meta.get("dataset_label"), base_label=meta.get("base_label"),
                path=str(p), training=active(p), ready=engine!=LLM or inference_ready(p,state), llama_available=bool(llama_binary()))


def ensure_inference_memory(meta):
    params = meta.get("base_params") or 0
    free = memory_available()
    if params > 1e9 and free is not None:
        estimate = params * (2 if meta.get("dtype")=="bfloat16" else 4) * 1.15 + 2*2**30
        if estimate > free*.75:
            raise ValueError("RAM disponível insuficiente para carregar a base com margem para outros serviços.")


def llama_config():
    config = HOME/"llama.json"
    return load(config) if config.is_file() else {}


def llama_binary():
    cfg = llama_config()
    source = Path(cfg.get("source", HOME/"llama.cpp")).expanduser()
    candidates = [cfg.get("binary"), str(source/"build/bin/llama-server"), shutil.which("llama-server"), "/opt/homebrew/bin/llama-server"]
    return next((str(Path(x).expanduser()) for x in candidates if x and os.access(Path(x).expanduser(),os.X_OK)),None)


def gguf_conversion_phase(log, outtype):
    # Only report real percentages emitted by the converter, never estimate.
    writes = re.findall(r"Writing:\s*(\d{1,3})%", log)
    if writes:
        return f"Gravando GGUF {outtype} · {min(100, int(writes[-1]))}%"
    return f"Convertendo pesos para GGUF {outtype}…"


def llama_answer(p, req, emit, cancelled):
    import socket
    import gc
    started = time.perf_counter()
    emit("Verificando checkpoint e cache GGUF…",0)
    binary = llama_binary()
    if not binary:
        raise ValueError("llama-server não instalado neste executor. Configure ~/.mlx-lab/llama.json.")
    meta, st = load(p/"project.json"), load(p/"checkpoint.json")
    os.environ.setdefault("HF_HOME",str(p.parent/".mlx-hf-cache"))
    cfg = llama_config()
    outtype = cfg.get("outtype","f16")
    if outtype not in ("f16","q8_0"):
        raise ValueError("Formato GGUF aceito: f16 ou q8_0.")
    snap = p/st.get("snapshot","seed")
    tokenizer_dir = snap if snap.is_dir() else p/"base"
    model = None
    if not tokenizer_dir.is_dir():
        emit("Carregando modelo base…",0)
        ensure_inference_memory(meta)
        model,tok = llm_load(p,st,False)
        tokenizer_dir = p/"base"
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    trace = inference_trace(p,st,meta,"llama.cpp")
    config_file = (p/"base/config.json") if (snap/"adapter_config.json").is_file() else tokenizer_dir/"config.json"
    config = load(config_file)
    trace.update(context=config.get("max_position_embeddings",config.get("n_positions",4096)),architecture=config.get("model_type"),dtype=config.get("torch_dtype",config.get("dtype")),parameter_count=st.get("params",meta.get("base_params")))
    key = hashlib.sha256(json.dumps([trace["files"],outtype],sort_keys=True).encode()).hexdigest()[:20]
    output = p/"gguf"/(key+"-"+outtype+".gguf")
    output.parent.mkdir(exist_ok=True)
    if not output.exists():
        source = Path(cfg.get("source", HOME/"llama.cpp")).expanduser()
        converter = source/"convert_hf_to_gguf.py"
        if not converter.is_file():
            raise ValueError("Configure o código-fonte do llama.cpp em ~/.mlx-lab/llama.json para converter este checkpoint.")
        needs_merge = (snap/"adapter_config.json").is_file()
        custom_gpt = config.get("model_type")=="gpt2" and not config.get("n_ctx")
        total_bytes = sum(f.stat().st_size for f in tokenizer_dir.glob("*.safetensors"))
        if needs_merge:
            total_bytes += sum(f.stat().st_size for f in (p/"base").glob("*.safetensors"))
        if shutil.disk_usage(p).free < max(32*1024**2,total_bytes*(3 if needs_merge or custom_gpt else 2)):
            raise ValueError("Espaço insuficiente para exportar o GGUF.")
        emit("Preparando GGUF do checkpoint…",0)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            tmp = Path(tmp)
            export_dir = tokenizer_dir
            if needs_merge or custom_gpt:
                if model is None:
                    emit("Carregando pesos e adaptador LoRA…",0)
                    ensure_inference_memory(meta)
                    model,tok=llm_load(p,st,False)
                if cancelled(): raise ValueError("Conversão interrompida.")
                if hasattr(model,"merge_and_unload"):
                    emit("Mesclando adaptador LoRA aos pesos base…",0)
                    model = model.merge_and_unload()
                if cancelled(): raise ValueError("Conversão interrompida.")
                export_dir=tmp/"hf"
                emit("Salvando pesos mesclados temporários…",0)
                model.save_pretrained(export_dir,safe_serialization=True)
                if model.config.model_type == "gpt2":
                    config2=load(export_dir/"config.json")
                    config2.setdefault("n_ctx",model.config.n_positions)
                    config2["mlx_lab_bytelevel"] = not bool(tok.chat_template) and tok.__class__.__name__ == "PreTrainedTokenizerFast"
                    save(export_dir/"config.json",config2)
                tok.save_pretrained(export_dir)
            del model
            gc.collect()
            if cancelled(): raise ValueError("Conversão interrompida.")
            emit("Convertendo pesos para GGUF "+outtype+"…",0)
            cmd = [cfg.get("python",sys.executable),str(converter),str(export_dir),"--outfile",str(tmp/"model.gguf"),"--outtype",outtype]
            with (tmp/"converter.log").open("wb") as log:
                proc=subprocess.Popen(cmd,stdout=log,stderr=log)
                try:
                    last_phase = None
                    while proc.poll() is None:
                        if cancelled(): raise ValueError("Conversão interrompida.")
                        with (tmp/"converter.log").open("rb") as progress_log:
                            progress_log.seek(max(0, (tmp/"converter.log").stat().st_size-16384))
                            phase = gguf_conversion_phase(progress_log.read().decode(errors="replace"),outtype)
                        if phase != last_phase:
                            emit(phase,0)
                            last_phase = phase
                        time.sleep(.5)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:proc.kill();proc.wait()
            if proc.returncode:
                raise ValueError("Falha ao converter GGUF: "+(tmp/"converter.log").read_text(errors="replace")[-1500:])
            (tmp/"model.gguf").replace(output)
    else:
        emit("GGUF em cache · reutilizando arquivo…",0)
        del model
        gc.collect()
    if cancelled():
        raise ValueError("Geração interrompida.")
    settings = req.get("settings") or {}
    tools = normalize_tools(req.get("tools") or [])
    turns = []
    if req.get("system"):
        turns.append(dict(role="system",content=req["system"]))
    for m in req.get("messages",[]):
        txt,attached = content_text(m.get("content",""))
        if attached: raise ValueError("Este motor aceita texto.")
        t = dict(role=m["role"],content=txt)
        if m.get("tool_calls"):
            t["tool_calls"] = [dict(type="function", function=dict(name=c["name"],arguments=c["args"])) for c in m["tool_calls"]]
        if m["role"]=="tool": t.update(name=m.get("name"),tool_call_id=m.get("tool_call_id"))
        turns.append(t)
    prefix,tool_protocol = inference_prompt(tok,turns,tools)
    context = min(4096,int(tok.model_max_length),trace.get("context",4096)) if tok.model_max_length else 512
    n = min(2048,max(1,int(settings.get("max_output_tokens") or 512)),context-len(prefix))
    if n<1: raise ValueError("Contexto excedido.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}"
    # Do not reserve the production GPU. Private process, terminated after response.
    cmd = [binary,"-m",str(output),"--host","127.0.0.1","--port",str(port),"-c",str(context),"-t",str(meta.get("threads") or 4),"-ngl","0","--parallel","1"]
    trace.update(gguf=str(output),gguf_format=outtype,gguf_bytes=output.stat().st_size,gguf_mtime_ns=output.stat().st_mtime_ns,binary=binary,settings=settings,input_ids=prefix,tools=tools,tool_protocol=tool_protocol)
    with contextlib.suppress(Exception):
        trace["binary_version"]=subprocess.run([binary,"--version"],capture_output=True,text=True,timeout=10).stderr.strip()
    free=memory_available()
    if output.stat().st_size > 2**30 and free is not None and output.stat().st_size*1.25+2*2**30 > free*.75:
        raise ValueError("RAM disponível insuficiente para carregar o GGUF com margem.")
    emit("Carregando GGUF no llama.cpp…",0)
    server = subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic()+180
        while True:
            if cancelled(): raise ValueError("Geração interrompida.")
            if server.poll() is not None: raise ValueError("llama-server não conseguiu carregar este GGUF.")
            try:
                with urllib.request.urlopen(endpoint+"/health",timeout=1) as r:
                    if r.status==200: break
            except OSError: pass
            if time.monotonic()>deadline: raise ValueError("Tempo de carregamento do llama.cpp excedido.")
            time.sleep(.25)
        loaded = time.perf_counter()
        emit("Processando contexto · aguardando primeiro token…",0)
        payload = dict(prompt=prefix,n_predict=n,stream=True,temperature=float(settings.get("temperature") or 0),top_k=int(settings.get("top_k") or 5),repeat_penalty=float(settings.get("repetition_penalty") or 1.2),stop=settings.get("stop") or [],return_tokens=True, skip_special_tokens=not bool(tools))
        if settings.get("seed") not in ("",None): payload["seed"]=int(settings["seed"])
        req_http = urllib.request.Request(endpoint+"/completion",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
        text,tokens,first,timings,finish = "",[],None,{}, "max_tokens"
        with urllib.request.urlopen(req_http,timeout=180) as response:
            for line in response:
                if cancelled():
                    finish="cancelled";break
                if not line.startswith(b"data:"): continue
                raw=line[5:].strip()
                if raw==b"[DONE]": break
                event=json.loads(raw)
                if event.get("content") or event.get("tokens"):
                    if first is None: first=time.perf_counter()
                    text+=event.get("content","")
                    tokens.extend(event.get("tokens") or [])
                    emit(text if not tools else "",len(tokens))
                if event.get("stop"):
                    timings=event.get("timings") or {}
                    finish="max_tokens" if event.get("stopped_limit") or event.get("stop_type")=="limit" else "stop"
        if tools and tokens: text=decode_tool_output(tok,tokens,[tok.eos_token_id])
        parts=parse_tool_parts(text,tools) if tools else [dict(type="text",text=text)]
        if any(t["type"]=="tool_call" for t in parts): finish="tool_call"
        trace["output_ids"]=tokens
        count=timings.get("predicted_n",len(tokens))
        return dict(engine=LLM,step=st.get("best_step",st["step"]) if st.get("reason") and st.get("best_snapshot") else st["step"],
                    parts=parts,finish=finish,trace=trace,ignored=[],usage=dict(input_tokens=timings.get("prompt_n",len(prefix)),output_tokens=count),
                    timings=dict(load_ms=(loaded-started)*1000,ttft_ms=(first-started)*1000 if first else None,tokens_per_second=timings.get("predicted_per_second")),
                    latency_ms=(time.perf_counter()-started)*1000)
    finally:
        server.terminate()
        try: server.wait(timeout=5)
        except subprocess.TimeoutExpired: server.kill();server.wait()


def inference_ready(p, state):
    meta = load(p/"project.json")
    return bool(state.get("snapshot") or (meta.get("mode") == "adapt" and
                (meta.get("model_repo") or (p/"base").is_dir() or (p/"seed").is_dir())))


def normalize_tools(items):
    result = []
    for item in items:
        if item.get("type") != "function":
            raise ValueError("Somente declarações de função com resposta manual são suportadas.")
        f = item.get("function", item)
        if not re.fullmatch(r"[A-Za-z_][\w.-]{0,63}", f.get("name","")):
            raise ValueError("Nome de função inválido.")
        result.append(dict(type="function",function={k:f[k] for k in ("name","description","parameters") if k in f}))
    return result


def inference_prompt(tok, turns, tools):
    if not tools:
        return prompt_ids(tok,turns), "none"
    template = str(tok.chat_template or "")
    if "tool_call" in template and "tools" in template:
        return tok.apply_chat_template(turns,tools=tools,tokenize=True,add_generation_prompt=True),"native"
    # Tool calls are only declarations and manually supplied results. No execution.
    instruction = ("Funções disponíveis (somente quando necessárias): "+json.dumps(tools,ensure_ascii=False)
                   +"\nPara solicitar uma função, responda com <tool_call>{\"name\":\"nome\",\"arguments\":{}}</tool_call>. "
                   "Não invente o resultado; aguarde a resposta da função. Caso não precise de função, responda normalmente.")
    converted = []
    for t in turns:
        if t["role"]=="tool":
            converted.append(dict(role="user",content="Resultado da função "+str(t.get("name",""))+": "+t["content"]))
        elif t.get("tool_calls"):
            converted.append(dict(role="assistant",content=t["content"]+"\n"+"\n".join(
                "<tool_call>"+json.dumps(c["function"],ensure_ascii=False)+"</tool_call>" for c in t["tool_calls"])))
        else:
            converted.append(dict(role=t["role"],content=t["content"]))
    if converted and converted[0]["role"]=="system":
        converted[0]["content"] += "\n"+instruction
    else:
        converted.insert(0,dict(role="system",content=instruction))
    return prompt_ids(tok,converted),"prompt"


def decode_tool_output(tok, output, eos):
    ids = list(output)
    while ids and ids[-1] in eos:
        ids.pop()
    # Preserve the actual tool markers, even when registered as special tokens.
    text = tok.decode(ids,skip_special_tokens=False)
    for marker in tok.all_special_tokens:
        if marker not in ("<tool_call>","</tool_call>","<function_call>","</function_call>"):
            text = text.replace(marker,"")
    return text


def parse_tool_parts(text, tools):
    allowed = {t["function"]["name"] for t in tools}
    parts = []
    cursor = 0
    for match in re.finditer(r"(?:```(?:xml|json)?\s*)?<(tool_call|function_call)>\s*(.*?)\s*</\1>(?:\s*```)?", text, re.S):
        try:
            obj = json.loads(match[2])
            if obj["name"] not in allowed or not isinstance(obj["arguments"], dict):
                continue
        except (ValueError, KeyError, TypeError):
            continue
        if text[cursor:match.start()].strip():
            parts.append(dict(type="text",text=text[cursor:match.start()].strip()))
        parts.append(dict(type="tool_call",id=uuid.uuid4().hex,name=obj["name"],args=obj["arguments"]))
        cursor = match.end()
    if text[cursor:].strip() or not parts:
        parts.append(dict(type="text",text=text[cursor:].strip()))
    return parts


def inference_trace(p, state, meta, runtime):
    snap = state.get("snapshot") or ("seed" if (p/"seed").is_dir() else "base")
    files = []
    for folder in sorted({p/snap,p/"base"}):
        if folder.is_dir():
            for f in sorted(folder.iterdir()):
                if f.is_file() and f.suffix in (".safetensors",".json",".gguf"):
                    row = dict(path=str(f), bytes=f.stat().st_size, mtime_ns=f.stat().st_mtime_ns)
                    if f.stat().st_size < 16*1024*1024:
                        row["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
                    files.append(row)
    return dict(runtime=runtime, checkpoint=snap, project=meta["id"], model_repo=meta.get("model_repo"),
                files=files, note="Identidade dos arquivos no momento da inferência; snapshots podem ser substituídos pelo treino. Não identifica causalidade de pesos individuais.")


def job_path(p, job):
    if not isinstance(job,str) or not re.fullmatch(r"[0-9a-f]{32}",job):
        raise ValueError("Identificador de geração inválido.")
    return p/".inference-jobs"/job


def start_inference(p, req):
    handle = lock(p,".inference")
    if handle is None:
        time.sleep(.15)
        handle=lock(p,".inference")
    if handle is None:
        raise ValueError("Já existe uma geração em andamento neste modelo.")
    with handle:
        if active(p):
            raise ValueError("Pause ou encerre o treino antes de usar o Playground.")
        job = uuid.uuid4().hex
        folder = job_path(p,job)
        folder.mkdir(parents=True,mode=0o700)
        save(folder/"request.json",req)
        save(folder/"status.json",dict(status="running",text="",tokens=0,phase="Inicializando inferência…",started=time.time()))
        subprocess.Popen([sys.executable,__file__,"infer-job",str(p),job,str(handle.fileno())],
                         pass_fds=(handle.fileno(),),start_new_session=True,
                         stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    return dict(job=job)


def inference_job(p, job, fd):
    folder = job_path(p,job)
    req = load(folder/"request.json")
    if platform.system()=="Linux": os.nice(10)
    started = load(folder/"status.json").get("started",time.time())
    first_token = None
    first_count = None
    step = None
    def emit(text,tokens):
        nonlocal first_token, first_count
        now = time.time()
        if tokens and first_token is None:
            first_token, first_count = now, tokens
        timings = {}
        if first_token is not None:
            timings["ttft_ms"] = (first_token-started)*1000
            if tokens > first_count and now > first_token:
                timings["tokens_per_second"] = (tokens-first_count)/(now-first_token)
        phase = text if not tokens and text else "Gerando resposta…"
        save(folder/"status.json",dict(status="running",text=text if tokens else "",tokens=tokens,
                                      phase=phase,started=started,updated=now,step=step,timings=timings))
    try:
        st = load(p/"checkpoint.json")
        step = st.get("best_step",st["step"]) if st.get("reason") and st.get("best_snapshot") else st["step"]
        if st["engine"] == LLM:
            if not inference_ready(p,st):
                raise ValueError("Treino do zero: aguarde o primeiro checkpoint.")
            if req.get("runtime") == "llama.cpp":
                result = llama_answer(p,req,emit,lambda:(folder/"cancel").exists())
            else:
                result = llm_answer(p,req,emit,lambda:(folder/"cancel").exists())
        else:
            result = generate_checkpoint(p,req,fd)
        save(folder/"status.json",dict(status="done",result=result))
    except Exception as exc:
        save(folder/"status.json",dict(status="error",error=str(exc)))
    finally:
        (folder/"request.json").unlink(missing_ok=True)
        with contextlib.suppress(OSError): os.close(fd)


def generate(p, req):
    handle = lock(p, ".inference")
    if handle is None:
        raise ValueError("Já existe uma geração em andamento neste modelo.")
    with handle:
        if active(p):
            raise ValueError("Pause ou encerre o treino antes de usar o Playground.")
        return generate_checkpoint(p, req, handle.fileno())


def generate_checkpoint(p, req, lock_fd):
    started = time.perf_counter()
    state = load(p / "checkpoint.json")
    engine = state.get("engine", ENGINE)
    if engine == LLM:
        if not inference_ready(p, state):
            raise ValueError("Treino do zero: aguarde o primeiro checkpoint.")
        result = subprocess.run([str(llm_python()), __file__, "infer", str(p)], input=json.dumps(req),
                                text=True, capture_output=True, pass_fds=(lock_fd,))
        if result.returncode:
            raise ValueError(result.stderr.strip().splitlines()[-1] or "Falha ao gerar texto.")
        return json.loads(result.stdout)
    if engine != ENGINE:
        raise ValueError(f"Motor {engine} sem suporte no playground deste executor.")
    messages = [m for m in req.get("messages") or [] if isinstance(m, dict)]
    users = [m for m in messages if m.get("role") == "user"]
    if not users:
        raise ValueError("Envie uma mensagem para o modelo.")
    text, attachments = content_text(users[-1].get("content"))
    if not text.strip():
        raise ValueError("Este motor só aceita texto.")
    settings = req.get("settings") or {}
    temperature = min(2.0, max(0.0, float(settings.get("temperature") or 0)))
    top_k = min(20, max(1, int(settings.get("top_k") or 5)))
    version = state.get("feature_version", 1)
    words = features(text, version)
    raw = logits(state["weights"], words)
    probs = softmax([x / temperature for x in raw]) if temperature > 0 else softmax(raw)
    if temperature > 0:
        seed = settings.get("seed")
        rng = random.Random(int(seed)) if str(seed or "").strip().lstrip("-").isdigit() else random.Random()
        index = rng.choices(range(len(probs)), weights=probs)[0]
    else:
        index = probs.index(max(probs))
    answer = state["labels"][index]
    finish = "stop"
    for stop in [x for x in settings.get("stop") or [] if isinstance(x, str) and x]:
        if stop in answer:
            answer, finish = answer[:answer.index(stop)], "stop_sequence"
    limit = settings.get("max_output_tokens")
    if limit and str(limit).isdigit() and len(answer.split()) > int(limit):
        answer, finish = " ".join(answer.split()[:int(limit)]), "max_tokens"
    known = {w for row in state["weights"] for w in row}
    tokens = list(dict.fromkeys(lexical_words(text, version)))
    ignored = []
    if str(req.get("system") or "").strip():
        ignored.append("system")
    if req.get("tools"):
        ignored.append("tools")
    if attachments:
        ignored.append("attachments")
    if len(users) > 1 or any(m.get("role") in ("assistant", "tool") for m in messages):
        ignored.append("history")
    order = sorted(range(len(probs)), key=lambda i: -probs[i])[:top_k]
    return dict(engine=engine, step=state.get("best_step", state["step"]) if state.get("reason") and state.get("best_step") is not None else state["step"], finish=finish,
                parts=[dict(type="text", text=answer)],
                alternatives=[dict(text=state["labels"][i], p=probs[i], chosen=i == index) for i in order],
                usage=dict(input_tokens=len(lexical_words(text, version)), output_tokens=len(answer.split())),
                coverage=[sum(1 for w in tokens if w in known), len(tokens)],
                ignored=ignored, latency_ms=round((time.perf_counter() - started) * 1000, 2))


def delete(project_id, files):
    with catalog() as db:
        row = db.execute("SELECT path FROM projects WHERE id=?", (project_id,)).fetchone()
    if not row:
        raise ValueError("Projeto desconhecido.")
    p = Path(row[0])
    removed = False
    if p.is_dir():
        if active(p):
            raise ValueError("Pause o treino antes de excluir.")
        if files:
            meta = load(p / "project.json") if (p / "project.json").exists() else {}
            if meta.get("id") != project_id or not p.name.startswith("mlx-") or p.is_symlink():
                raise ValueError("A pasta não corresponde a este modelo. Nada foi apagado.")
            shutil.rmtree(p)
            removed = True
    with catalog() as db:
        db.execute("DELETE FROM projects WHERE id=?", (project_id,))
    return dict(ok=True, removed=removed)


def run(req):
    action = req["action"]
    if action == "list":
        with catalog() as db:
            projects = [summary(Path(path), pid) for pid, path in db.execute("SELECT id, path FROM projects ORDER BY rowid DESC")]
        disk = shutil.disk_usage(HOME)
        return dict(projects=projects, host=platform.node(), cpu=os.cpu_count(),
                    load=round(os.getloadavg()[0], 2), free=disk.free, disk=disk.total,
                    memory=memory_total(), available=memory_available(), cpu_ticks=cpu_ticks(), system=f"{platform.system()} {platform.machine()}",
                    python=platform.python_version(), now=time.time(),
                    folders=folders())
    if action == "folders":
        path = Path(req.get("path") or Path.home()).expanduser().resolve()
        children = sorted(str(x) for x in path.iterdir() if not x.name.startswith(".") and x.is_dir())
        return dict(path=str(path), parent=str(path.parent), children=children)
    if action in ("upload_begin", "upload_chunk", "upload_cancel"):
        return upload_action(req)
    if action == "create":
        return {"id":create(req)}
    if action == "delete":
        return delete(req["id"], bool(req.get("files")))
    p = locate(req["id"])
    if action == "model_info":
        return model_info(p)
    if action == "generate_start":
        return start_inference(p,req)
    if action in ("generate_status","generate_cancel"):
        folder = job_path(p,req["job"])
        if not folder.is_dir():
            raise ValueError("Geração não encontrada.")
        if action == "generate_cancel":
            (folder/"cancel").touch()
            return {"ok":True}
        status = load(folder/"status.json")
        if status["status"]=="running":
            handle = lock(p,".inference")
            if handle is not None:
                with handle:
                    status=load(folder/"status.json")
                    if status["status"]=="running":
                        status=dict(status="error",error="O processo de inferência foi interrompido antes de concluir.")
                        save(folder/"status.json",status)
        return status
    if action == "generate":
        return generate(p, req)
    if action == "chat":
        return {"answer": generate(p, {"messages":[dict(role="user", content=req["text"])]})["parts"][0]["text"]}
    if action == "pause":
        (p / ".pause").touch()
    elif action == "finish":
        current = load(p/"checkpoint.json")
        if not current["step"]:
            raise ValueError("Aguarde o primeiro checkpoint.")
        handle = lock(p, ".worker")
        if handle is None:
            (p/".finish").touch()
        else:
            with handle:
                current = load(p/"checkpoint.json")
                if not current.get("reason"):
                    finish_checkpoint(p, current)
    elif action in ("start", "continue"):
        handle = lock(p, ".worker")
        if handle is None:
            raise ValueError("O treino já está em execução.")
        with handle:
            inference = lock(p, ".inference")
            if inference is None:
                raise ValueError("Aguarde a geração do Playground terminar antes de iniciar o treino.")
            with inference:
                current = load(p/"checkpoint.json")
                meta = load(p/"project.json")
                if action == "continue":
                    reopen_training(p, current, meta)
                elif current.get("reason") or reached_limit(current["step"], meta["total"]):
                    raise ValueError("Treino já concluído. Use Continuar treino.")
                (p/".pause").unlink(missing_ok=True)
                (p/".finish").unlink(missing_ok=True)
                (p/"error.json").unlink(missing_ok=True)
                live_progress(p, "Inicializando executor", current["step"])
                subprocess.Popen([sys.executable, __file__, "worker", str(p), str(handle.fileno())],
                                 pass_fds=(handle.fileno(),), start_new_session=True,
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        raise ValueError("Ação desconhecida.")
    return {"ok":True}


if __name__ == "__main__":
    if sys.argv[1:2] == ["infer-job"]:
        p, job, fd = Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
        if load(p/"checkpoint.json")["engine"] == LLM and Path(sys.executable).parent != (HOME/"llm-v1/bin"):
            try:
                python = str(llm_python())
                os.set_inheritable(fd,True)
                os.execv(python,[python,__file__,*sys.argv[1:]])
            except Exception as exc:
                save(job_path(p,job)/"status.json",dict(status="error",error=str(exc)))
        else:
            inference_job(p,job,fd)
    elif sys.argv[1:2] == ["infer"]:
        print(json.dumps(llm_answer(Path(sys.argv[2]), json.load(sys.stdin))))
    elif sys.argv[1:2] in (["worker"], ["llm-worker"]):
        folder = Path(sys.argv[2])
        try:
            if sys.argv[1] == "llm-worker":
                llm_train(folder)
            elif load(folder/"project.json").get("engine") == LLM:
                os.environ.setdefault("HF_HOME", str(folder.parent / ".mlx-hf-cache"))
                os.nice(10)
                python = str(llm_python())
                os.execv(python, [python, __file__, "llm-worker", *sys.argv[2:]])
            else:
                train(folder)
        except Exception as exc:
            save(folder / "error.json", str(exc))
            raise
    else:
        try:
            print(json.dumps(run(json.load(sys.stdin))))
        except Exception as exc:
            print(json.dumps({"error":str(exc)}))
