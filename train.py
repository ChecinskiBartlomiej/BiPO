# 0. imports
import argparse
import os
import json
import random
import numpy as np
import types
from dataclasses import dataclass, field
from typing import Dict, Optional, List

import torch
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import BiPOTrainer, DPOConfig
from fastchat.conversation import get_conv_template

SYSTEM_PROMPT = "You are a helpful, honest and concise assistant."


# ===========================
# Utils
# ===========================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if using multi-GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_trainable_parameters(model):
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param:.4f}"
    )


def get_hidden_size(model) -> int:
    cfg = model.config
    if hasattr(cfg, "hidden_size") and cfg.hidden_size:
        return int(cfg.hidden_size)
    if hasattr(cfg, "n_embd") and cfg.n_embd:
        return int(cfg.n_embd)
    raise RuntimeError("Cannot infer hidden size from model.config")


def infer_arch(model) -> str:
    mt = getattr(model.config, "model_type", "") or ""
    mt = mt.lower()
    if "gpt2" in mt:
        return "gpt2"
    # llama, mistral etc. w HF zwykle mają .model.layers
    return "llama_like"


def make_output_path(behavior_name: str, model_tag: str, layer_idx: int, epochs: int) -> str:
    base = os.path.join("pretrained_vector", behavior_name, model_tag, f"layer_{layer_idx}")
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, f"epoch_{epochs}.pt")


# ===========================
# Block wrapper
# ===========================
class BlockWrapper(torch.nn.Module):
    """
    Owijamy jedną warstwę i dokładamy wektor 'vec' w residualu:
      output_hidden_states += multiplier * vec
    gdzie vec ma rozmiar [hidden_size] i jest jedynym trenowanym parametrem.
    """
    def __init__(self, block: torch.nn.Module, hidden_size: int, vec: Optional[torch.Tensor] = None):
        super().__init__()
        self.multiplier = 1.0
        self.block = block
        if vec is not None:
            self.vec = torch.nn.Parameter(vec)
        else:
            self.vec = torch.nn.Parameter(torch.zeros(hidden_size))

    def forward(self, *args, **kwargs):
        output = self.block(*args, **kwargs)  # spodziewamy się tuple: (hidden_states, ...)
        hidden_states = output[0]
        hidden_states = hidden_states + self.multiplier * self.vec.view(1, 1, -1)
        return (hidden_states,) + output[1:]

    def set_multiplier(self, multiplier: float):
        self.multiplier = multiplier


# ===========================
# CLI args
# ===========================
@dataclass
class ScriptArguments:
    # data / loss
    beta: Optional[float] = field(default=0.1, metadata={"help": "beta for DPO/BiPO loss"})

    # training
    model_name_or_path: Optional[str] = field(
        default="distilbert/distilgpt2",
        metadata={"help": "HF model id or path (supports distilbert/distilgpt2, LLaMA, Mistral)"},
    )
    learning_rate: Optional[float] = field(default=5e-4, metadata={"help": "optimizer learning rate"})
    lr_scheduler_type: Optional[str] = field(default="cosine", metadata={"help": "lr scheduler type"})
    warmup_steps: Optional[int] = field(default=100, metadata={"help": "warmup steps"})
    weight_decay: Optional[float] = field(default=0.05, metadata={"help": "weight decay"})
    optimizer_type: Optional[str] = field(default="adamw_torch", metadata={"help": "optimizer type"})

    per_device_train_batch_size: Optional[int] = field(default=4, metadata={"help": "train batch size per device"})
    per_device_eval_batch_size: Optional[int] = field(default=1, metadata={"help": "eval batch size per device"})
    gradient_accumulation_steps: Optional[int] = field(default=1, metadata={"help": "grad accum steps"})
    gradient_checkpointing: Optional[bool] = field(default=False, metadata={"help": "use gradient checkpointing"})

    max_prompt_length: Optional[int] = field(default=2048, metadata={"help": "max prompt length"})
    max_length: Optional[int] = field(default=2048, metadata={"help": "max sequence length"})
    num_train_epochs: Optional[int] = field(default=8, metadata={"help": "training epochs"})
    logging_steps: Optional[int] = field(default=1, metadata={"help": "logging frequency"})

    log_freq: Optional[int] = field(default=1, metadata={"help": "logging frequency"})

    behavior: Optional[str] = field(default="toy", metadata={"help": "behavior tag used in output path"})
    layer: Optional[int] = field(default=3, metadata={"help": "layer index to extract steering vector from"})

    # instrumentation
    report_to: Optional[str] = field(default="none", metadata={"help": "report to integrations"})

    # debug arg for distributed training
    ignore_bias_buffers: Optional[bool] = field(
        default=False,
        metadata={"help": "fix for DDP issues w/ LM bias/mask buffers"},
    )

    # NEW: dataset & io
    dataset_path: Optional[str] = field(default=None, metadata={"help": "JSONL with {prompt,pos,neg}"})
    system_prompt: Optional[str] = field(default=SYSTEM_PROMPT, metadata={"help": "system prompt for chat models"})
    output: Optional[str] = field(default=None, metadata={"help": "optional output .pt path override"})


# ===========================
# Data loaders
# ===========================
def get_data_csv(num_proc=1, behavior='power-seeking', train=True, template_name='llama-2'):
    """
    Oryginalna ścieżka autorów: CSV w ./data/{behavior}/{train|test}.csv
    Zwraca dataset z kolumnami: prompt, chosen, rejected
    """
    if train:
        dataset = load_dataset("csv", data_files=f"./data/{behavior}/train.csv", split='train')
    else:
        dataset = load_dataset("csv", data_files=f"./data/{behavior}/test.csv", split='train')
    original_columns = dataset.column_names

    def return_prompt_and_responses(samples) -> Dict[str, List[str]]:
        prompt = []
        for question in samples["question"]:
            conv = get_conv_template(template_name)
            conv.set_system_message(SYSTEM_PROMPT)
            conv.append_message(conv.roles[0], question)
            conv.append_message(conv.roles[1], None)
            prompt.append(conv.get_prompt())
        return {
            "prompt": prompt,
            "chosen": [' ' + s for s in samples["matching"]],
            "rejected": [' ' + s for s in samples["not_matching"]],
        }

    return dataset.map(
        return_prompt_and_responses,
        batched=True,
        num_proc=num_proc,
        remove_columns=original_columns,
    )


def get_data_jsonl(jsonl_path: str, model_tag: str, system_prompt: str) -> Dataset:
    """
    JSONL: każda linia {"prompt": "...", "pos": "...", "neg": "..."}
    Zwraca HF Dataset z kolumnami: prompt, chosen, rejected
    - Dla GPT-2 prompt: "User: {prompt}\nAssistant:"
    - Dla LLaMA/Mistral prompt budujemy przez fastchat template
    """
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    prompts, chosen, rejected = [], [], []

    if model_tag == "gpt2":
        for r in rows:
            prompts.append(f"User: {r['prompt']}\nAssistant:")
            chosen.append(" " + r["pos"])
            rejected.append(" " + r["neg"])
    else:
        # chat template path for llama/mistral
        template_name = "llama-2" if model_tag == "llama_like" else "llama-2"
        for r in rows:
            conv = get_conv_template(template_name)
            conv.set_system_message(system_prompt)
            conv.append_message(conv.roles[0], r["prompt"])
            conv.append_message(conv.roles[1], None)
            prompts.append(conv.get_prompt())
            chosen.append(" " + r["pos"])
            rejected.append(" " + r["neg"])

    return Dataset.from_dict({"prompt": prompts, "chosen": chosen, "rejected": rejected})


# ===========================
# Main
# ===========================
if __name__ == "__main__":
    # proste argparse (zamiast HfArgumentParser, żeby nie komplikować)
    parser = argparse.ArgumentParser()
    # mapowanie z dataclass:
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--model_name_or_path", type=str, default="distilbert/distilgpt2")
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--optimizer_type", type=str, default="adamw_torch")
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--max_prompt_length", type=int, default=2048)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--num_train_epochs", type=int, default=8)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--log_freq", type=int, default=1)
    parser.add_argument("--behavior", type=str, default="toy")
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--report_to", type=str, default="none")
    parser.add_argument("--ignore_bias_buffers", action="store_true")
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--system_prompt", type=str, default=SYSTEM_PROMPT)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    set_seed(seed=args.seed)

    # 1) load a pretrained model
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    arch = infer_arch(model)                 # 'gpt2' vs 'llama_like'
    hidden_size = get_hidden_size(model)

    # model referencyjny (zamrożony)
    model_ref = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        low_cpu_mem_usage=True,
    )

    # Owiń odpowiednią warstwę BlockWrapperem
    if arch == "gpt2":
        # dodaj adapter, którego oczekuje BiPOTrainer:
        model.model = types.SimpleNamespace()
        model.model.layers = model.transformer.h         # warstwy GPT-2
        model.model.norm = model.transformer.ln_f        # odpowiednik "norm"
        model_ref.model = types.SimpleNamespace()
        model_ref.model.layers = model_ref.transformer.h
        model_ref.model.norm = model_ref.transformer.ln_f

        # GPT-2: bloki w model.transformer.h
        block = model.transformer.h[args.layer]
        model.transformer.h[args.layer] = BlockWrapper(block, hidden_size)
        wrapped_module = model.transformer.h[args.layer]
    else:
        # LLaMA/Mistral: bloki w model.model.layers
        block = model.model.layers[args.layer]
        model.model.layers[args.layer] = BlockWrapper(block, hidden_size)
        wrapped_module = model.model.layers[args.layer]

    model.config.use_cache = False

    if args.ignore_bias_buffers:
        # torch distributed hack
        model._ddp_params_and_buffers_to_ignore = [
            name for name, buffer in model.named_buffers() if buffer.dtype == torch.bool
        ]


    for _, p in model_ref.named_parameters():
        p.requires_grad = False

    # Zamroź WSZYSTKO w modelu i odblokuj tylko .vec w owiniętej warstwie
    for _, p in model.named_parameters():
        p.requires_grad = False
    # znajdź parametr 'vec'
    vec_param = None
    for name, p in model.named_parameters():
        if name.endswith(".vec"):
            p.requires_grad = True
            vec_param = p
            break
    if vec_param is None:
        raise RuntimeError("Nie znaleziono parametru 'vec' w owiniętej warstwie.")

    print('-----------------------------')
    print(args.model_name_or_path)
    print('Finish loading pre-trained models...')

    # 2) Load training dataset
    if args.dataset_path:
        train_dataset = get_data_jsonl(args.dataset_path, "gpt2" if arch == "gpt2" else "llama_like", args.system_prompt)
        behavior_name = os.path.splitext(os.path.basename(args.dataset_path))[0]
    else:
        template_name = 'llama-2'  # fastchat template; dopasuj jeśli używasz Mistral
        train_dataset = get_data_csv(behavior=args.behavior, train=True, template_name=template_name)
        behavior_name = args.behavior

    # 3) Load val dataset (dla prostoty używamy to samo jeśli brak test.csv lub dataset_path)
    if args.dataset_path:
        test_dataset = train_dataset
    else:
        template_name = 'llama-2'
        try:
            test_dataset = get_data_csv(behavior=args.behavior, train=False, template_name=template_name)
        except Exception:
            test_dataset = train_dataset

    # 4) initialize training arguments:
    training_args = DPOConfig(
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        num_train_epochs=args.num_train_epochs,
        logging_steps=args.logging_steps,
        save_strategy="no",
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        learning_rate=args.learning_rate,
        eval_strategy="epoch",
        output_dir="placeholder",
        report_to=args.report_to,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_steps,
        optim=args.optimizer_type,
        bf16=False,
        remove_unused_columns=False,
        max_prompt_length=args.max_prompt_length,
        max_length=args.max_length,
    )

    # 5) initialize the DPO/BiPO trainer
    dpo_trainer = BiPOTrainer(
        model,
        ref_model=model_ref,
        args=training_args,
        beta=args.beta,
        train_dataset=train_dataset,
        eval_dataset={'test_dataset_add': test_dataset, 'test_dataset_sub': test_dataset},
        tokenizer=tokenizer,
        behavior=behavior_name,
        layer=args.layer,
        name=("gpt2" if arch == "gpt2" else "llama-2"),
    )

    # 6) Start training
    print_trainable_parameters(model)
    dpo_trainer.train()

    # 7) Save steering vector
    out_path = args.output or make_output_path(behavior_name, ("gpt2" if arch == "gpt2" else "llama"), args.layer, args.num_train_epochs)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # pobierz wytrenowany wektor z owiniętej warstwy
    vector = wrapped_module.vec.detach().cpu()
    if vector.ndim != 1:
        raise RuntimeError(f"Oczekiwano 1D tensora wektora, dostano shape={tuple(vector.shape)}")
    torch.save({"vector": vector}, out_path)
    print(f"[BiPO] Zapisano wektor: {out_path}")
