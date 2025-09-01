import json
import os
import bitsandbytes as bnb
import torch
import torch.nn as nn
import transformers

from tqdm import tqdm
from datasets import load_dataset, Dataset
from huggingface_hub import notebook_login
from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

def load_model(model_name):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        trust_remote_code=True,
        quantization_config=bnb_config
    )
    model.gradient_checkpointing_enable()
    model = prepare_model_for_kbit_training(model)

    config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj","up_proj","o_proj","k_proj","down_proj","gate_proj","v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, config)
    print_trainable_parameters(model)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer

def print_trainable_parameters(model):
    trainable_params = 0
    all_param = 0

    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(f"trainable params: {trainable_params} || all params: {all_param} || trainables%: {100 * trainable_params / all_param}")

def generate_prompt(question, answer):
        return f"""
    [INST] <<SYS>>
    Bạn là một chuyên gia về tham vấn sức khỏe tâm thần. Bạn sẽ nhận câu hỏi của người bệnh, hãy trả lời hoặc đưa ra lời khuyên dành cho họ.
    <</SYS>>

    Hãy trả lời câu hỏi sau.
    Câu hỏi: {question}
    Trả lời: {answer} [/INST]
    """.strip()

def generate_and_tokenize_prompt(question, answer, tokenizer):
    full_prompt = generate_prompt(question, answer)
    tokenized_full_prompt = tokenizer(
        full_prompt,
        padding=True,
        truncation=True,
        return_tensors='pt')
    
    return {'input_ids': tokenized_full_prompt['input_ids'].squeeze(), 'attention_mask': tokenized_full_prompt['attention_mask'].squeeze()}

def load_dataset(dataset_name, tokenizer):
    data = load_dataset(dataset_name)
    training_samples = []
    for sample in tqdm(data['train']):
        question = sample['Context_translated']
        answer = sample['Response_translated']
        if not question or not answer:
            print("Skipping empty sample")
            continue

        training_sample = generate_and_tokenize_prompt(question, answer, tokenizer)
        training_samples.append(training_sample)

    choices_data = Dataset.from_list(training_samples)
    total_samples = len(choices_data)
    train_data = choices_data.select(range(total_samples - 100))
    test_data = choices_data.select(range(total_samples - 100, total_samples))
    
    return train_data, test_data

def train(model, tokenizer, train_data, test_data, epochs=1, save_dir='trained_model'):
    training_args = transformers.TrainingArguments(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        num_train_epochs=epochs,
        learning_rate=2e-4,
        fp16=True,
        save_total_limit=5,
        logging_steps=10,
        output_dir="experiments",
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        eval_strategy="steps",
        load_best_model_at_end = True,
    )

    trainer = transformers.Trainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=test_data,
        args=training_args,
        data_collator=transformers.DataCollatorForLanguageModeling(tokenizer, mlm=False)
    )
    model.config.use_cache = False
    trainer.train()
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

if __name__ == "main":
    model, tokenizer = load_model('unsloth/Llama-3.2-3B-Instruct')
    train_data, test_data = load_dataset('thailevann/mental_health_vi_1', tokenizer)
    train(model, tokenizer, train_data, test_data)