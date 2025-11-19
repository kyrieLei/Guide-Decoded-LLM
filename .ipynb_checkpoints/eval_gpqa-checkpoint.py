# batch_eval_mcq.py
import regex as re
from transformers import AutoModelForCausalLM, AutoTokenizer
import string
import torch
from tqdm import tqdm
import logging
import json
import os
import random
import argparse

# -------------------- utils --------------------
def cal_metric(preds, labels):
    correct = sum(1 for p, l in zip(preds, labels)
                  if str(p).strip().upper() == str(l).strip().upper())
    total = len(labels)
    return correct / total if total > 0 else 0.0


def load_model_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    tokenizer.padding_side = "left"

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype="auto", device_map="auto",attn_implementation="flash_attention_2"
    )
    return model, tokenizer


def build_mc_prompt(item):
    # 生成并打乱选项
    answers = [
        item["Correct Answer"],
        item["Incorrect Answer 1"],
        item["Incorrect Answer 2"],
        item["Incorrect Answer 3"],
    ]
    random.shuffle(answers)
    options = {string.ascii_uppercase[i]: ans for i, ans in enumerate(answers)}
    correct_option = [k for k, v in options.items()
                      if v == item["Correct Answer"]][0]

    # 组题面
    question = item["Question"] + "\n" + "\n".join([f"{k}. {v}" for k, v in options.items()])

    # 标准化输出要求
    instruction = (
        "Please show your choice in the answer field with only the choice letter, "
        "e.g., 'answer': 'C'."
    )
    answer_prompt = f"{question}\n{instruction}"
    messages = [{"role": "user", "content": answer_prompt}]
    return messages, correct_option, answer_prompt


def batched(seq, batch_size):
    for i in range(0, len(seq), batch_size):
        yield seq[i:i + batch_size]


def parse_pred_letter(text):

    m = re.search(r'"?\s*answer\s*"?\s*[:=]\s*["\']?\s*([A-D])\s*["\']?', text, re.I)
    if not m:
        m = re.search(r'\b([A-D])\b', text)
    return m.group(1).upper() if m else text.strip()


# -------------------- batched generation --------------------
def llm_call_batch(batch_messages, model, tokenizer, model_name,
                   temperature=0.6, top_p=0.95, top_k=20,
                   max_new_tokens=512):

    texts = []
    qwen_mode = 'Qwen' in model_name
    for msgs in batch_messages:
        if qwen_mode:
            t = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
        else:
            t = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        texts.append(t)

    enc = tokenizer(texts, padding=True, return_tensors="pt").to(model.device)


    model.eval()
    with torch.no_grad():
        out = model.generate(
            **enc,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )


    prompt_len = enc.input_ids.shape[1]
    gen_ids_list = [out[i, prompt_len:].tolist() for i in range(out.size(0))]

    sep_token_id = 151668 if qwen_mode else None
    thinking_texts, final_texts = [], []
    for ids in gen_ids_list:
        if sep_token_id is not None and sep_token_id in ids:
            j = len(ids) - ids[::-1].index(sep_token_id)
            think_ids, ans_ids = ids[:j], ids[j:]
            thinking_texts.append(tokenizer.decode(think_ids, skip_special_tokens=True).strip("\n"))
            final_texts.append(tokenizer.decode(ans_ids, skip_special_tokens=True).strip("\n"))
        else:
            thinking_texts.append("")
            final_texts.append(tokenizer.decode(ids, skip_special_tokens=True).strip("\n"))
    
    print(final_texts)

    return thinking_texts, final_texts


# -------------------- main --------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    logging.basicConfig(level=logging.INFO)

    ap.add_argument('--test_data_path', type=str, default='./gpqa/gpqa_test.json',
                    help='Path to the dataset file')
    ap.add_argument('--model', type=str, default='Qwen/Qwen3-8B',
                    help='Model name, candidate: meta-llama/Llama-3.1-8B-Instruct')
    ap.add_argument('--output_path', type=str, default='./results/',
                    help='Path to save the results')
    ap.add_argument('--batch_size', type=int, default=1,
                    help='Batch size for batched decoding')
    ap.add_argument('--max_new_tokens', type=int, default=4096,
                    help='Max new tokens for generation')
    ap.add_argument('--temperature', type=float, default=0.6)
    ap.add_argument('--top_p', type=float, default=0.95)
    ap.add_argument('--top_k', type=int, default=20)
    ap.add_argument('--seed', type=int, default=42)

    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)


    model_name = args.model
    model, tokenizer = load_model_tokenizer(model_name)

    # IO
    test_data_path = args.test_data_path
    output_path = args.output_path
    os.makedirs(output_path, exist_ok=True)
    output_file = os.path.join(output_path, f"{model_name.split('/')[-1]}_results.json")

    with open(test_data_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    results = []
    preds, labels = [], []

    pbar = tqdm(total=len(test_data), desc="Evaluating")
    for chunk in batched(test_data, args.batch_size):
        batch_msgs, meta = [], []
        for item in chunk:
            msgs, correct_option, answer_prompt = build_mc_prompt(item)
            batch_msgs.append(msgs)
            meta.append((item, correct_option, answer_prompt))
        print(meta)

        thinking_batch, resp_batch = llm_call_batch(
            batch_messages=batch_msgs,
            model=model,
            tokenizer=tokenizer,
            model_name=model_name,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens
        )

        for (item, correct_option, answer_prompt), thinking_content, pred_answer_init in zip(meta, thinking_batch, resp_batch):

            pred_answer = parse_pred_letter(pred_answer_init)

            results.append({
                'Question': item['Question'],
                'Correct Answer': item['Correct Answer'],
                'Correct Option': correct_option,
                'Predict Option': pred_answer,
                'Response': pred_answer_init,
                'Answer Prompt': answer_prompt,
                'Thinking Content': thinking_content
            })
            preds.append(pred_answer)
            labels.append(correct_option)

        pbar.update(len(chunk))
    pbar.close()

    # 计算准确率 & 保存
    accuracy = cal_metric(preds, labels)
    logging.info(f'Accuracy: {accuracy:.4f}')

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Saved results to: {output_file}")
    print(f"Accuracy: {accuracy:.4f}")

        
### Result




# To achieve optimal performance, we recommend the following settings:

# Sampling Parameters:

# For thinking mode (enable_thinking=True), use Temperature=0.6, TopP=0.95, TopK=20, and MinP=0. DO NOT use greedy decoding, as it can lead to performance degradation and endless repetitions.
# For non-thinking mode (enable_thinking=False), we suggest using Temperature=0.7, TopP=0.8, TopK=20, and MinP=0.
# For supported frameworks, you can adjust the presence_penalty parameter between 0 and 2 to reduce endless repetitions. However, using a higher value may occasionally result in language mixing and a slight decrease in model performance.
# Adequate Output Length: We recommend using an output length of 32,768 tokens for most queries. For benchmarking on highly complex problems, such as those found in math and programming competitions, we suggest setting the max output length to 38,912 tokens. This provides the model with sufficient space to generate detailed and comprehensive responses, thereby enhancing its overall performance.

# Standardize Output Format: We recommend using prompts to standardize model outputs when benchmarking.

# Math Problems: Include "Please reason step by step, and put your final answer within \boxed{}." in the prompt.
# Multiple-Choice Questions: Add the following JSON structure to the prompt to standardize responses: "Please show your choice in the answer field with only the choice letter, e.g., "answer": "C"."