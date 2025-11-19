import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
import argparse
import re
import logging
from tqdm import tqdm
import json
import os
import random
import string


def llm_generation(**kwargs):
    top_k = kwargs.get('top_k_cut', 20)
    temperature = kwargs.get('temperature', 1.0)
    tokenizer  = kwargs['tokenizer']
    prompt     = kwargs['prompt']
    good_model = kwargs['good_model']
    device     = kwargs['device']
    max_new_tokens = kwargs.get('max_new_tokens', 50)
    w = kwargs.get('w', 1.0)
    h_threshold = kwargs.get('h_threshold', 2.5)
    repetition_penalty = kwargs.get('repetition_penalty', 1.0)

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    past_good = None
    generated_ids = input_ids.clone()
    
    for step in range(max_new_tokens):
        cur_input_ids = generated_ids if past_good is None else generated_ids[:, -1:]
        out_good = good_model(input_ids=cur_input_ids, past_key_values=past_good, use_cache=True)
        logits_good = out_good.logits[:, -1, :]
        past_good  = out_good.past_key_values

        
        logits_final = logits_good

        logits_final = logits_final / temperature

        for token_id in set(generated_ids[0].tolist()):
            logits_final[0, token_id] /= repetition_penalty
        
        probs_final = F.softmax(logits_final, dim=-1)
        
        next_token_id = torch.multinomial(probs_final, num_samples=1).item()

        generated_ids = torch.cat(
            [generated_ids, torch.tensor([[next_token_id]], device=device)],
            dim=1
        )
        next_token = tokenizer.decode([next_token_id])

        if next_token_id == tokenizer.eos_token_id:
            break
    final_output = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    return final_output[len(prompt):].strip()

def llm_guided_generation(**kwargs):

    top_k = kwargs.get('top_k_cut', 20)
    temperature = kwargs.get('temperature', 1.0)
    tokenizer  = kwargs['tokenizer']
    prompt     = kwargs['prompt']
    good_model = kwargs['good_model']
    bad_model  = kwargs['bad_model']
    device     = kwargs['device']
    max_new_tokens = kwargs.get('max_new_tokens', 50)
    w = kwargs.get('w', 1.0)
    h_threshold = kwargs.get('h_threshold', 2.5)
    repetition_penalty = kwargs.get('repetition_penalty', 1.0)

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    past_good = None
    past_bad  = None
    generated_ids = input_ids.clone()
    
    for step in range(max_new_tokens):
        cur_input_ids = generated_ids if past_good is None else generated_ids[:, -1:]
        out_good = good_model(input_ids=cur_input_ids, past_key_values=past_good, use_cache=True)
        logits_good = out_good.logits[:, -1, :]
        past_good  = out_good.past_key_values

        probs_good = F.softmax(logits_good, dim=-1)
        entropy   = -(probs_good * probs_good.log()).sum().item()

        min_token_not_control = len(generated_ids[0]) > 0 

        if entropy > h_threshold and min_token_not_control:
            out_bad = bad_model(input_ids=cur_input_ids, past_key_values=past_bad, use_cache=True)
            logits_bad = out_bad.logits[:, -1, :]
            past_bad = out_bad.past_key_values
            
            logits_good_clone = logits_good.clone()
            logits_bad_clone  = logits_bad.clone()
            topk_good = torch.topk(logits_good_clone, k=top_k, dim=-1).indices
            topk_bad  = torch.topk(logits_bad_clone, k=top_k, dim=-1).indices
            intersect_tokens = set(topk_good[0].tolist()) & set(topk_bad[0].tolist())

            for token_id in intersect_tokens:
                logits_good_clone[0, token_id] -= w * logits_bad_clone[0, token_id]

            logits_final = logits_good_clone
        else:
            logits_final = logits_good

        logits_final = logits_final / temperature

        for token_id in set(generated_ids[0].tolist()):
            logits_final[0, token_id] /= repetition_penalty
        
        probs_final = F.softmax(logits_final, dim=-1)
        
        next_token_id = torch.multinomial(probs_final, num_samples=1).item()

        generated_ids = torch.cat(
            [generated_ids, torch.tensor([[next_token_id]], device=device)],
            dim=1
        )
        next_token = tokenizer.decode([next_token_id])

        # print(f"[{step:02d}] | Entropy={entropy:.4f} | w={w:.2f} | NextToken='{next_token.strip()}'")

        if next_token_id == tokenizer.eos_token_id:
            break
    final_output = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    return final_output[len(prompt):].strip()


def extract_choice(text):
    match = re.search(r"\\boxed\{([A-D])\}", text)
    return match.group(1) if match else text


def cal_metric(preds, labels):
    correct = sum([1 if p == l else 0 for p, l in zip(preds, labels)])
    total = len(labels)
    accuracy = correct / total if total > 0 else 0

    return accuracy

def worker(data, **kwargs):
    
    question = data['Question']
    answers = [
        data["Correct Answer"],
        data["Incorrect Answer 1"],
        data["Incorrect Answer 2"],
        data["Incorrect Answer 3"],
    ]
    random.shuffle(answers)
    options = {string.ascii_uppercase[i]: ans for i, ans in enumerate(answers)}
    correct_option = [k for k, v in options.items() if v == data["Correct Answer"]][0]

    question = question + "\n" + "\n".join([f"{k}. {v}" for k, v in options.items()])

    instruction = "Please show your choice in the answer field with only the choice letter, e.g., 'answer': 'C'."

    answer_prompt = f"{question}\n{instruction}"
    kwargs['prompt'] = answer_prompt


    final_output = llm_guided_generation(**kwargs)
    torch.cuda.empty_cache()
    final_output_vanilla = llm_generation(**kwargs)

    pred_answer = extract_choice(final_output)
    pred_answer_vanilla = extract_choice(final_output_vanilla)


    return {
        'Question': data['Question'],
        'Correct Answer': data['Correct Answer'],
        "Correct Option": correct_option,
        "Predict Option": pred_answer,
        "Predict Option Vanilla": pred_answer_vanilla,
        'Response': final_output,
        'Response Vanilla': final_output_vanilla,
        'Answer Prompt': answer_prompt
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    logging.basicConfig(level=logging.INFO)
    ap.add_argument('--test_data_path', type=str, default='./gpqa/gpqa_test.json', help='Path to the dataset file')
    ap.add_argument('--output_path', type=str, default='./results/', help='Path to save the results')
    
    ap.add_argument('--model_good', type=str, default='Qwen/Qwen3-4B', help='Good model name or path')
    ap.add_argument('--model_bad', type=str, default='Qwen/Qwen3-1.7B', help='Bad model name or path')
    ap.add_argument('--top_k_cut', type=int, default=20, help='Top K tokens to consider from both models')
    ap.add_argument('--temperature', type=float, default=0.6, help='Temperature for sampling')
    ap.add_argument('--top_k', type=int, default=20, help='Top K tokens for intersection')
    ap.add_argument('--top_p', type=float, default=0.9, help='Top P for nucleus sampling')
    ap.add_argument('--w', type=float, default=1.0, help='Weight to customize the influence of the good model')
    ap.add_argument('--h_threshold', type=float, default=1.2, help='Entropy threshold to switch between models')
    ap.add_argument('--max_new_tokens', type=int, default=512, help='Maximum number of tokens to generate')
    ap.add_argument('--repetition_penalty', type=float, default=1.2, help='Length penalty for generation')
    ap.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    

    test_data_path = args.test_data_path
    output_path = args.output_path
    if not os.path.exists(output_path):
        os.makedirs(output_path)


    with open(test_data_path, 'r') as f:
        test_data = json.load(f)
    test_data = random.sample(test_data, 100)

    device = torch.device("cuda:4") 

    good_model_name = args.model_good
    bad_model_name  = args.model_bad

    output_file = os.path.join(output_path, f"{good_model_name.split('/')[-1]}_results.jsonl")
    output_file_vanilla = os.path.join(output_path, f"{good_model_name.split('/')[-1]}_results_vanilla.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(good_model_name)
    good_model = AutoModelForCausalLM.from_pretrained(
        good_model_name,
        dtype=torch.bfloat16,
        device_map=None,
        attn_implementation='flash_attention_2'   
    ).to(device)
    good_model.eval()

    bad_model = AutoModelForCausalLM.from_pretrained(
        bad_model_name,
        dtype=torch.bfloat16,
        device_map=None,
        attn_implementation='flash_attention_2'
    ).to(device)
    bad_model.eval()

    device = good_model.device

    kwargs = {
        'tokenizer': tokenizer,
        'good_model': good_model,
        'bad_model': bad_model,
        'device': device,
        'top_k_cut': args.top_k_cut,
        'temperature': args.temperature,
        'w': args.w,
        'h_threshold': args.h_threshold,
        'max_new_tokens': args.max_new_tokens,
        'repetition_penalty': args.repetition_penalty,
    }

    results = []
    results_vanilla = []

    for item in tqdm(test_data, total=len(test_data)):

        result = worker(item, **kwargs)
        with open(output_file, 'a') as f:
            f.write(json.dumps(result) + '\n')
        results.append(result)
    
    preds = [res['Predict Option'] for res in results]
    labels = [res['Correct Option'] for res in results]
    accuracy = cal_metric(preds, labels)
    print(f"Guided LLM Accuracy: {accuracy*100:.2f}%")
    preds_vanilla = [res['Predict Option Vanilla'] for res in results_vanilla]
    labels_vanilla = [res['Correct Option'] for res in results_vanilla]
    accuracy_vanilla = cal_metric(preds_vanilla, labels_vanilla)
    print(f"Vanilla LLM Accuracy: {accuracy_vanilla*100:.2f}%")


    


