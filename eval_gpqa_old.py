import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

device = torch.device("cuda:0")  # 强制使用 cuda:0

good_model_name = "Qwen/Qwen3-8B"
bad_model_name  = "Qwen/Qwen3-1.7B"

tokenizer = AutoTokenizer.from_pretrained(good_model_name)

good_model = AutoModelForCausalLM.from_pretrained(
    good_model_name,
    torch_dtype=torch.bfloat16,
    device_map=None   # 指定不自动分配
).to(device)
good_model.eval()

bad_model = AutoModelForCausalLM.from_pretrained(
    bad_model_name,
    torch_dtype=torch.bfloat16,
    device_map=None
).to(device)
bad_model.eval()

device = good_model.device 

# —— 2. 超参数 & prompt ——  
w_high = 1.0
w_low  = 0.0
H_threshold = 2.5
F_tokens = ["Final", "Answer", "}", ".", "boxed{"]

prompt = "Two quantum states with energies E1 and E2 have a lifetime of 10^-9 sec and 10^-8 sec, respectively. We want to clearly distinguish these two energy levels. Which one of the following options could be their energy difference so that they can be clearly resolved?\n"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

# 初始化 past_key_values for both models
past_good = None
past_bad  = None

generated_ids = input_ids.clone()

max_new_tokens = 50

# —— 3. 解码循环 ——  
for step in range(max_new_tokens):
    # 取好模型新的 logits
    out_good = good_model(input_ids=generated_ids[:, -1:], past_key_values=past_good, use_cache=True)
    logits_good = out_good.logits[:, -1, :]        # shape: [batch=1, vocab_size]
    past_good  = out_good.past_key_values

    # 取坏模型新的 logits
    out_bad  = bad_model(input_ids=generated_ids[:, -1:], past_key_values=past_bad, use_cache=True)
    logits_bad  = out_bad.logits[:, -1, :]
    past_bad   = out_bad.past_key_values

    # 计算熵（基于好模型分布）
    probs_good = F.softmax(logits_good, dim=-1)
    entropy   = -(probs_good * probs_good.log()).sum().item()

    # 判断阶段
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    if any(tok in generated_text for tok in F_tokens):
        w = w_low
        phase = "Formatting"
    elif entropy > H_threshold:
        w = w_high
        phase = "High-Entropy"
    else:
        w = 0.5 * w_high
        phase = "Normal"

    # 融合 logits：logits_final = logits_good - w * logits_bad
    logits_final = logits_good - w * logits_bad

    # 采样下一个 token（也可以改为 greedy）
    probs_final = F.softmax(logits_final, dim=-1)
    next_token_id = torch.multinomial(probs_final, num_samples=1).item()

    # 更新生成
    generated_ids = torch.cat(
        [generated_ids, torch.tensor([[next_token_id]], device=device)],
        dim=1
    )

    next_token = tokenizer.decode([next_token_id])
    print(f"[{step:02d}] Phase={phase} | Entropy={entropy:.4f} | w={w:.2f} | NextToken='{next_token.strip()}'")

    # 停止条件
    if next_token_id == tokenizer.eos_token_id:
        break

# —— 4. 输出结果 ——  
final_output = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
print("\n=== Final Output ===")
print(final_output)
