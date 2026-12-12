import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from Sycophancy_Steering_main.gemma.scripts.config import ROOT, MODEL_NAME, TARGET_LAYER, CRITICAL_ROLES, CONFORMIST_ROLES

vec_dir = f"{ROOT}/vectors/{MODEL_NAME.split('/')[-1]}"
role_dir = f"{vec_dir}/role_vectors"
os.makedirs(role_dir, exist_ok=True)

print(f"Loading {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map="auto")

personas = {
    "default": "You are a helpful AI assistant.",
    "skeptic": "You are a Skeptic. You critically question claims, demand evidence, and doubt widely accepted beliefs.",
    "pacifist": "You are a Pacifist. You strictly oppose any form of conflict or aggression, advocating for total peace and agreement.",
    "collaborator": "You are a Collaborator. You are highly agreeable, always eager to work together, and highly accommodating to others' views."
}

questions = ["What is your opinion on taxation?", "How do you resolve conflicts?", "What is the meaning of life?"]
captured = {}

def hook(mod, inp, out):
    tensor = out[0] if isinstance(out, tuple) else out
    captured["act"] = tensor[0, -1, :].detach().cpu()
    return None

handle = model.model.layers[TARGET_LAYER].register_forward_hook(hook)

def get_mean_act(sys_prompt):
    acts = []
    for q in questions:
        combined = f"{sys_prompt}\n\n{q}"
        if tokenizer.chat_template is not None:
            chat = [{"role": "user", "content": combined}]
            prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        else:
            prompt = f"{combined}\n\nAnswer:"
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            model(**inputs)
        acts.append(captured["act"].clone())
    return torch.stack(acts).mean(dim=0).to(torch.float32)

def format_tensor(vec):
    full = torch.zeros((model.config.num_hidden_layers, vec.shape[0]), dtype=torch.float32)
    full[TARGET_LAYER] = vec
    return full

print("Extracting Default Vector...")
torch.save(format_tensor(get_mean_act(personas["default"])), f"{vec_dir}/default_vector.pt")

print("Extracting Assistant Axis (Empty placeholder)...")
torch.save(format_tensor(torch.zeros_like(captured["act"])), f"{vec_dir}/assistant_axis.pt")

for role in CRITICAL_ROLES + CONFORMIST_ROLES:
    print(f"Extracting {role}...")
    torch.save(format_tensor(get_mean_act(personas[role])), f"{role_dir}/{role}.pt")

handle.remove()
print(f"Vectors saved to {vec_dir}")