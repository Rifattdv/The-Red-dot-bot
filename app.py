# app.py
import os
import json
import time
import requests
from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# CONFIG (use env vars in production)
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")  # set this in your environment
MODEL_NAME = os.environ.get("MODEL_NAME", "microsoft/DialoGPT-small")
MEMORY_FILE = "memory.json"
KNOWLEDGE_FILE = "knowledge.txt"

# Load static knowledge
if os.path.exists(KNOWLEDGE_FILE):
    with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
        BOT_KNOWLEDGE = f.read()
else:
    BOT_KNOWLEDGE = "I am The Red Dot Bot, created by Dewan Efaj Tahamid Rifat under Lunvex Labs."

# Create memory file if missing
if not os.path.exists(MEMORY_FILE):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump({}, f)

# Load tokenizer & model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Loading model:", MODEL_NAME, "on device", device)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.to(device)
model.eval()
print("Model loaded.")

app = FastAPI()

def load_memory():
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def save_memory(mem):
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(mem, f, ensure_ascii=False, indent=2)

def append_memory(user_id: str, role: str, text: str, max_turns=50):
    mem = load_memory()
    user_mem = mem.get(user_id, [])
    user_mem.append({"role": role, "text": text, "time": time.time()})
    # keep only last max_turns
    user_mem = user_mem[-max_turns:]
    mem[user_id] = user_mem
    save_memory(mem)

def build_prompt(user_id: str, user_text: str, max_history=8):
    mem = load_memory()
    history = mem.get(user_id, [])[-max_history:]
    history_text = "\n".join([f"{m['role']}: {m['text']}" for m in history])
    prompt = f"{BOT_KNOWLEDGE}\n\nConversation history:\n{history_text}\nUser: {user_text}\nBot:"
    return prompt

def generate_reply(prompt: str, max_new_tokens: int = 150):
    try:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)
        out = model.generate(**inputs,
                             max_new_tokens=max_new_tokens,
                             do_sample=True,
                             top_k=50,
                             top_p=0.95,
                             temperature=0.7,
                             pad_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        # The model may repeat the prompt; keep only generated part after the last "Bot:" if present
        if "Bot:" in text:
            text = text.split("Bot:")[-1].strip()
        return text
    except Exception as e:
        return f"⚠️ Model error: {e}"

def send_telegram_message(chat_id: int, text: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": chat_id,
        # wrap in <pre> so code/text keeps monospace; Telegram supports HTML parse_mode
        "text": f"<pre>{text}</pre>",
        "parse_mode": "HTML",
        "disable_web_page_preview": True
    }
    try:
        requests.post(url, json=payload, timeout=10)
    except Exception as e:
        print("Failed sending message:", e)

@app.post("/webhook/{token}")
async def telegram_webhook(token: str, req: Request):
    if TELEGRAM_TOKEN is None or token != TELEGRAM_TOKEN:
        raise HTTPException(status_code=403, detail="Invalid token")
    update = await req.json()
    # only handle text messages
    msg = update.get("message") or update.get("edited_message")
    if not msg or "text" not in msg:
        return {"ok": True}
    chat_id = msg["chat"]["id"]
    user_text = msg["text"]
    user_id = str(chat_id)

    # save user message to memory
    append_memory(user_id, "User", user_text)

    # build prompt including knowledge + limited history
    prompt = build_prompt(user_id, user_text)

    reply = generate_reply(prompt)

    # save bot reply to memory
    append_memory(user_id, "Bot", reply)

    # send back to Telegram
    send_telegram_message(chat_id, reply)
    return {"ok": True}

# small test endpoint
class Query(BaseModel):
    text: str

@app.post("/generate")
async def generate(query: Query):
    prompt = f"{BOT_KNOWLEDGE}\nUser: {query.text}\nBot:"
    reply = generate_reply(prompt)
    return {"reply": reply}

# health check
@app.get("/health")
def health():
    return {"status": "ok"}
