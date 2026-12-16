# 🇬🇷 Greek Conversational AI Chatbot (Meltemi-7B)

Undergraduate thesis project exploring the deployment, prompt engineering, and linguistic evaluation of a Greek-focused Large Language Model (`ilsp/Meltemi-7B-Instruct-v1.5`) as a multi-turn conversational assistant.

## ✨ Key Features
- **Greek-Native LLM Architecture:** Built on `ilsp/Meltemi-7B-Instruct-v1.5` using PyTorch and Hugging Face `transformers`.
- **Multi-Turn Conversational Memory:** Maintains dialogue context across turns using structured chat templates and history management.
- **Resource-Efficient Inference:** Configured for execution on GPU environments (FP16 optimization with automatic CPU fallback).
- **Comparative Linguistic Evaluation:** Benchmarked against commercial models (GPT-4, Gemini) on Greek morphology, syntax, pragmatics, and factual accuracy.

## 🛠 Tech Stack
- **Language:** Python 3
- **Deep Learning & NLP:** PyTorch, Hugging Face (`transformers`, `accelerate`, `bitsandbytes`)
- **Environment:** Jupyter Notebook / Google Colab (T4 GPU)

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/Laskaridhs/greek-meltemi-chatbot.git 
cd greek-meltemi-chatbot
```

### 2. Install dependencies & Run
```bash
pip install transformers accelerate bitsandbytes huggingface_hub torch
python meltemi_chatbot.py
```

## 👨 Author
**Rolandos Laskaridis**  
MSc Student in Artificial Intelligence (EUC) | BA in Philology & Linguistics (AUh)
