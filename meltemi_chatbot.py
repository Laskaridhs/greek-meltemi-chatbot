import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from huggingface_hub import login

# Προαιρετική σύνδεση με Hugging Face αν έχει οριστεί HF_TOKEN
hf_token = os.getenv("HF_TOKEN")
if hf_token:
    login(token=hf_token)

# Έρήση GPU ή CPU fallback
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Έρήση συσκευής:", device)

# Όνομα του μοντέλου
model_name = "ilsp/Meltemi-7B-Instruct-v1.5"

# Φόρτωση tokenizer και μοντέλου σε float16 (fp16)
tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True
)

# Δημιουργία pipeline συνομιλίας
chatbot = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    device_map="auto"
)

context_instruction = (
    "Είσαι ένας φιλικός, συνεπής και ευγενικός βοηθός τεχνητής νοημοσύνης. "
    "Μιλάς με απλό και προσιτό τρόπο και προσπαθείς να απαντάς με ακρίβεια και συνέπεια."
)
chat_history = ""
MAX_HISTORY_LENGTH = 1000

def meltemi_chat(prompt, history=""):
    full_prompt = context_instruction + "\n" + history + f"\nΈρήστης: {prompt}\nΒοηθός:"
    if len(full_prompt) > MAX_HISTORY_LENGTH:
        full_prompt = full_prompt[-MAX_HISTORY_LENGTH:]

    response = chatbot(
        full_prompt,
        max_new_tokens=150,
        temperature=0.6,
        top_p=0.8,
        repetition_penalty=1.05,
        do_sample=True
    )
    reply = response[0]['generated_text'].split("Βοηθός:")[-1].strip()
    return reply

if __name__ == "__main__":
    print("΀ληκτρολόγησε 'clear' για καθαρισμό ιστορικού ά 'exit' για έξοδο.")
    while True:
        user_input = input("Εσύ: ")
        if user_input.lower().strip() == "exit":
            break
        elif user_input.lower().strip() == "clear":
            chat_history = ""
            print("Η συνομιλία μηδενίστηκε.")
        else:
            answer = meltemi_chat(user_input, chat_history)
            chat_history += f"\nΧρήστης: {user_input}\n\nΒοηθός: {answer}\n"
            print(f"\nΒοηθός: {answer}\n")
