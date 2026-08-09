import gradio as gr
import spaces
import re
import pickle
import torch
import numpy as np
import faiss
from collections import defaultdict
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from rank_bm25 import BM25Okapi

print("Loading infrastructure into memory...")

# 1. Load Retrieval Models
retriever_model = SentenceTransformer('all-MiniLM-L6-v2')
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512)

# 2. Load Pre-computed Indices
faiss_index = faiss.read_index("faiss_dense.index_v2")
with open("hybrid_kb_texts.pkl", "rb") as f:
    kb_texts = pickle.load(f)
with open("bm25_index.pkl", "rb") as f:
    bm25 = pickle.load(f)

# 3. Load Qwen LLM Arbiter (4-bit)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

llm_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
llm_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct", 
    quantization_config=bnb_config, 
    device_map="auto"
)
llm_model.eval()

token_A = llm_tokenizer.encode("A", add_special_tokens=False)[0]
token_B = llm_tokenizer.encode("B", add_special_tokens=False)[0]
token_C = llm_tokenizer.encode("C", add_special_tokens=False)[0]
token_D = llm_tokenizer.encode("D", add_special_tokens=False)[0]
token_E = llm_tokenizer.encode("E", add_special_tokens=False)[0]
reverse_label_map = {0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E'}

def clean_query_for_retrieval(raw_query):
    cleaned = str(raw_query).strip()
    prefix_pattern = re.compile(
        r"^(?:pick the best possible answer|determine the correct option|select the most accurate option|identify the correct statement|which of the following(?: statements)? is (?:correct|true|false)(?:\?)?|choose the correct answer)[:\s\-]*",
        flags=re.IGNORECASE
    )
    suffix_pattern = re.compile(
        r"[\s\.,]*(?:among the listed options|carefully|from the following choices|based on the given context)[\s\.,]*$",
        flags=re.IGNORECASE
    )
    cleaned = re.sub(prefix_pattern, "", cleaned)
    cleaned = re.sub(suffix_pattern, "", cleaned)
    return cleaned.strip()

def hybrid_search(query, top_k=30):
    clean_query = clean_query_for_retrieval(query)
    
    query_vector = retriever_model.encode([clean_query], convert_to_numpy=True, normalize_embeddings=True)
    _, faiss_indices = faiss_index.search(query_vector, top_k)
    faiss_top_indices = faiss_indices[0]
    
    tokenized_query = clean_query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    bm25_top_indices = np.argsort(bm25_scores)[::-1][:top_k]
    
    K_SMOOTHING = 60
    rrf_scores = defaultdict(float)
    
    for rank, doc_idx in enumerate(faiss_top_indices):
        rrf_scores[doc_idx] += 1.0 / (rank + 1 + K_SMOOTHING)
    for rank, doc_idx in enumerate(bm25_top_indices):
        rrf_scores[doc_idx] += 1.0 / (rank + 1 + K_SMOOTHING)
        
    sorted_doc_indices = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    top_k_indices = [idx for idx, _ in sorted_doc_indices[:top_k]]
    candidate_texts = [kb_texts[idx] for idx in top_k_indices]
    
    cross_inp = [[clean_query, text] for text in candidate_texts]
    cross_scores = reranker.predict(cross_inp)
    
    best_candidate_idx = np.argmax(cross_scores)
    return candidate_texts[best_candidate_idx]

# Mandatory decorator for ZeroGPU environments
@spaces.GPU(duration=120)
def run_inference(prompt, opt_A, opt_B, opt_C, opt_D, opt_E, use_rag):
    if not prompt or not all([opt_A, opt_B, opt_C, opt_D, opt_E]):
        return "Error: Please fill all fields.", {}, "N/A"
        
    options = [opt_A, opt_B, opt_C, opt_D, opt_E]
    context = None
    
    if use_rag:
        context = hybrid_search(prompt)
        
    permutations = [
        [0, 1, 2, 3, 4],
        [1, 2, 3, 4, 0],
        [2, 3, 4, 0, 1],
        [3, 4, 0, 1, 2],
        [4, 0, 1, 2, 3]
    ]
    
    all_unshuffled_probs = []
    
    for perm in permutations:
        shuffled_texts = [options[idx] for idx in perm]
        sys_msg = "You are an elite science and math professor. Answer the multiple choice question by replying with ONLY a single letter: A, B, C, D, or E."
        
        if context:
            user_msg = f"Context Fact: {context}\n\nQuestion: {prompt}\n\n"
        else:
            user_msg = f"Question: {prompt}\n\n"
            
        user_msg += (
            f"A: {shuffled_texts[0]}\nB: {shuffled_texts[1]}\nC: {shuffled_texts[2]}\nD: {shuffled_texts[3]}\nE: {shuffled_texts[4]}\n\n"
            f"Correct Answer:"
        )
        
        messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
        text = llm_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = llm_tokenizer(text, return_tensors="pt").to(llm_model.device)
        
        with torch.no_grad():
            outputs = llm_model(**inputs)
            logits = outputs.logits[0, -1, :]
            
        scores = torch.tensor([
            logits[token_A].item(), logits[token_B].item(),
            logits[token_C].item(), logits[token_D].item(), logits[token_E].item()
        ])
        
        raw_probs = torch.softmax(scores, dim=0).cpu().numpy()
        
        unshuffled = np.zeros(5)
        for shuffled_idx, original_idx in enumerate(perm):
            unshuffled[original_idx] = raw_probs[shuffled_idx]
        all_unshuffled_probs.append(unshuffled)
        
    final_probs = np.mean(all_unshuffled_probs, axis=0)
    top_indices = np.argsort(final_probs)[::-1]
    best_idx = top_indices[0]
    predicted_letter = reverse_label_map[best_idx]
    
    prob_dict = {reverse_label_map[i]: float(final_probs[i]) for i in range(5)}
    result_text = f"Predicted Answer: {predicted_letter}\nSelected Text: {options[best_idx]}"
    
    return result_text, prob_dict, context if context else "No context retrieved."

with gr.Blocks(title="Smart MCQ Solver (RAG + Qwen 2.5 7B)") as demo:
    gr.Markdown("# Smart MCQ Solver (RAG + Qwen 2.5 7B)")
    gr.Markdown("Enter a scientific multiple-choice question below. The system will retrieve external knowledge and use Test-Time Augmentation to determine the most accurate answer.")
    
    with gr.Row():
        with gr.Column(scale=2):
            question = gr.Textbox(label="Question Prompt", lines=4)
            opt_A = gr.Textbox(label="Option A")
            opt_B = gr.Textbox(label="Option B")
            opt_C = gr.Textbox(label="Option C")
            opt_D = gr.Textbox(label="Option D")
            opt_E = gr.Textbox(label="Option E")
            use_rag = gr.Checkbox(label="Enable RAG (Hybrid Search Retrieval)", value=True)
            submit_btn = gr.Button("Solve MCQ", variant="primary")
            
        with gr.Column(scale=1):
            output_text = gr.Textbox(label="Final Prediction")
            output_probs = gr.Label(label="Confidence Distribution")
            output_context = gr.Textbox(label="Retrieved Context", lines=10)
            
    submit_btn.click(
        fn=run_inference,
        inputs=[question, opt_A, opt_B, opt_C, opt_D, opt_E, use_rag],
        outputs=[output_text, output_probs, output_context]
    )

if __name__ == "__main__":
    demo.launch()