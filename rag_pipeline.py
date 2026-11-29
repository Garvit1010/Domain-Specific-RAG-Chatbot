import os
import re
from dotenv import load_dotenv
from document_loader import load_pdf_pages
from vector_store import chunk_pages, FAISSVectorStore
from prompt import SYSTEM_GUARDRAIL_PROMPT, build_rag_prompt

load_dotenv()

REFUSAL_MESSAGE = "I could not find this information in the uploaded documents."

class DomainRAGPipeline:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120, min_score_threshold: float = 0.25):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_score_threshold = min_score_threshold
        self.store = FAISSVectorStore()
        self.indexed_files = []

    def ingest_pdfs(self, files: list[tuple[str, bytes]]) -> dict:
        all_pages = []
        self.indexed_files = []
        for fname, fbytes in files:
            pages = load_pdf_pages(fname, fbytes)
            all_pages.extend(pages)
            self.indexed_files.append(fname)

        if not all_pages:
            raise ValueError("No readable text found in the uploaded PDF(s).")

        chunks = chunk_pages(all_pages, self.chunk_size, self.chunk_overlap)
        self.store.build_index(chunks)
        self.store.save_local()
        return {
            "files_count": len(self.indexed_files),
            "pages_count": len(all_pages),
            "chunks_count": len(chunks),
            "embedding_backend": self.store.backend
        }

    def _call_llm(self, prompt: str, provider: str = "Auto", api_key: str = "") -> str | None:
        key = api_key.strip() or os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not key:
            return None

        if provider == "Groq" or (provider == "Auto" and (api_key.startswith("gsk_") or os.getenv("GROQ_API_KEY"))):
            try:
                from groq import Groq
                client = Groq(api_key=api_key.strip() or os.getenv("GROQ_API_KEY"))
                resp = client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0
                )
                return resp.choices[0].message.content.strip()
            except Exception:
                return None

        if provider == "Gemini" or (provider == "Auto" and (api_key.startswith("AIza") or os.getenv("GEMINI_API_KEY"))):
            try:
                import google.generativeai as genai
                genai.configure(api_key=api_key.strip() or os.getenv("GEMINI_API_KEY"))
                model = genai.GenerativeModel("gemini-2.5-flash")
                resp = model.generate_content(prompt)
                return resp.text.strip()
            except Exception:
                return None

        if provider == "OpenAI" or (provider == "Auto" and (api_key.startswith("sk-") or os.getenv("OPENAI_API_KEY"))):
            try:
                from openai import OpenAI
                client = OpenAI(api_key=api_key.strip() or os.getenv("OPENAI_API_KEY"))
                resp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0
                )
                return resp.choices[0].message.content.strip()
            except Exception:
                return None

        return None

    def _extractive_grounded_answer(self, question: str, chunks: list[dict]) -> str:
        q_tokens = set(re.findall(r"[a-z0-9]{3,}", question.lower())) - {
            "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
            "does", "did", "can", "could", "would", "should", "the", "and", "for", "with", "are", "from"
        }
        best_sentences = []
        for ch in chunks:
            sentences = re.split(r"(?<=[.!?])\s+", ch["text"])
            for sent in sentences:
                s_tokens = set(re.findall(r"[a-z0-9]{3,}", sent.lower()))
                overlap = len(q_tokens & s_tokens)
                if overlap >= 1:
                    best_sentences.append((overlap, ch["score"], sent.strip(), ch["source"], ch["page"]))

        if not best_sentences:
            return REFUSAL_MESSAGE

        best_sentences.sort(key=lambda x: (x[0], x[1]), reverse=True)
        top_hits = best_sentences[:2]
        if top_hits[0][0] == 1 and len(q_tokens) >= 3 and top_hits[0][1] < 0.32:
            return REFUSAL_MESSAGE

        answer_parts = []
        seen = set()
        for _, _, sent, src, pg in top_hits:
            if sent not in seen:
                seen.add(sent)
                answer_parts.append(f"{sent} *(Source: {src}, Page {pg})*")
        return " ".join(answer_parts)

    def ask(self, question: str, top_k: int = 3, provider: str = "Auto", api_key: str = "") -> dict:
        retrieved = self.store.search(question, top_k=top_k)
        if not retrieved or retrieved[0]["score"] < self.min_score_threshold:
            return {
                "answer": REFUSAL_MESSAGE,
                "sources": [],
                "refused": True
            }

        prompt = build_rag_prompt(question, retrieved)
        llm_answer = self._call_llm(prompt, provider=provider, api_key=api_key)

        if llm_answer:
            is_refused = REFUSAL_MESSAGE.lower() in llm_answer.lower()
            return {
                "answer": llm_answer,
                "sources": [] if is_refused else retrieved,
                "refused": is_refused
            }

        grounded_ans = self._extractive_grounded_answer(question, retrieved)
        is_refused = (grounded_ans == REFUSAL_MESSAGE)
        return {
            "answer": grounded_ans,
            "sources": [] if is_refused else retrieved,
            "refused": is_refused
        }
