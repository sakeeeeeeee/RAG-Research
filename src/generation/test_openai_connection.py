
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


# Memuat API key dari file .env di direktori utama proyek.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)

api_key = os.getenv("OPENAI_API_KEY").strip()

if not api_key:
    sys.exit(
        "ERROR: OPENAI_API_KEY tidak ditemukan. "
        "Periksa file .env."
    )

client = OpenAI(api_key=api_key)

all_passed = True


# ==========================================
# TEST 1: GPT-6 LUNA
# ==========================================

print("\n[TEST 1] Menguji GPT-6 Luna...")

try:
    response = client.chat.completions.create(
        model="gpt-6-luna",
        reasoning_effort="none",
        temperature=0,
        max_completion_tokens=100,
        messages=[
            {
                "role": "user",
                "content": (
                    "Dalam satu kalimat bahasa Indonesia, "
                    "jelaskan fungsi chunking pada sistem RAG."
                )
            }
        ]
    )

    answer = response.choices[0].message.content

    print("STATUS: BERHASIL")
    print("MODEL:", response.model)
    print("JAWABAN:", answer)
    print("INPUT TOKENS:", response.usage.prompt_tokens)
    print("OUTPUT TOKENS:", response.usage.completion_tokens)

except Exception as error:
    all_passed = False
    print("STATUS: GAGAL")
    print(type(error).__name__ + ":", error)


# ==========================================
# TEST 2: OPENAI EMBEDDINGS
# ==========================================

print("\n[TEST 2] Menguji text-embedding-3-small...")

try:
    embedding_response = client.embeddings.create(
        model="text-embedding-3-small",
        input="Pengujian embedding untuk penelitian RAG."
    )

    vector = embedding_response.data[0].embedding

    print("STATUS: BERHASIL")
    print("MODEL:", embedding_response.model)
    print("DIMENSI VEKTOR:", len(vector))
    print("INPUT TOKENS:", embedding_response.usage.prompt_tokens)

except Exception as error:
    all_passed = False
    print("STATUS: GAGAL")
    print(type(error).__name__ + ":", error)


# ==========================================
# HASIL AKHIR
# ==========================================

print("\n" + "=" * 45)

if all_passed:
    print("SEMUA PENGUJIAN API BERHASIL.")
else:
    print("ADA PENGUJIAN API YANG GAGAL.")

print("=" * 45)

if not all_passed:
    sys.exit(1)
