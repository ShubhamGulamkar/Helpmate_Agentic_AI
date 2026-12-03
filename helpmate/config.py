import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"; STORAGE=ROOT/"storage"
DB=STORAGE/"helpmate.db"; TRACE=STORAGE/"traces.jsonl"; CHROMA=STORAGE/"chroma"
API_KEY=os.getenv("OPENAI_API_KEY"); MODEL=os.getenv("LLM_MODEL","gpt-4.1-mini")
MAX_STEPS=int(os.getenv("MAX_STEPS","12"))
