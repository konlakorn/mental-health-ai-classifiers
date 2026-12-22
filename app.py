"""Classifier API and test page. Every folder in deploy/models/ with model.onnx, tokenizer.json and labels.json is served."""
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
MAX_TOKENS = 96

TITLES = {
    "topic": "Topic AI",
    "emotion": "Emotion AI",
    "redflag": "Red Flag AI",
    "yesno": "Yes/No AI",
}


@dataclass
class Classifier:
    session: ort.InferenceSession
    tokenizer: Tokenizer
    labels: list[str]

    def scores(self, text: str) -> list[float]:
        ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
        logits = self.session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0]
        exp = np.exp(logits - logits.max())
        return (exp / exp.sum()).tolist()


def load(folder: Path) -> Classifier:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    # Arena allocation trades memory for speed; the free instance has 512 MB for all models.
    options.enable_cpu_mem_arena = False
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(MAX_TOKENS)
    tokenizer.no_padding()
    return Classifier(
        ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]),
        tokenizer,
        json.loads((folder / "labels.json").read_text()),
    )


def display_order(folder: Path) -> tuple[int, str]:
    names = list(TITLES)
    return (names.index(folder.name) if folder.name in names else len(names), folder.name)


MODELS = {f.name: load(f) for f in sorted((HERE / "models").iterdir(), key=display_order) if (f / "model.onnx").exists()}

app = FastAPI(title="Mental Health AI classifiers")


class PredictRequest(BaseModel):
    model: str
    text: str = Field(min_length=1, max_length=2000)


@app.get("/api/models")
def list_models():
    return [{"id": name, "title": TITLES.get(name, name), "labels": c.labels} for name, c in MODELS.items()]


@app.post("/api/predict")
def predict(req: PredictRequest):
    classifier = MODELS.get(req.model)
    if classifier is None:
        raise HTTPException(404, f"unknown model '{req.model}', available: {sorted(MODELS)}")
    start = time.perf_counter()
    scores = classifier.scores(req.text.strip())
    ranked = sorted(zip(classifier.labels, scores), key=lambda pair: -pair[1])
    return {
        "model": req.model,
        "label": ranked[0][0],
        "scores": [{"label": label, "score": round(score, 4)} for label, score in ranked],
        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
    }


@app.get("/healthz")
def healthz():
    return {"ok": True, "models": sorted(MODELS)}


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
