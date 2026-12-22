# Mental Health AI classifiers

Four English sentence classifiers for a mental-health support chatbot, served by one FastAPI app with a small test page.

| Model | Output |
|---|---|
| `topic` | relationships, family, work, finances, health, friendship, studies, general |
| `emotion` | neutral, positive_activation, positive_deactivation, negative_activation, negative_deactivation |
| `redflag` | True / False (signals of harm to self or others) |
| `yesno` | Yes / No / Neither |

## API

- `GET /api/models` lists the models and their labels.
- `POST /api/predict` with `{"model": "topic", "text": "..."}` returns the label and a score per label.
- `GET /healthz` reports which models are loaded.

## Run locally

```bash
pip install -r requirements.txt
uvicorn app:app --port 8765
```

## Limits

The Red Flag model misses some risk messages and must not be the only safeguard. Its labels have not been reviewed by a clinician. Parts of the Topic and Emotion training data carry non-commercial licences (ESConv, EmpatheticDialogues).
