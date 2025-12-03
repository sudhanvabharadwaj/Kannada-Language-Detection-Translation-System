# Kannada Language Detection & Translation System

## 📝 Project Overview

This project implements a Kannada-centric Language Detection and Translation System using:

- FastAPI → Backend REST API (`/health`, `/warmup`, `/detect`, `/translate`, `/translate_batch`)
- HuggingFace Transformers
- AI4Bharat IndicTrans2 for high-quality Indic translations (gated models)
- Helsinki-NLP / OPUS-MT for non-Indic ↔ English
- facebook/m2m100_418M as a fallback multilingual model
- langdetect → Lightweight language identification
- Streamlit → Frontend UI focused on learning and using Kannada

The system routes translations intelligently so users can translate to and from Kannada with many other languages, and test both Kannada script and Kannada written in English letters.

### ✨ Features

- Kannada-centric translation
- Any supported language → Kannada (`kn`)
- Kannada (`kn`) → Any supported language
- Romanized Kannada support (transliteration)
- Language detection (`/detect`) returning top-k languages with probabilities
- Model warmup (`/warmup`) to pre-load heavy models and reduce first-request latency
- GPU-aware: models move to GPU automatically if CUDA is available
- Streamlit UI for learners with toggles for transliteration and model warmup
- Fully local after model download

## 📁 Folder Structure

```
project/
│── app/
│   └── main.py             # FastAPI backend (Kannada-centric routing logic)
│
│── streamlit_app.py        # Streamlit frontend UI for learning Kannada
│── requirements.txt        # Dependencies
│── .env                    # HuggingFace token (HF_TOKEN=...)
│── README.md               # Documentation (this file)
```

## ⚙️ Installation & Setup

1️⃣ Create & activate Conda environment

```powershell
conda create -n kannada-nlp python=3.11 -y
conda activate kannada-nlp
```

Python 3.10–3.11 recommended.

2️⃣ Install dependencies

Using `requirements.txt` (recommended)

```powershell
pip install -r requirements.txt
```

Make sure `requirements.txt` includes at least:

- `fastapi`
- `uvicorn`
- `transformers`
- `sentencepiece`
- `langdetect`
- `streamlit`
- `requests`
- `torch` (CUDA-enabled recommended)
- `python-dotenv`
- `indic_transliteration`
- `aksharamukha` (optional, for improved script conversions)

⚠️ Some HuggingFace models now require `torch >= 2.6` due to security checks.
If you hit errors mentioning CVE-2025-32434, upgrade PyTorch inside this env.

3️⃣ HuggingFace Token & Gated Models

This app uses AI4Bharat IndicTrans2 models, which are gated on HuggingFace.

Go to your HF settings: Settings → Access Tokens

Create a Fine-grained token with at least read access to model repos (contents) and accept the license/gating prompts for:

- `ai4bharat/indictrans2-en-indic-1B`
- `ai4bharat/indictrans2-indic-en-1B`
- `ai4bharat/indictrans2-indic-indic-1B`

In your project root, create a `.env` file:

```
HF_TOKEN=hf_xxx_your_token_here_xxx
```

The backend loads this on startup via `python-dotenv`. If `HF_TOKEN` is missing, the app will refuse to start with a clear error.

> Note: `trust_remote_code=True` is used for AI4Bharat models — this executes model-specific code from the repo. Only enable this for trusted repos (AI4Bharat is trusted for these models).

## 🚀 Running the Backend (FastAPI)

From project root:

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

If successful, you’ll see:

```
Uvicorn running on http://127.0.0.1:8000
HF_TOKEN loaded from environment (via .env or shell). Proceeding with authenticated gated-model support.
```

Swagger UI / Docs

Open:

```
http://127.0.0.1:8000/docs
```

You’ll see endpoints:

- `GET /health`
- `POST /warmup`
- `POST /detect`
- `POST /translate`
- `POST /translate_batch`

### 🎛 Optional: Pre-Warm Models

To avoid the first translation being slow (because models are large):

```bash
curl -X POST http://127.0.0.1:8000/warmup
```

or use the button in the Streamlit sidebar (Run `/warmup`).

## 💻 Running the Frontend (Streamlit)

In a new terminal (keep FastAPI running):

```powershell
conda activate kannada-nlp
streamlit run streamlit_app.py
```

Then open:

```
http://localhost:8501
```

The Streamlit app lets you:

- Call `/health` and `/warmup` from the sidebar.
- Use Kannada-focused translation: “Other language → Kannada (kn)” or “Kannada (kn) → Other language”.
- Mark input as romanized Kannada (for transliteration).
- Call `/detect` from a separate tab.

## 🧪 API Test Cases (Representative)

Below are representative test cases for your endpoints. They should pass if your backend implements the routing described in `app/main.py`.

1. Health Check – `/health`

Request

Method: GET

URL: `http://127.0.0.1:8000/health`

Expected

Status: 200 OK

Body (example):

```json
{
      "status": "ok",
      "cached_models": [],
      "hf_token_present": true,
      "dotenv_loaded": true
}
```

2. Warmup – `/warmup`

Request

Method: POST

URL: `http://127.0.0.1:8000/warmup`

Expected

Status: 200 OK

Body (example):

```json
{
      "message": "Warmup completed",
      "cached_models_now": [
            "ai4bharat/indictrans2-en-indic-1B",
            "ai4bharat/indictrans2-indic-en-1B",
            "ai4bharat/indictrans2-indic-indic-1B",
            "facebook/m2m100_418M"
      ]
}
```

(Exact list depends on how you implemented warmup.)

3. Detect Language – Simple English

Request (POST `/detect`)

```json
{
      "text": "This course helps students build practical NLP projects.",
      "top_k": 3
}
```

Expected: 200 OK — detections contains `"en"` with highest probability.

4. Detect Language – Kannada Script

Request:

```json
{
      "text": "ಈ ಕೋರ್ಸ್ ವಿದ್ಯಾರ್ಥಿಗಳಿಗೆ ಪ್ರಾಯೋಗಿಕ NLP ಯೋಜನೆಗಳನ್ನು ನಿರ್ಮಿಸಲು ಸಹಾಯ ಮಾಡುತ್ತದೆ.",
      "top_k": 3
}
```

Expected: `"kn"` (or similar) as top detection.

5. EN → KN (Happy Path, Kannada script output)

Request (POST `/translate`)

```json
{
      "text": "This course helps students build practical NLP projects.",
      "target_lang": "kn",
      "source_lang": "en",
      "max_length": 256,
      "beam_size": 4
}
```

Expected: Uses `ai4bharat/indictrans2-en-indic-1B` and returns Kannada sentence.

6. KN → EN (Kannada script)

Request:

```json
{
      "text": "ಈ ಕೋರ್ಸ್ ವಿದ್ಯಾರ್ಥಿಗಳಿಗೆ ಪ್ರಾಯೋಗಿಕ NLP ಯೋಜನೆಗಳನ್ನು ನಿರ್ಮಿಸಲು ಸಹಾಯ ಮಾಡುತ್ತದೆ.",
      "source_lang": "kn",
      "target_lang": "en"
}
```

Expected: Fluent English translation.

7. Hindi → Kannada (Indic → Indic via AI4Bharat)

Request:

```json
{
      "text": "यह कोर्स छात्रों को व्यावहारिक NLP प्रोजेक्ट बनाने में मदद करता है।",
      "source_lang": "hi",
      "target_lang": "kn"
}
```

Expected: Pipeline `ai4bharat/indictrans2-indic-indic-1B`.

8. French → Kannada (Cascade: OPUS FR→EN + AI4B EN→KN)

Request:

```json
{
      "text": "Ce cours aide les étudiants à construire des projets NLP pratiques.",
      "source_lang": "fr",
      "target_lang": "kn"
}
```

Expected: Pipeline `["Helsinki-NLP/opus-mt-fr-en", "ai4bharat/indictrans2-en-indic-1B"]`.

9. Kannada (script) → French (Cascade: KN→EN + EN→FR)

Request:

```json
{
      "text": "ಈ ಕೋರ್ಸ್ ವಿದ್ಯಾರ್ಥಿಗಳಿಗೆ ಪ್ರಾಯೋಗಿಕ NLP ಯೋಜನೆಗಳನ್ನು ನಿರ್ಮಿಸಲು ಸಹಾಯ ಮಾಡುತ್ತದೆ.",
      "source_lang": "kn",
      "target_lang": "fr"
}
```

Expected: Pipeline `["ai4bharat/indictrans2-indic-en-1B", "Helsinki-NLP/opus-mt-en-fr"]`.

10. Romanized Kannada → EN (Transliteration test)

Request:

```json
{
      "text": "Neenu hegiddiya?",
      "source_lang": "kn",
      "target_lang": "en",
      "transliterate_romanized_kn": true
}
```

Expected: Backend transliterates romanized Kannada to Kannada script, then uses IndicTrans; returns English meaning.

11. KN (script) → EN without transliteration flag

Request:

```json
{
      "text": "ನೀನು ಹೇಗಿದ್ದಿಯಾ?",
      "source_lang": "kn",
      "target_lang": "en",
      "transliterate_romanized_kn": false
}
```

Expected: Similar English meaning as case 10, but no transliteration step in logs.

12. Auto-detected Source (no `source_lang`)

Request:

```json
{
      "text": "Bonjour, comment ça va aujourd'hui ?",
      "target_lang": "kn"
}
```

Backend will detect `fr` and route through OPUS-MT FR→EN then AI4B EN→KN.

13. Error Case – Empty Text

Request:

```json
{
      "text": "",
      "target_lang": "kn"
}
```

Expected: 400 Bad Request with message `"Empty text"`.

14. Batch Translation – `/translate_batch`

Example body (JSON array):

```json
["ನನ್ನ ಹೆಸರು ಸುಧನ್ವ.", "ಈ ಕೋರ್ಸ್ ನನಗೆ ಬಹಳ ಇಷ್ಟವಾಗಿದೆ."]
```

Expected: List of translations, `metadata.batch_size = 2`.

## 🧩 Troubleshooting

❌ “HF_TOKEN environment variable not found”

Create `.env` in project root with:

```
HF_TOKEN=hf_xxx_your_token_here_xxx
```

Make sure you run from project root so `load_dotenv()` finds it.

❌ “You are trying to access a gated repo”

Open the model’s HF page (e.g. `ai4bharat/indictrans2-en-indic-1B`) and accept the license/access. Ensure your HF token has read access.

❌ Torch / CVE-2025-32434 error

If you see:

```
Due to a serious vulnerability issue in torch.load … upgrade torch to at least v2.6 …
```

Run inside your conda env:

```powershell
pip install --upgrade "torch>=2.6"
```

Or use the pinned wheels from the PyTorch index. See the project `requirements.txt` for pinned CUDA-enabled wheels.

❌ Translation is slow

- Call `/warmup` once after server start.
- Use GPU if available (CUDA).
- Keep the process running instead of restarting frequently.

## 📚 Credits

- AI4Bharat – IndicTrans2 models for Indian languages
- HuggingFace Transformers – Model loading & generation
- FastAPI – Backend framework
- Streamlit – Frontend for Kannada learners
- langdetect, indic-transliteration, aksharamukha – Detection & script conversion tools