import os
import re
import uvicorn
import logging
import traceback, json
from typing import List, Optional, Dict, Any, Tuple, Union

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from difflib import get_close_matches
import importlib, sys

try:
    from dotenv import load_dotenv
    load_dotenv()
    DOTENV_LOADED = True
except Exception:
    DOTENV_LOADED = False

from langdetect import detect_langs, DetectorFactory

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    M2M100ForConditionalGeneration,
    BatchEncoding,
)
import torch

try:
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate as sanscript_trans
    HAS_TRANSLIT = True
except Exception:
    HAS_TRANSLIT = False

DetectorFactory.seed = 0
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("uvicorn.error")

app = FastAPI(
    title="Routed Translation (many ↔ kn) API (HF auth via .env required)",
    version="1.0",
)

# -----------------------------
# Read HF_TOKEN from environment (expected to be set in .env)
# -----------------------------
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    msg_lines = [
        "HF_TOKEN environment variable not found.",
        "Create a file named .env in the project root containing a single line:",
        "",
        "HF_TOKEN=hf_xxxYOURTOKENHERExxx",
        "",
        "Then restart the server. You can generate a token at https://huggingface.co/settings/tokens (fine-grained read permission is sufficient).",
    ]
    raise RuntimeError("\n".join(msg_lines))

logger.info(
    "HF_TOKEN loaded from environment (via .env or shell). Proceeding with authenticated gated-model support."
)

# -----------------------------
# Config / Model choices
# -----------------------------
FALLBACK_MODEL_ID = "facebook/m2m100_418M"

# AI4Bharat IndicTrans2 preferred (gated)
AI4B_EN_TO_INDIC = "ai4bharat/indictrans2-en-indic-1B"
AI4B_INDIC_TO_EN = "ai4bharat/indictrans2-indic-en-1B"
AI4B_INDIC_TO_INDIC = "ai4bharat/indictrans2-indic-indic-1B"

OPUS_PREFIX = "Helsinki-NLP/opus-mt-"

# Supported languages list
SUPPORTED_LANGS = [
    "en",
    "hi",
    "ta",
    "te",
    "ml",
    "mr",
    "bn",
    "gu",
    "pa",
    "or",
    "as",
    "ur",
    "ar",
    "fr",
    "de",
    "es",
    "zh",
    "ja",
    "ru",
    "kn",
]
INDIC_LANGS = {"hi", "ta", "te", "ml", "mr", "bn", "gu", "pa", "or", "as", "ur", "kn"}

# Model registry maps (src,tgt) -> HF model id or pipeline list
model_registry: Dict[Tuple[str, str], Union[str, List[str]]] = {}

# 1) En <-> Kn
model_registry[("en", "kn")] = AI4B_EN_TO_INDIC
model_registry[("kn", "en")] = AI4B_INDIC_TO_EN

# 2) Indic <-> Kn via Indic-Indic model
for lang in INDIC_LANGS:
    if lang == "kn":
        continue
    model_registry[(lang, "kn")] = AI4B_INDIC_TO_INDIC
    model_registry[("kn", lang)] = AI4B_INDIC_TO_INDIC

# 3) Non-indic -> kn and kn -> non-indic via cascade (OPUS <-> EN) + AI4B en->indic / indic->en
NON_INDIC = [l for l in SUPPORTED_LANGS if l not in INDIC_LANGS and l not in {"en", "kn"}]
for lang in NON_INDIC:
    opus_src_en = f"{OPUS_PREFIX}{lang}-en"
    opus_en_src = f"{OPUS_PREFIX}en-{lang}"
    model_registry[(lang, "kn")] = [opus_src_en, AI4B_EN_TO_INDIC]
    model_registry[("kn", lang)] = [AI4B_INDIC_TO_EN, opus_en_src]

# -----------------------------
# Model cache and loader utilities
# -----------------------------
_LOADED_MODELS: Dict[str, Dict[str, Any]] = {}  # hf_id -> {"tokenizer":..., "model":..., "is_m2m":bool}


def is_m2m_model(model_obj) -> bool:
    return isinstance(model_obj, M2M100ForConditionalGeneration)


def _is_public_opus(hf_id: str) -> bool:
    return hf_id.startswith("Helsinki-NLP/opus-mt-")


def _is_fallback_m2m(hf_id: str) -> bool:
    return hf_id == FALLBACK_MODEL_ID


def load_model_if_needed(hf_id: str):
    """
    Load and cache a model/tokenizer.
    - For public models (Helsinki OPUS, facebook/m2m100_418M) we load without auth and without trust_remote_code.
    - For gated models (ai4bharat/...) we pass use_auth_token=HF_TOKEN and trust_remote_code=True.
    """
    if hf_id in _LOADED_MODELS:
        entry = _LOADED_MODELS[hf_id]
        return entry["tokenizer"], entry["model"], entry.get("is_m2m", False)

    logger.info(f"Loading model {hf_id} ... (authenticated)")
    try:
        # Public fallback M2M
        if _is_fallback_m2m(hf_id):
            tok = AutoTokenizer.from_pretrained(hf_id, use_fast=True, use_auth_token=None)
            mdl = M2M100ForConditionalGeneration.from_pretrained(
                hf_id, use_auth_token=None
            )
            is_m2m = True

        # Public OPUS models (no auth, no remote code)
        elif _is_public_opus(hf_id):
            tok = AutoTokenizer.from_pretrained(hf_id, use_fast=True, use_auth_token=None)
            mdl = AutoModelForSeq2SeqLM.from_pretrained(
                hf_id, use_auth_token=None
            )
            is_m2m = False

        else:
            # Gated / custom models (ai4bharat...). Use HF_TOKEN and allow remote code execution.
            # NOTE: trust_remote_code=True executes model repo code on your machine.
            use_token = HF_TOKEN
            tok = AutoTokenizer.from_pretrained(
                hf_id,
                use_fast=True,
                use_auth_token=use_token,
                trust_remote_code=True,
            )
            try:
                mdl = AutoModelForSeq2SeqLM.from_pretrained(
                    hf_id, use_auth_token=use_token, trust_remote_code=True
                )
                is_m2m = False
            except Exception:
                mdl = M2M100ForConditionalGeneration.from_pretrained(
                    hf_id, use_auth_token=use_token, trust_remote_code=True
                )
                is_m2m = True

        if torch.cuda.is_available():
            mdl.to("cuda")

        _LOADED_MODELS[hf_id] = {"tokenizer": tok, "model": mdl, "is_m2m": is_m2m}
        logger.info(f"Loaded and cached {hf_id} (m2m={is_m2m})")
        return tok, mdl, is_m2m

    except Exception as e:
        logger.exception(f"Failed to load model {hf_id} with HF_TOKEN provided: {e}")
        raise


# -----------------------------
# Utilities
# -----------------------------
def detect_language(text: str, top_k: int = 3):
    if not text or not text.strip():
        return []
    try:
        langs = detect_langs(text)
        items = []
        for lp in langs[:top_k]:
            items.append((lp.lang, float(lp.prob)))
        return items
    except Exception:
        return []


def _normalize_lang_code(maybe_code: Optional[str], text_for_detection: str) -> str:
    """
    Return a normalized 2-3 letter language code (lowercase).
    If maybe_code looks invalid, attempt language detection on the text.
    """
    if maybe_code and isinstance(maybe_code, str):
        c = maybe_code.strip().lower()
        if re.fullmatch(r"^[a-z]{2,3}$", c):
            return c
    dets = detect_language(text_for_detection, top_k=1)
    if dets:
        return dets[0][0].lower()
    return "en"


def detect_script(s: str) -> str:
    if not s or not any(ch.isalpha() for ch in s):
        return "none"
    if re.search(r"[\u0C80-\u0CFF]", s):
        return "kannada"
    if re.search(r"[\u0900-\u097F]", s):
        return "devanagari"
    if re.search(r"[\u0600-\u06FF\u0750-\u077F]", s):
        return "arabic"
    if re.search(r"[A-Za-z]", s):
        return "latin"
    return "other"


# helper: detect if text contains Devanagari characters
def _contains_devanagari(s: str) -> bool:
    for ch in s:
        if "\u0900" <= ch <= "\u097F":
            return True
    return False


# transliteration helper: try Aksharamukha, then fallback to indic-transliteration (sanscript)
def _to_kannada_script(text: str) -> str:
    # try aksharamukha first
    try:
        from aksharamukha import transliterate as aksh_trans

        return aksh_trans.process("Devanagari", "Kannada", text)
    except Exception:
        pass

    # fallback: indic_transliteration (sanscript)
    try:
        from indic_transliteration import sanscript as _s
        from indic_transliteration.sanscript import transliterate as _sanscript_trans

        return _sanscript_trans(text, _s.DEVANAGARI, _s.KANNADA)
    except Exception:
        pass

    return text


# A small, explicit preferred mapping for the short codes you care about -> expected token tags.
PREFERRED_CODE_TO_TAG = {
    "en": "eng_Latn",
    "kn": "kan_Knda",
    "hi": "hin_Deva",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "ml": "mal_Mlym",
    "mr": "mar_Deva",
    "bn": "ben_Beng",
    "gu": "guj_Gujr",
    "pa": "pan_Guru",
    "or": "ory_Orya",
    "as": "asm_Beng",
    "ur": "urd_Arab",
}


def _discover_language_tags_from_tokenizer(tok) -> Optional[List[str]]:
    """
    Try to fetch LANGUAGE_TAGS (list[str]) from tokenizer instance or its module.
    Returns a list of tags or None.
    """
    for attr in ("LANGUAGE_TAGS", "language_tags", "LANG_TAGS"):
        if hasattr(tok, attr):
            try:
                return list(getattr(tok, attr))
            except Exception:
                pass
    try:
        module_name = tok.__class__.__module__
        mod = sys.modules.get(module_name) or importlib.import_module(module_name)
        for attr in ("LANGUAGE_TAGS", "language_tags", "LANG_TAGS"):
            if hasattr(mod, attr):
                try:
                    return list(getattr(mod, attr))
                except Exception:
                    pass
    except Exception:
        pass
    return None


def _choose_best_tag(available_tags: List[str], requested_code: str) -> str:
    """
    Choose the best matching tag given available_tags and a short code like 'en' / 'kn'.
    """
    req = (requested_code or "").lower()
    if req in PREFERRED_CODE_TO_TAG:
        pref = PREFERRED_CODE_TO_TAG[req]
        if not available_tags or pref in available_tags:
            return pref

    if not available_tags:
        return requested_code

    lower_tags = [t.lower() for t in available_tags]
    if req in lower_tags:
        return available_tags[lower_tags.index(req)]
    for i, t in enumerate(lower_tags):
        if req in t:
            return available_tags[i]
    for i, t in enumerate(lower_tags):
        if t.startswith(req):
            return available_tags[i]
    close = get_close_matches(req, lower_tags, n=1, cutoff=0.6)
    if close:
        return available_tags[lower_tags.index(close[0])]
    return available_tags[0]


def translate_single_model(
    hf_id: str,
    text: str,
    src: str,
    tgt: str,
    max_length: int = 256,
    beam_size: int = 4,
) -> str:
    """
    Robust single-model translation with AI4Bharat / M2M handling and
    Devanagari->Kannada transliteration on OUTPUT when needed.
    """
    src_code = src.lower() if isinstance(src, str) else "en"
    tgt_code = tgt.lower() if isinstance(tgt, str) else "kn"
    if not re.fullmatch(r"^[a-z]{2,3}$", src_code):
        src_code = "en"
    if not re.fullmatch(r"^[a-z]{2,3}$", tgt_code):
        tgt_code = "kn"

    tok, mdl, is_m2m = load_model_if_needed(hf_id)

    chosen_src_tag = None
    chosen_tgt_tag = None
    use_prefixed_text = False
    prefixed_text = text

    if isinstance(hf_id, str) and hf_id.startswith("ai4bharat/"):
        available_tags = _discover_language_tags_from_tokenizer(tok)
        if available_tags:
            chosen_src_tag = _choose_best_tag(available_tags, src_code)
            chosen_tgt_tag = _choose_best_tag(available_tags, tgt_code)
        else:
            chosen_src_tag = PREFERRED_CODE_TO_TAG.get(src_code, src_code)
            chosen_tgt_tag = PREFERRED_CODE_TO_TAG.get(tgt_code, tgt_code)

        logger.info(
            "Chosen src tag for '%s': %s; chosen tgt tag for '%s': %s",
            src_code,
            chosen_src_tag,
            tgt_code,
            chosen_tgt_tag,
        )

        for an in ("src_lang", "source_lang", "lang", "language", "src"):
            try:
                setattr(tok, an, chosen_src_tag)
            except Exception:
                pass
        try:
            setattr(tok, "tgt_lang", chosen_tgt_tag)
        except Exception:
            pass

        use_prefixed_text = True
        prefixed_text = f"{chosen_src_tag} {chosen_tgt_tag} " + text
    else:
        chosen_src_tag = src_code
        chosen_tgt_tag = tgt_code
        prefixed_text = text
        use_prefixed_text = False

    try:
        raw_inputs = tok(
            prefixed_text, return_tensors="pt", truncation=True, max_length=512
        )
    except AssertionError as ae:
        logger.exception("Tokenizer assertion failed: %s", ae)
        raise
    except Exception as e:
        logger.exception("Tokenizer call failed unexpectedly: %s", e)
        raise

    if isinstance(raw_inputs, BatchEncoding):
        try:
            inputs = dict(raw_inputs)
        except Exception:
            try:
                inputs = dict(raw_inputs.data)
            except Exception:
                logger.error("Failed to convert BatchEncoding to dict.")
                raise RuntimeError("Tokenizer returned unexpected BatchEncoding format")
    elif isinstance(raw_inputs, dict):
        inputs = raw_inputs
    else:
        logger.error("Tokenizer returned unexpected type: %s", type(raw_inputs))
        raise RuntimeError("Tokenizer returned unexpected type")

    if "input_ids" not in inputs or inputs["input_ids"] is None:
        logger.error("Tokenizer returned invalid `input_ids`: %s", inputs.keys())
        raise RuntimeError("Tokenizer produced invalid or empty input_ids")

    for k, v in list(inputs.items()):
        if v is None:
            inputs.pop(k, None)
            continue
        if not hasattr(v, "shape"):
            try:
                import torch as _torch

                inputs[k] = _torch.tensor(v)
            except Exception:
                pass

    try:
        shapes = {k: getattr(v, "shape", type(v)) for k, v in inputs.items()}
        logger.info("Tokenized inputs prepared with shapes: %s", shapes)
    except Exception:
        pass

    if torch.cuda.is_available():
        moved = {}
        for k, v in inputs.items():
            try:
                if hasattr(v, "to"):
                    moved[k] = v.to("cuda")
                else:
                    moved[k] = v
            except Exception:
                moved[k] = v
        inputs = moved
        try:
            mdl.to("cuda")
        except Exception:
            logger.exception("Failed to move model to GPU (continuing on CPU)")

    gen_kwargs = dict(
        max_length=max(32, int(max_length)),
        num_beams=max(1, int(beam_size)),
        early_stopping=True,
        do_sample=False,
        no_repeat_ngram_size=3,
        repetition_penalty=1.2,
    )

    if isinstance(hf_id, str) and hf_id.startswith("ai4bharat/"):
        gen_kwargs["use_cache"] = False

    if is_m2m:
        forced_bos = None
        try:
            if hasattr(tok, "lang_code_to_id") and isinstance(
                tok.lang_code_to_id, dict
            ):
                forced_bos = tok.lang_code_to_id.get(tgt_code)
        except Exception:
            forced_bos = None

        if forced_bos is None:
            try:
                tid = tok.convert_tokens_to_ids(f">>{tgt_code}<<")
                if tid and tid != tok.unk_token_id:
                    forced_bos = tid
            except Exception:
                forced_bos = None

        if forced_bos is not None:
            gen_kwargs["forced_bos_token_id"] = int(forced_bos)
        else:
            logger.warning(
                "No forced BOS for %s in m2m tokenizer %s; generation may produce wrong language.",
                tgt_code,
                hf_id,
            )

    def _summarize_tensor(x):
        try:
            return {
                "shape": tuple(x.shape) if hasattr(x, "shape") else None,
                "dtype": str(getattr(x, "dtype", None)),
                "device": str(getattr(x, "device", None)),
            }
        except Exception:
            return {"repr": repr(x)}

    try:
        generated = mdl.generate(**inputs, **gen_kwargs)
    except Exception as e:
        logger.exception("Model.generate() raised an exception: %s", e)
        try:
            tb = traceback.format_exc()
            logger.error("Full traceback:\n%s", tb)
        except Exception:
            pass

        try:
            input_summary = {}
            for k, v in inputs.items():
                try:
                    input_summary[k] = _summarize_tensor(v)
                except Exception:
                    input_summary[k] = {"error": "could not summarize"}
            logger.error(
                "Tokenized input summary (for debug): %s",
                json.dumps(input_summary, ensure_ascii=False),
            )
            if "input_ids" in inputs and getattr(
                inputs["input_ids"], "shape", None
            ) is not None:
                sample_ids = inputs["input_ids"].detach().cpu().numpy().tolist()
                if isinstance(sample_ids, list) and sample_ids:
                    first = sample_ids[0][:20]
                    logger.error("input_ids[0][:20] sample: %s", first)
        except Exception:
            logger.exception("Failed while logging input debug information")

        try:
            logger.info("Attempting fallback generate with use_cache=False")
            gen_kwargs_retry = dict(gen_kwargs)
            gen_kwargs_retry["use_cache"] = False
            generated = mdl.generate(**inputs, **gen_kwargs_retry)
            logger.info("Retry generate with use_cache=False succeeded")
        except Exception as e2:
            logger.exception("Retry generate with use_cache=False failed: %s", e2)
            raise

    try:
        decoded = tok.batch_decode(generated, skip_special_tokens=True)[0].strip()
    except Exception as e:
        logger.exception("batch_decode failed: %s", e)
        raise

    if use_prefixed_text:
        decoded = re.sub(
            r"^(>>?[A-Za-z0-9_\-]{2,}<<\s*)?(>>?[A-Za-z0-9_\-]{2,}<<\s*)?|^[A-Za-z0-9_\-]{2,}[:\|\-\s]+[A-Za-z0-9_\-]{2,}[:\|\-\s]+",
            "",
            decoded,
            count=1,
        ).strip()

    decoded = re.sub(r"(\b\S+\b)(?:\s+\1){2,}", r"\1", decoded)

    # OUTPUT-side Devanagari → Kannada transliteration (for kn target)
    try:
        if tgt_code == "kn" and _contains_devanagari(decoded):
            logger.info(
                "Detected Devanagari in model output; transliterating to Kannada script."
            )
            translit = _to_kannada_script(decoded)
            if translit and translit.strip():
                decoded = translit.strip()
    except Exception:
        logger.exception("Transliteration step failed; returning raw decoded text")

    return decoded


def translate_pipeline(
    hf_ids: List[str],
    text: str,
    src: str,
    tgt: str,
    max_length: int = 256,
    beam_size: int = 4,
) -> str:
    """
    Run a sequence of models. If a pipeline step fails, fallback to M2M100 to final target.
    """
    current_text = text
    current_src = src

    for idx, hf in enumerate(hf_ids):
        step_target = tgt if idx == len(hf_ids) - 1 else "en"
        logger.info(
            f"Pipeline step {idx+1}/{len(hf_ids)}: {hf} translating {current_src} -> {step_target}"
        )
        try:
            out = translate_single_model(
                hf,
                current_text,
                current_src,
                step_target,
                max_length=max_length,
                beam_size=beam_size,
            )
        except Exception as e:
            logger.warning(
                f"Pipeline step {hf} failed ({e}); attempting fallback single-step with M2M100 to final target."
            )
            try:
                out = translate_single_model(
                    FALLBACK_MODEL_ID,
                    current_text,
                    current_src,
                    tgt,
                    max_length=max_length,
                    beam_size=beam_size,
                )
                logger.info("Fallback to M2M100 succeeded for this step.")
            except Exception:
                logger.exception("Fallback also failed")
                raise
        current_text = out
        current_src = "en"
    return current_text


# -----------------------------
# Pydantic schemas
# -----------------------------
class DetectRequest(BaseModel):
    text: str
    top_k: Optional[int] = 3


class DetectItem(BaseModel):
    lang: str
    prob: float


class DetectResponse(BaseModel):
    detections: List[DetectItem]


class TranslateRequest(BaseModel):
    text: str
    target_lang: str
    source_lang: Optional[str] = None
    max_length: Optional[int] = 256
    beam_size: Optional[int] = 4
    transliterate_romanized_kn: Optional[bool] = False


class TranslateItem(BaseModel):
    translation: str
    source_lang: Optional[str]
    target_lang: str


class TranslateResponse(BaseModel):
    translations: List[TranslateItem]
    metadata: Dict[str, Any] = {}


# -----------------------------
# Endpoints
# -----------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "cached_models": list(_LOADED_MODELS.keys()),
        "hf_token_present": bool(HF_TOKEN),
        "dotenv_loaded": DOTENV_LOADED,
    }

@app.post("/warmup")
def warmup():
    """
    Preload all models that might be used by this service into memory.

    - Iterates over model_registry and FALLBACK_MODEL_ID
    - Calls load_model_if_needed(hf_id) for each
    - Returns which models loaded successfully and which failed
    """
    # Collect all unique HF IDs that this service might use
    unique_ids = set()

    for key, val in model_registry.items():
        if isinstance(val, list):
            for hf_id in val:
                unique_ids.add(hf_id)
        else:
            unique_ids.add(val)

    # Always warm the fallback M2M model too
    unique_ids.add(FALLBACK_MODEL_ID)

    loaded = []
    failed = {}

    for hf_id in sorted(unique_ids):
        try:
            tok, mdl, is_m2m = load_model_if_needed(hf_id)
            try:
                device = str(next(mdl.parameters()).device)
            except Exception:
                device = "unknown"
            loaded.append(
                {
                    "id": hf_id,
                    "is_m2m": bool(is_m2m),
                    "device": device,
                }
            )
        except Exception as e:
            # Don't crash warmup on one failure; just record it
            err_str = str(e)
            logger.exception("Warmup: failed to load %s: %s", hf_id, err_str)
            failed[hf_id] = err_str

    return {
        "status": "ok",
        "requested_models": sorted(unique_ids),
        "loaded": loaded,
        "failed": failed,
        "cached_models_now": list(_LOADED_MODELS.keys()),
    }


@app.post("/detect", response_model=DetectResponse)
def detect(req: DetectRequest):
    text = req.text or ""
    if not text.strip():
        raise HTTPException(status_code=400, detail="Empty text")
    top_k = max(1, min(10, int(req.top_k or 3)))
    items = detect_language(text, top_k=top_k)
    detections = [DetectItem(lang=lang, prob=prob) for lang, prob in items]
    return DetectResponse(detections=detections)


@app.post("/translate", response_model=TranslateResponse)
def translate(req: TranslateRequest):
    text = req.text or ""
    if not text.strip():
        raise HTTPException(status_code=400, detail="Empty text")

    # Normalize/validate source and target language codes
    source = req.source_lang
    src = _normalize_lang_code(source, text)
    tgt = (req.target_lang or "en").strip().lower()
    if not re.fullmatch(r"^[a-z]{2,3}$", tgt):
        tgt = "kn" if tgt.startswith("k") else "en"

    # INPUT-SIDE transliteration: Romanized Kannada -> Kannada script
    # Only if:
    #   - user explicitly enabled transliterate_romanized_kn
    #   - we detected/assumed source language 'kn'
    #   - the script of the input is Latin (i.e., not already Kannada)
    if (
        req.transliterate_romanized_kn
        and HAS_TRANSLIT
        and src == "kn"
        and detect_script(text) == "latin"
    ):
        try:
            before = text
            # Using ITRANS scheme here; your romanization is roughly close to it.
            text = sanscript_trans(before, sanscript.ITRANS, sanscript.KANNADA)
            logger.info(
                "Applied romanized-Kannada -> Kannada-script transliteration. Before: %r After: %r",
                before,
                text,
            )
        except Exception:
            logger.exception(
                "Input transliteration (romanized Kannada -> Kannada script) failed; continuing with original text."
            )

    key = (src, tgt)
    if key not in model_registry:
        if src != "en":
            pipeline = [
                f"{OPUS_PREFIX}{src}-en",
                AI4B_EN_TO_INDIC if tgt == "kn" else FALLBACK_MODEL_ID,
            ]
            hf_seq = pipeline
            logger.info(f"No registry entry for {key}, using default cascade: {hf_seq}")
        else:
            hf_seq = [AI4B_EN_TO_INDIC] if tgt == "kn" else [FALLBACK_MODEL_ID]
    else:
        seq = model_registry[key]
        hf_seq = seq if isinstance(seq, list) else [seq]

    try:
        out = translate_pipeline(
            hf_seq,
            text,
            src,
            tgt,
            max_length=int(req.max_length or 256),
            beam_size=int(req.beam_size or 4),
        )
    except Exception as e:
        logger.exception("Translation pipeline failed")
        raise HTTPException(status_code=500, detail=f"Translation pipeline error: {e}")

    item = TranslateItem(translation=out, source_lang=src, target_lang=tgt)
    return TranslateResponse(translations=[item], metadata={"used_pipeline": hf_seq})


@app.post("/translate_batch", response_model=TranslateResponse)
def translate_batch(
    texts: List[str] = Query(...),
    target_lang: str = Query(...),
    source_lang: Optional[str] = Query(None),
):
    results = []
    for t in texts:
        tr_req = TranslateRequest(
            text=t, target_lang=target_lang, source_lang=source_lang
        )
        res = translate(tr_req)
        if res.translations:
            results.append(res.translations[0])
    return TranslateResponse(
        translations=results, metadata={"batch_size": len(texts)}
    )


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)