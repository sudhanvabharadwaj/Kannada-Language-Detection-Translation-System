# streamlit_app.py

import streamlit as st
import requests
from typing import List, Dict, Any

DEFAULT_API_BASE = "http://127.0.0.1:8000"  # change if your FastAPI runs elsewhere

st.set_page_config(page_title="ಕನ್ನಡ ಕಲಿ: Translate & Detect", layout="centered")

st.title("ಕನ್ನಡ ಕಲಿ: Translate & Detect")
st.caption(
    "Use the API to translate **to and from Kannada (kn)** and explore language detection. "
    "Backend: FastAPI + IndicTrans2 + OPUS/M2M."
)

# ---------------- Sidebar: Backend controls ----------------
st.sidebar.header("Backend Settings")

api_base = st.sidebar.text_input("API base URL", value=DEFAULT_API_BASE)

st.sidebar.markdown("### Health & Warmup")

col_h1, col_h2 = st.sidebar.columns(2)

with col_h1:
    if st.button("Check /health"):
        try:
            r = requests.get(f"{api_base}/health", timeout=10)
            r.raise_for_status()
            st.sidebar.success("✅ /health OK")
            st.sidebar.json(r.json())
        except Exception as e:
            st.sidebar.error(f"❌ /health failed: {e}")

with col_h2:
    if st.button("Run /warmup"):
        st.sidebar.info("🚀 Warming up models… this may take a while.")
        try:
            r = requests.post(f"{api_base}/warmup", timeout=600)
            r.raise_for_status()
            data = r.json()
            st.sidebar.success("✅ /warmup done")
            st.sidebar.write("Cached models:")
            st.sidebar.json(data.get("cached_models_now", []))
        except Exception as e:
            st.sidebar.error(f"❌ /warmup failed: {e}")

st.sidebar.markdown("---")
st.sidebar.markdown("### Language Detection Settings")
top_k = st.sidebar.number_input("Top-k detections for /detect", min_value=1, max_value=10, value=3)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "Use the tabs in the main area to:\n"
    "- Detect language (/detect)\n"
    "- Translate with Kannada as source or target (/translate)\n"
)

# ---------------- Main UI: Tabs ----------------
tab_translate, tab_detect = st.tabs(["🔁 Translate (Kannada-focused)", "🔍 Detect language"])

# -------- Translate tab --------
with tab_translate:
    st.subheader("Kannada-centric Translation")

    text = st.text_area(
        "Input text",
        height=200,
        placeholder="Type or paste a sentence here…",
    )

    st.markdown("**Direction**")
    mode = st.radio(
        "",
        ["Other language → Kannada (kn)", "Kannada (kn) → Other language"],
        horizontal=True,
    )

    # Common non-Kannada languages supported by your backend
    OTHER_LANG_OPTIONS = [
        "en", "hi", "ta", "te", "ml", "mr",
        "bn", "gu", "pa", "or", "as", "ur",
        "fr", "de", "es", "ru", "zh", "ja"
    ]

    transliterate_roman = False
    payload: Dict[str, Any] = {}

    if mode == "Other language → Kannada (kn)":
        st.markdown("**Translate from another language into Kannada**")

        st.write(
            "You can let the server auto-detect the source language, or optionally specify it."
        )

        col_src = st.columns(2)

        with col_src[0]:
            source_override = st.checkbox(
                "Manually set source language code (optional)", value=False
            )

        src_code = None
        if source_override:
            with col_src[1]:
                src_code = st.text_input(
                    "Source language (ISO code, e.g. 'en', 'hi', 'fr')",
                    value="en",
                ).strip() or None
        else:
            st.info("Source language will be auto-detected on the server.")

        target_lang = "kn"  # fixed for this mode

        # For this mode, some people might input Kannada text in English letters,
        # but since src != 'kn' conceptually, we usually don't set transliteration here.
        transliterate_roman = False

    else:  # "Kannada (kn) → Other language"
        st.markdown("**Translate from Kannada into another language**")

        st.markdown(
            "- Use this mode when your text is **Kannada**.\n"
            "- You can type either in **Kannada script** or in **English letters** (romanized Kannada)."
        )

        col_top = st.columns(2)
        with col_top[0]:
            target_lang = st.selectbox(
                "Target language code",
                options=OTHER_LANG_OPTIONS,
                index=OTHER_LANG_OPTIONS.index("en") if "en" in OTHER_LANG_OPTIONS else 0,
            )
        with col_top[1]:
            transliterate_roman = st.checkbox(
                "My input is Kannada written in English letters",
                help="Sets transliterate_romanized_kn=true so the backend converts romanized Kannada to Kannada script before translation.",
            )

        src_code = "kn"  # fixed for this mode

    # Translate button
    if st.button("Translate now"):
        if not text.strip():
            st.warning("Please enter some text to translate.")
        else:
            payload = {
                "text": text,
                "target_lang": target_lang,
                "max_length": 256,
                "beam_size": 4,
            }
            if src_code:
                payload["source_lang"] = src_code
            if transliterate_roman:
                payload["transliterate_romanized_kn"] = True

            st.write("**Request payload to /translate:**")
            st.json(payload)

            try:
                resp = requests.post(
                    f"{api_base}/translate",
                    json=payload,
                    timeout=120,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    translations = data.get("translations", [])
                    if translations:
                        st.success("✅ Translation complete")
                        for t in translations:
                            src = t.get("source_lang", "?")
                            tgt = t.get("target_lang", target_lang)
                            trans = t.get("translation", "")
                            st.markdown(f"**{src} → {tgt}**")
                            st.text_area(
                                "Translated text",
                                value=trans,
                                height=120,
                                disabled=True,
                            )
                    else:
                        st.info("No translations returned from the API.")

                    if "metadata" in data:
                        st.markdown("**Backend metadata (models / pipeline):**")
                        st.json(data["metadata"])
                else:
                    st.error(
                        f"Server returned status {resp.status_code}:\n\n{resp.text}"
                    )
            except requests.exceptions.RequestException as e:
                st.error(f"Request to /translate failed: {e}")

    st.markdown("---")
    st.markdown("**Examples to try**")
    st.markdown(
        "- Other → Kannada: `Where is the hospital located here?`\n"
        "- Kannada → English (Kannada script): `ಇಲ್ಲಿ ಆಸ್ಪತ್ರೆ ಎಲ್ಲಿದೆ?`\n"
        "- Kannada → English (romanized, tick the checkbox): `Illi hathrada aaspathre elliide?`"
    )

# -------- Detect tab --------
with tab_detect:
    st.subheader("Language Detection (/detect)")

    detect_text = st.text_area(
        "Text to analyze for language detection",
        height=200,
        placeholder="Paste any text here (Kannada, English, Hindi, etc.)…",
        key="detect_text_area",
    )

    col_d1, col_d2 = st.columns(2)

    with col_d1:
        if st.button("Run /detect"):
            if not detect_text.strip():
                st.warning("Please enter some text first.")
            else:
                payload = {"text": detect_text, "top_k": int(top_k)}
                st.write("**Request payload to /detect:**")
                st.json(payload)

                try:
                    resp = requests.post(
                        f"{api_base}/detect",
                        json=payload,
                        timeout=20,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        detections = data.get("detections", [])
                        if detections:
                            st.success("✅ Detection complete")
                            for d in detections:
                                lang = d.get("lang")
                                prob = float(d.get("prob", 0.0))
                                st.markdown(f"**{lang}** — {(prob * 100):.1f}%")
                                st.progress(min(max(prob, 0.0), 1.0))
                        else:
                            st.info("No detections returned.")
                    else:
                        st.error(
                            f"Server returned status {resp.status_code}:\n\n{resp.text}"
                        )
                except requests.exceptions.RequestException as e:
                    st.error(f"Request to /detect failed: {e}")

    with col_d2:
        st.markdown("**Tips**")
        st.markdown(
            "- Try Kannada sentences: `ನಿಮ್ಮ ದಿನವು ಚೆನ್ನಾಗಿರುತ್ತದೆ ಎಂದು ನಾನು ಭಾವಿಸುತ್ತೇನೆ.`\n"
            "- Try Hindi, English, or code-mixed sentences.\n"
            "- Use this to see what language the backend thinks your text is in."
        )

    st.markdown("---")
    st.markdown(
        "You can also inspect the backend docs directly at "
        "[`/docs`](http://127.0.0.1:8000/docs) when running locally."
    )