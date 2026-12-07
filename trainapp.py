import streamlit as st
import joblib
import numpy as np
import tempfile
import os
import re
import librosa
import soundfile as sf
import whisper
import json
import time

from streamlit_lottie import st_lottie

st.set_page_config(page_title="Dialectra", layout="wide")

# ================= SESSION =================
if "page" not in st.session_state:
    st.session_state.page = "home"

# ================= LOAD =================
svm = joblib.load("svm_modelx.pkl")
vectorizer = joblib.load("vectorizerx.pkl")

@st.cache_resource
def load_whisper():
    return whisper.load_model("base")

whisper_model = load_whisper()

# ================= LOAD LOTTIE =================
def load_lottie(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

robot = load_lottie("robo_transparent.json")

# ================= STYLE =================
st.markdown("""
<style>

.block-container {
    padding-top: 0rem !important;
}

section.main > div:first-child {
    padding-top: 0rem !important;
}

.stApp {
    background: #f8fafc;
    color: #111827;
    font-family: 'Inter', sans-serif;
}

.stButton > button {
    border-radius: 25px;
    padding: 10px 25px;
    background: #111827;
    color: white;
}

textarea {
    border-radius: 10px !important;
    border: 1px solid #d1d5db !important;
    padding: 12px !important;
}

</style>
""", unsafe_allow_html=True)

# ================= PREPROCESS =================
def preprocess(text):
    text = str(text)
    text = re.sub(r'[^\u0600-\u06FF\s]', '', text)
    text = re.sub('[إأآا]', 'ا', text)
    text = re.sub('ى', 'ي', text)
    text = re.sub('ؤ', 'و', text)
    text = re.sub('ئ', 'ي', text)
    text = re.sub('ة', 'ه', text)
    text = re.sub(r'(.)\1+', r'\1', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# ================= MARKERS =================
STRONG_MARKERS = {
    'Egyptian': [
        'دلوقتي', 'ايه',    'كده',     'عايز',   'عاوز',
        'اوي',    'ازاي',   'خالص',    'ايوه',   'منين',
        'النهارده','بقى',   'امتا',    'امتى',   'بكام',
        'بكره',   'يا عم',  'عامل ايه','فيه ايه','ما ينفعش',
    ],
    'Saudi': [
        'وش',    'دحين',   'الحين',  'ابغى',   'ابغا',
        'ترا',   'وينك',   'وين',    'ايش',    'زين',
        'مو',    'مب',     'شلون',   'واجد',   'وايد',
        'يبغى',  'عساك',   'يعطيك',  'هاك',    'عقب',
        'لين',   'خلك',    'خلنا',   'حيل',    'مشكور',
        'سلامات','بالزبط', 'أبشر',   'أبشرك',  'ابشر',
        'ابشرك', 'چذا',    'چذب',    'گال',    'يگول',
        'چان',   'گاعد',   'ثحين',   'الثحين', 'زبالة',
        'مرة',   'اصلن',   'يعطيك العافية', 'مشكورة', 'الله يسلمك',
    ],
    'Levantine': [
        'شو',    'هيك',    'هون',    'بدي',    'بدك',
        'رح',    'عم',     'هلق',    'هلأ',    'عنجد',
        'كتير',  'هاد',    'هاي',    'منيح',   'يعني',
        'زلمه',  'زلمة',   'بقدر',   'بتقدر',  'ما في',
        'يا زلمه','هيدا',  'هيدي',   'متل',    'منشان',
        'بتيجي', 'بتروح',  'بتشوف',  'بتحكي',  'بتعرف',
    ],
}

def find_markers(text, dialect):
    found = []
    clean = preprocess(text)
    for w in STRONG_MARKERS[dialect]:
        pattern = r'(^|\s)' + re.escape(w) + r'($|\s|[؟!،,.])'
        if re.search(pattern, text) or re.search(pattern, clean):
            found.append(w)
    return found

# ================= PREDICT =================
def predict(text):
    clean_text = preprocess(text)
    vec        = vectorizer.transform([clean_text])
    scores     = svm.decision_function(vec)[0]

    saudi_idx  = list(svm.classes_).index('Saudi')
    scores[saudi_idx] -= 0.5

    sorted_scores = np.sort(scores)
    gap           = sorted_scores[-1] - sorted_scores[-2]
    predicted     = svm.classes_[np.argmax(scores)]

    egy = len(find_markers(text, 'Egyptian'))
    sau = len(find_markers(text, 'Saudi'))
    lev = len(find_markers(text, 'Levantine'))

    if egy == 0 and sau == 0 and lev == 0:
        if gap < 0.5:
            return "Ambiguous / Neutral"
        return predicted

    if sum([egy > 0, sau > 0, lev > 0]) > 1:
        return "Ambiguous / Neutral"

    if egy > 0: return 'Egyptian'
    if sau > 0: return 'Saudi'
    if lev > 0: return 'Levantine'

# ================= TRANSCRIBE =================
def transcribe(file_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(file_bytes)
        path = tmp.name

    y, sr = librosa.load(path, sr=16000)
    clean_path = path.replace(".wav", "_clean.wav")
    sf.write(clean_path, y, sr)

    result = whisper_model.transcribe(clean_path, language="ar")

    os.remove(path)
    os.remove(clean_path)

    return result["text"]

# ================= HOME =================
if st.session_state.page == "home":

    left, right = st.columns([1, 1.2])

    with left:
        st.image("logo2.png", width=260)

        st.markdown('<div style="font-size:64px;font-weight:800;">Detect Arabic Dialects Instantly</div>', unsafe_allow_html=True)
        st.markdown('<div style="color:#6b7280;font-size:18px;">AI-powered voice and text classification.</div>', unsafe_allow_html=True)

        if st.button("Try Dialectra"):
            st.session_state.page = "tool"
            st.rerun()

    with right:
        st.markdown("<div style='margin-top:120px;'>", unsafe_allow_html=True)
        st_lottie(robot, height=420)
        st.markdown("</div>", unsafe_allow_html=True)

# ================= TOOL =================
elif st.session_state.page == "tool":

    left, right = st.columns([1, 1.2])

    with left:
        st.image("logo2.png", width=220)

        st.markdown(
            '<div style="font-size:60px;font-weight:800;">Dialectra</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div style="color:#6b7280;font-size:18px;">AI-powered voice and text classification.</div>',
            unsafe_allow_html=True
        )

        mode = st.radio("", ["Text", "Upload Voice", "Live Recording"])

        user_text = None

        if mode == "Text":
            user_text = st.text_area("", placeholder="Enter Arabic text here...")

        elif mode == "Upload Voice":
            audio = st.file_uploader("", type=["wav", "mp3"])
            if audio:
                st.audio(audio)
                user_text = transcribe(audio.read())

        elif mode == "Live Recording":
            audio = st.audio_input("")
            if audio:
                st.audio(audio)
                user_text = transcribe(audio.read())

        analyze = st.button("Analyze")

        if analyze:
            with st.spinner("Processing..."):
                time.sleep(1)

                if user_text:
                    result = predict(user_text)

                    color = {
                        'Egyptian':            '#16a34a',
                        'Saudi':               '#2563eb',
                        'Levantine':           '#9333ea',
                        'Ambiguous / Neutral': '#6b7280',
                    }.get(result, '#6b7280')

                    st.markdown(f"""
                    <div style="margin-top:15px;">
                        <h3>Detected Dialect</h3>
                        <h1 style="color:{color};">{result}</h1>
                    </div>
                    """, unsafe_allow_html=True)

                    st.info(user_text)

                else:
                    st.warning("No input detected")

        if st.button("← Back"):
            st.session_state.page = "home"
            st.rerun()

    with right:
        st.markdown("<div style='margin-top:200px;'>", unsafe_allow_html=True)
        st_lottie(robot, height=420)
        st.markdown("</div>", unsafe_allow_html=True)

# ================= FOOTER =================
st.markdown("""
<div style="text-align:center; margin-top:20px; color:#888;">
⚡ Dialectra • AI Speech Intelligence
</div>
""", unsafe_allow_html=True)