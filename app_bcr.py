import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from collections import Counter
import json
import os

# Cấu hình giao diện iPhone
st.set_page_config(page_title="BOT BACCARAT QUÂN", page_icon="🛡️")

st.title("🛡️ BOT BACCARAT - QUÂN")

# Khởi tạo bộ nhớ tạm (Session State)
if 'history' not in st.session_state:
    st.session_state.history = []
if 'predictions' not in st.session_state:
    st.session_state.predictions = []

# --- HÀM LOGIC (GIỮ NGUYÊN SƯỜN CỦA QUÂN) ---
def train_ai(h_list):
    h = [0 if x == 'B' else 1 for x in h_list if x != 'T']
    if len(h) < 10: return None
    df_list = []
    for i in range(len(h) - 5):
        df_list.append(h[i : i+6])
    data = pd.DataFrame(df_list, columns=['V1', 'V2', 'V3', 'V4', 'V5', 'Target'])
    model = RandomForestClassifier(n_estimators=100)
    model.fit(data.drop('Target', axis=1), data['Target'])
    return model

def analyze(h_list, model):
    h = [x for x in h_list if x != 'T']
    if len(h) < 6: return None, "Chờ thêm dữ liệu...", 0
    current_p = h[-5:]
    
    # AI Prediction
    ai_res, ai_conf = None, 0
    if model:
        input_ai = [0 if x == 'B' else 1 for x in current_p]
        input_df = pd.DataFrame([input_ai], columns=['V1', 'V2', 'V3', 'V4', 'V5'])
        ai_res_num = model.predict(input_df)[0]
        ai_res = "B" if ai_res_num == 0 else "P"
        ai_conf = np.max(model.predict_proba(input_df)) * 100
    
    return ai_res, ai_conf

# --- GIAO DIỆN NÚT BẤM ---
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("🔴 BANKER", use_container_width=True):
        st.session_state.history.append("B")
with col2:
    if st.button("🔵 PLAYER", use_container_width=True):
        st.session_state.history.append("P")
with col3:
    if st.button("⚪ TIE", use_container_width=True):
        st.session_state.history.append("T")

if st.button("🗑️ RESET DỮ LIỆU", type="secondary"):
    st.session_state.history = []
    st.rerun()

# --- HIỂN THỊ KẾT QUẢ ---
h_clean = [x for x in st.session_state.history if x != 'T']
model = train_ai(h_clean) if len(h_clean) >= 10 else None
choice, conf = analyze(st.session_state.history, model)

st.divider()
st.subheader(f"📊 Tổng ván: {len(st.session_state.history)}")
st.write(f"🕒 Cầu: {' '.join(st.session_state.history[-12:])}")

if choice:
    st.success(f"🎯 KẾT LUẬN: ĐÁNH {choice} (Tin cậy: {conf:.1f}%)")
else:
    st.warning("⏳ Đang tích lũy dữ liệu (Cần 10 ván)...")