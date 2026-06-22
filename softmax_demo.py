import streamlit as st
import numpy as np

# Set up giao diện
st.set_page_config(page_title="Softmax Policy Demo", layout="centered")
st.title("🎮 Softmax Policy Interactive Demo")
st.markdown("Kéo các thanh trượt bên dưới để xem AI thay đổi xác suất quyết định như thế nào!")

# Tạo 2 cột: Cột 1 chỉnh thông số, Cột 2 hiện biểu đồ
col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Tinh chỉnh Điểm Q-Value")
    q_up = st.slider("⬆️ Up (Lên)", -2.0, 5.0, 1.0, 0.1)
    q_down = st.slider("⬇️ Down (Xuống)", -2.0, 5.0, 2.0, 0.1)
    q_left = st.slider("⬅️ Left (Trái)", -2.0, 5.0, 0.5, 0.1)
    q_right = st.slider("➡️ Right (Phải)", -2.0, 5.0, 1.5, 0.1)
    
    st.markdown("---")
    st.subheader("2. Tinh chỉnh Nhiệt độ (Temperature)")
    temp = st.slider("🌡️ Temperature (Độ ngẫu nhiên)", 0.1, 5.0, 0.5, 0.1)

# Logic tính toán y hệt trong slide của bạn
q_values = np.array([q_up, q_down, q_left, q_right])
scaled_values = q_values / temp
exp_values = np.exp(scaled_values)
probabilities = exp_values / np.sum(exp_values)

with col2:
    st.subheader("🧠 Xác suất quyết định của AI")
    # Vẽ biểu đồ cột
    chart_data = {
        "Up": probabilities[0],
        "Down": probabilities[1],
        "Left": probabilities[2],
        "Right": probabilities[3]
    }
    st.bar_chart(chart_data)
    
    # Tung xúc xắc chọn hành động thực tế
    actions = ["Up", "Down", "Left", "Right"]
    chosen_action = np.random.choice(actions, p=probabilities)
    
    st.success(f"🎯 Hành động được AI chọn ở lượt này: **{chosen_action}**")