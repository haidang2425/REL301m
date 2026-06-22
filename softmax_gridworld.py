import streamlit as st
import numpy as np
import time

# --- CẤU HÌNH TRANG & GIAO DIỆN ---
st.set_page_config(page_title="Softmax Policy Gridworld Demo", layout="wide")

# Custom CSS để giao diện trông hiện đại và chuyên nghiệp hơn
st.markdown("""
<style>
    /* Kiểu dáng cho các tiêu đề */
    h1, h2, h3 {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
        background: linear-gradient(45deg, #f1c40f, #f39c12);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    /* Khung card cho nội dung */
    .theory-card {
        background-color: #1a1c23;
        color: #ffffff !important;
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 15px;
    }
    .theory-card h4, .theory-card p, .theory-card li, .theory-card td, .theory-card th {
        color: #ffffff !important;
    }
    .badge {
        display: inline-block;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 12px;
        margin-right: 5px;
    }
    .badge-start { background-color: #3498db; color: white; }
    .badge-goal { background-color: #f1c40f; color: black; }
    .badge-trap { background-color: #e74c3c; color: white; }
    .badge-wall { background-color: #7f8c8d; color: white; }
</style>
""", unsafe_allow_html=True)

st.title("🧠 Softmax Policy & Reinforcement Learning Demo")
st.markdown("Công cụ trực quan tương tác giúp thuyết trình về **Softmax Action Selection** trong học tăng cường (Reinforcement Learning).")

# --- HẰNG SỐ GRIDWORLD ---
GRID_SIZE = 5
START = (0, 0)
GOAL = (4, 4)
OBSTACLES = [(1, 1), (1, 3), (3, 1), (3, 3)]
TRAPS = [(1, 2), (3, 2)]

# --- KHỞI TẠO TRẠNG THÁI (SESSION STATE) ---
if 'q_table' not in st.session_state:
    st.session_state.q_table = {}
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            # Mỗi ô có 4 hành động: [Lên (0), Xuống (1), Trái (2), Phải (3)]
            st.session_state.q_table[(r, c)] = [0.0, 0.0, 0.0, 0.0]

if 'agent_pos' not in st.session_state:
    st.session_state.agent_pos = START

if 'step_count' not in st.session_state:
    st.session_state.step_count = 0

if 'episode_count' not in st.session_state:
    st.session_state.episode_count = 0

if 'last_action' not in st.session_state:
    st.session_state.last_action = None

if 'last_reward' not in st.session_state:
    st.session_state.last_reward = None

if 'last_probs' not in st.session_state:
    st.session_state.last_probs = [0.25, 0.25, 0.25, 0.25]

# --- CÁC HÀM TRỢ GIÚP ---

def reset_env():
    st.session_state.agent_pos = START
    st.session_state.step_count = 0
    st.session_state.last_action = None
    st.session_state.last_reward = None
    st.session_state.last_probs = [0.25, 0.25, 0.25, 0.25]

def clear_q_table():
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            st.session_state.q_table[(r, c)] = [0.0, 0.0, 0.0, 0.0]
    reset_env()
    st.session_state.episode_count = 0

def step_agent(temp, alpha, gamma):
    row, col = st.session_state.agent_pos
    q_vals = st.session_state.q_table[(row, col)]
    
    # Softmax Action Selection (Tránh tràn số bằng cách trừ Max Q)
    q_vals_np = np.array(q_vals)
    max_q = np.max(q_vals_np)
    scaled_q = (q_vals_np - max_q) / temp
    exp_q = np.exp(scaled_q)
    probs = exp_q / np.sum(exp_q)
    
    # Lựa chọn hành động theo phân phối xác suất
    action = np.random.choice([0, 1, 2, 3], p=probs)
    
    # Tính toán vị trí tiếp theo
    next_row, next_col = row, col
    if action == 0:  # Up
        next_row = max(0, row - 1)
    elif action == 1:  # Down
        next_row = min(GRID_SIZE - 1, row + 1)
    elif action == 2:  # Left
        next_col = max(0, col - 1)
    elif action == 3:  # Right
        next_col = min(GRID_SIZE - 1, col + 1)
        
    # Xử lý va chạm chướng ngại vật
    if (next_row, next_col) in OBSTACLES:
        next_row, next_col = row, col
        reward = -0.2  # Phạt nhẹ khi đâm vào tường
    elif (next_row, next_col) in TRAPS:
        reward = -10.0  # Phạt nặng khi rơi vào bẫy
    elif (next_row, next_col) == GOAL:
        reward = 10.0  # Thưởng lớn khi đạt mục tiêu
    else:
        reward = -0.1  # Chi phí di chuyển để kích thích tìm đường ngắn nhất
        
    # Cập nhật Q-Value (Q-Learning)
    next_q_vals = st.session_state.q_table[(next_row, next_col)]
    is_terminal = (next_row, next_col) in TRAPS or (next_row, next_col) == GOAL
    max_next_q = 0.0 if is_terminal else max(next_q_vals)
    
    old_q = st.session_state.q_table[(row, col)][action]
    new_q = old_q + alpha * (reward + gamma * max_next_q - old_q)
    st.session_state.q_table[(row, col)][action] = new_q
    
    # Cập nhật trạng thái Agent
    st.session_state.last_action = action
    st.session_state.last_reward = reward
    st.session_state.last_probs = probs
    st.session_state.step_count += 1
    
    if is_terminal:
        st.session_state.episode_count += 1
        st.session_state.agent_pos = START
    else:
        st.session_state.agent_pos = (next_row, next_col)
        
    return is_terminal

def pre_train(episodes=200, temp=0.5, alpha=0.1, gamma=0.9):
    for _ in range(episodes):
        state = START
        steps = 0
        while steps < 100:
            row, col = state
            q_vals = st.session_state.q_table[(row, col)]
            q_vals_np = np.array(q_vals)
            
            # Softmax
            max_q = np.max(q_vals_np)
            scaled_q = (q_vals_np - max_q) / temp
            exp_q = np.exp(scaled_q)
            probs = exp_q / np.sum(exp_q)
            action = np.random.choice([0, 1, 2, 3], p=probs)
            
            # Move
            next_row, next_col = state
            if action == 0: next_row = max(0, state[0] - 1)
            elif action == 1: next_row = min(GRID_SIZE - 1, state[0] + 1)
            elif action == 2: next_col = max(0, state[1] - 1)
            elif action == 3: next_col = min(GRID_SIZE - 1, state[1] + 1)
            
            if (next_row, next_col) in OBSTACLES:
                next_row, next_col = state[0], state[1]
                reward = -0.2
            elif (next_row, next_col) in TRAPS:
                reward = -10.0
            elif (next_row, next_col) == GOAL:
                reward = 10.0
            else:
                reward = -0.1
                
            next_q_vals = st.session_state.q_table[(next_row, next_col)]
            is_terminal = (next_row, next_col) in TRAPS or (next_row, next_col) == GOAL
            max_next_q = 0.0 if is_terminal else max(next_q_vals)
            
            # Update
            st.session_state.q_table[state][action] += alpha * (reward + gamma * max_next_q - st.session_state.q_table[state][action])
            
            if is_terminal:
                break
            state = (next_row, next_col)
            steps += 1

def render_grid_html(q_table, agent_pos):
    grid_html = """
    <div style="display: grid; grid-template-columns: repeat(5, 75px); gap: 6px; justify-content: center; background-color: #151821; padding: 12px; border-radius: 12px; box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37); border: 1px solid rgba(255, 255, 255, 0.1); width: fit-content; margin: 0 auto;">
    """
    
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            cell = (r, c)
            is_agent = cell == agent_pos
            
            bg_style = "background: rgba(255, 255, 255, 0.03);"
            border_style = "border: 1px solid rgba(255, 255, 255, 0.08);"
            cell_content = ""
            
            if cell in OBSTACLES:
                bg_style = "background: linear-gradient(135deg, #2c3e50, #34495e);"
                cell_content = '<div style="font-size: 24px; display: flex; align-items: center; justify-content: center; height: 100%;">🧱</div>'
            elif cell == GOAL:
                bg_style = "background: linear-gradient(135deg, #f1c40f, #f39c12); box-shadow: 0 0 15px rgba(241, 196, 15, 0.6);"
                cell_content = '<div style="font-size: 24px; display: flex; align-items: center; justify-content: center; height: 100%;">🏆</div>'
            elif cell in TRAPS:
                bg_style = "background: linear-gradient(135deg, #e74c3c, #c0392b); box-shadow: 0 0 10px rgba(231, 76, 60, 0.5);"
                cell_content = '<div style="font-size: 24px; display: flex; align-items: center; justify-content: center; height: 100%;">💀</div>'
            else:
                # Tính heatmap dựa trên max Q-value
                q_vals = q_table.get(cell, [0.0, 0.0, 0.0, 0.0])
                max_q = max(q_vals)
                
                if max_q > 0.05:
                    alpha = min(0.7, max_q / 5.0)
                    bg_style = f"background: rgba(46, 213, 115, {alpha:.2f});"
                    border_style = "border: 1px solid rgba(46, 213, 115, 0.4);"
                elif max_q < -0.05:
                    alpha = min(0.7, abs(max_q) / 5.0)
                    bg_style = f"background: rgba(255, 71, 87, {alpha:.2f});"
                    border_style = "border: 1px solid rgba(255, 71, 87, 0.4);"
                
                # Tạo sub-grid hiển thị giá trị Q ở 4 rìa
                up_val = f"{q_vals[0]:.1f}" if abs(q_vals[0]) > 0.05 else ""
                down_val = f"{q_vals[1]:.1f}" if abs(q_vals[1]) > 0.05 else ""
                left_val = f"{q_vals[2]:.1f}" if abs(q_vals[2]) > 0.05 else ""
                right_val = f"{q_vals[3]:.1f}" if abs(q_vals[3]) > 0.05 else ""
                
                start_label = '<span style="font-size: 9px; color: #3498db; font-weight: bold;">S</span>' if cell == START else ""
                
                cell_content = f"""
                <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; grid-template-rows: 1fr 1fr 1fr; width: 100%; height: 100%; text-align: center; align-items: center; font-size: 8px; color: rgba(255,255,255,0.7); font-family: monospace;">
                    <div></div><div style="font-weight: bold; color: #fff;">{up_val}</div><div></div>
                    <div style="font-weight: bold; color: #fff;">{left_val}</div>
                    <div style="font-size: 14px; position: relative;">{start_label}</div>
                    <div style="font-weight: bold; color: #fff;">{right_val}</div>
                    <div></div><div style="font-weight: bold; color: #fff;">{down_val}</div><div></div>
                </div>
                """
                
            # Đè Agent lên nếu đang ở ô hiện tại
            if is_agent:
                cell_content = """
                <div style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; display: flex; align-items: center; justify-content: center; font-size: 28px; z-index: 10; animation: agentPulse 1.5s infinite alternate;">
                    🤖
                </div>
                """ + (f'<div style="opacity: 0.15; width: 100%; height: 100%;">{cell_content}</div>' if cell_content else "")
                
            grid_html += f'<div style="width: 75px; height: 75px; position: relative; border-radius: 8px; overflow: hidden; {bg_style} {border_style}">{cell_content}</div>'
            
    grid_html += '</div>'
    
    pulse_style = """
    <style>
    @keyframes agentPulse {
      0% { transform: scale(0.85); }
      100% { transform: scale(1.1); }
    }
    </style>
    """
    return pulse_style + grid_html

def render_decision_card(q_vals, probs, temp):
    actions = ["Lên (Up)", "Xuống (Down)", "Trái (Left)", "Phải (Right)"]
    icons = ["⬆️", "⬇️", "⬅️", "➡️"]
    colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6"]
    
    card_html = """
    <div style="background-color: #151821; padding: 16px; border-radius: 12px; border: 1px solid rgba(255, 255, 255, 0.1); font-family: sans-serif; color: white;">
        <h4 style="margin: 0 0 10px 0; color: #f1c40f; font-size: 16px;">📊 Bảng phân tích Q-Value & Xác suất Softmax</h4>
    """
    
    # Tính exp(Q/T)
    q_vals_np = np.array(q_vals)
    max_q = np.max(q_vals_np)
    scaled_q = (q_vals_np - max_q) / temp
    exp_q = np.exp(scaled_q)
    
    card_html += '<table style="width: 100%; border-collapse: collapse; text-align: left; font-size: 13px;">'
    card_html += '<tr style="border-bottom: 1px solid rgba(255,255,255,0.1); color: #888; font-size: 11px;"><th>Hành động</th><th style="padding-left: 8px;">Q-Value</th><th style="padding-left: 8px;">e^(Q/T)</th><th style="padding-left: 10px;">Xác suất lựa chọn</th></tr>'
    
    for i in range(4):
        pct = probs[i] * 100
        q_val = q_vals[i]
        val_exp = exp_q[i]
        
        q_color = "#2ecc71" if q_val > 0 else ("#e74c3c" if q_val < 0 else "#fff")
        
        card_html += f"""
        <tr style="border-bottom: 1px solid rgba(255,255,255,0.05);">
            <td style="padding: 10px 0; font-weight: bold;">{icons[i]} {actions[i]}</td>
            <td style="font-family: monospace; font-weight: bold; color: {q_color}; padding-left: 8px;">{q_val:+.2f}</td>
            <td style="font-family: monospace; color: #ccc; padding-left: 8px;">{val_exp:.3f}</td>
            <td style="width: 45%; padding-left: 10px;">
                <div style="display: flex; align-items: center; gap: 8px;">
                    <div style="flex-grow: 1; background: rgba(255,255,255,0.08); height: 8px; border-radius: 4px; overflow: hidden; min-width: 60px;">
                        <div style="background: {colors[i]}; width: {pct:.1f}%; height: 100%; border-radius: 4px;"></div>
                    </div>
                    <span style="font-family: monospace; font-weight: bold; width: 45px; text-align: right; color: #f1c40f;">{pct:.1f}%</span>
                </div>
            </td>
        </tr>
        """
    card_html += '</table>'
    card_html += '</div>'
    return card_html


# --- KHỞI TẠO TABS ---
tab1, tab2, tab3 = st.tabs(["🎮 Game Gridworld Demo", "🎚️ Softmax Calculator (Gốc)", "📖 Giải thích Lý thuyết"])

# =====================================================================
# TAB 1: 🎮 GAME GRIDWORLD DEMO
# =====================================================================
with tab1:
    col_ctrl, col_main = st.columns([1, 2])
    
    with col_ctrl:
        st.subheader("⚙️ Cấu hình Tương tác")
        
        temp = st.slider("🌡️ Nhiệt độ T (Temperature)", 0.05, 5.0, 0.5, 0.05, help="Nhiệt độ kiểm soát độ ngẫu nhiên. T nhỏ -> Ưu tiên hành động tốt nhất (Khai thác). T lớn -> Chọn ngẫu nhiên (Khám phá).")
        
        with st.expander("🛠️ Cấu hình thuật toán RL", expanded=False):
            alpha = st.slider("⚡ Tốc độ học (Learning Rate α)", 0.05, 1.0, 0.1, 0.05)
            gamma = st.slider("🌀 Hệ số chiết khấu (Discount γ)", 0.5, 0.99, 0.9, 0.05)
            
        st.markdown("---")
        st.subheader("🎮 Bảng Điều khiển Agent")
        
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            step_btn = st.button("👣 Chạy 1 Bước", use_container_width=True)
        with btn_col2:
            reset_btn = st.button("🔄 Reset Vị Trí", use_container_width=True)
            
        autorun = st.checkbox("▶️ Chạy tự động (Auto-run)", value=False)
        delay = st.slider("⏱️ Tốc độ chạy tự động (s)", 0.05, 1.5, 0.3, 0.05)
        
        st.markdown("---")
        st.subheader("🏋️ Huấn luyện AI")
        st.markdown("Để demo thấy rõ đường đi tối ưu, hãy huấn luyện nhanh Q-Table trước:")
        
        train_col1, train_col2 = st.columns(2)
        with train_col1:
            if st.button("🏋️ Train 200 Eps", use_container_width=True):
                with st.spinner("Đang huấn luyện..."):
                    pre_train(episodes=200, temp=temp, alpha=alpha, gamma=gamma)
                st.success("Đã huấn luyện 200 episodes!")
        with train_col2:
            if st.button("🗑️ Reset Q-Table", use_container_width=True):
                clear_q_table()
                st.warning("Đã xóa sạch Q-Table!")
                
        # Trực quan hóa chú thích
        st.markdown("""
        <div style="font-size: 12px; margin-top: 15px; padding: 10px; background-color: rgba(255,255,255,0.02); border-radius: 8px; border: 1px solid rgba(255,255,255,0.05);">
            <b>Chú thích Lưới:</b><br/>
            🤖 Agent | 🏆 Đích (+10) | 💀 Bẫy (-10) | 🧱 Tường<br/>
            <span style="color:#2ecc71;">■</span> Ô màu xanh: Q-Value Dương (Đường đi tốt)<br/>
            <span style="color:#e74c3c;">■</span> Ô màu đỏ: Q-Value Âm (Bẫy/Nguy hiểm)
        </div>
        """, unsafe_allow_html=True)
        
    with col_main:
        # Cập nhật trạng thái khi nhấn nút bấm thủ công
        if step_btn and not autorun:
            step_agent(temp, alpha, gamma)
        if reset_btn:
            reset_env()
            
        # Hiển thị Grid và Decision Card
        grid_col, data_col = st.columns([1.1, 0.9])
        
        with grid_col:
            st.markdown("<h3 style='text-align: center; margin-bottom: 10px;'>🗺️ Bản đồ Gridworld Live</h3>", unsafe_allow_html=True)
            st.markdown(render_grid_html(st.session_state.q_table, st.session_state.agent_pos), unsafe_allow_html=True)
            
            # Thông số hiện tại
            st.markdown(f"""
            <div style="display: flex; justify-content: space-around; margin-top: 15px; text-align: center;">
                <div><span style="font-size: 13px; color:#888;">Số bước đi</span><br/><strong style="font-size: 18px; color: #3498db;">{st.session_state.step_count}</strong></div>
                <div><span style="font-size: 13px; color:#888;">Số Episode hoàn thành</span><br/><strong style="font-size: 18px; color: #f1c40f;">{st.session_state.episode_count}</strong></div>
                <div><span style="font-size: 13px; color:#888;">Phần thưởng lượt cuối</span><br/><strong style="font-size: 18px; color: #2ecc71;">{st.session_state.last_reward if st.session_state.last_reward is not None else 0.0:+.2f}</strong></div>
            </div>
            """, unsafe_allow_html=True)
            
        with data_col:
            st.markdown("<h3>🎯 Quyết định Softmax của Agent</h3>", unsafe_allow_html=True)
            
            # Trực quan công thức toán
            st.latex(r"P(a | s) = \frac{e^{Q(s, a) / T}}{\sum_{b} e^{Q(s, b) / T}}")
            
            r, c = st.session_state.agent_pos
            curr_q = st.session_state.q_table[(r, c)]
            
            st.markdown(render_decision_card(curr_q, st.session_state.last_probs, temp), unsafe_allow_html=True)
            
            # Hiển thị hành động cuối cùng
            action_names = ["⬆️ Lên (Up)", "⬇️ Xuống (Down)", "⬅️ Trái (Left)", "➡️ Phải (Right)"]
            if st.session_state.last_action is not None:
                st.info(f"👉 **Hành động cuối được chọn:** {action_names[st.session_state.last_action]}")
            else:
                st.info("Chưa có hành động nào được thực hiện. Bấm '👣 Chạy 1 Bước' hoặc chọn '▶️ Chạy tự động'!")

    # Xử lý tự động chạy (Auto-run loop)
    if autorun:
        step_agent(temp, alpha, gamma)
        time.sleep(delay)
        st.rerun()

# =====================================================================
# TAB 2: 🎚️ SIMPLE SOFTMAX CALCULATOR (GỐC)
# =====================================================================
with tab2:
    st.markdown("### 🎚️ Bộ tính toán giá trị Softmax thủ công")
    st.write("Nhập trực tiếp các giá trị Q-Value của 4 hành động và điều chỉnh Nhiệt độ (Temperature) để xem sự phân phối xác suất thay đổi một cách trực quan nhất.")
    
    col_sliders, col_chart = st.columns(2)
    
    with col_sliders:
        st.subheader("1. Thiết lập các Q-Value")
        q_up = st.slider("⬆️ Q-Value Up (Lên)", -2.0, 5.0, 1.0, 0.1, key="tab2_q_up")
        q_down = st.slider("⬇️ Q-Value Down (Xuống)", -2.0, 5.0, 2.0, 0.1, key="tab2_q_down")
        q_left = st.slider("⬅️ Q-Value Left (Trái)", -2.0, 5.0, 0.5, 0.1, key="tab2_q_left")
        q_right = st.slider("➡️ Q-Value Right (Phải)", -2.0, 5.0, 1.5, 0.1, key="tab2_q_right")
        
        st.markdown("---")
        st.subheader("2. Điều chỉnh Nhiệt độ (Temperature)")
        temp_calc = st.slider("🌡️ Nhiệt độ T", 0.1, 5.0, 0.5, 0.1, key="tab2_temp")
        
    # Tính toán softmax y hệt slide
    q_values = np.array([q_up, q_down, q_left, q_right])
    scaled_values = q_values / temp_calc
    exp_values = np.exp(scaled_values)
    probabilities = exp_values / np.sum(exp_values)
    
    with col_chart:
        st.subheader("🧠 Kết quả tính toán & Xác suất quyết định")
        
        # Vẽ biểu đồ cột
        chart_data = {
            "Lên (Up)": probabilities[0],
            "Xuống (Down)": probabilities[1],
            "Trái (Left)": probabilities[2],
            "Phải (Right)": probabilities[3]
        }
        st.bar_chart(chart_data)
        
        # Công thức tính trực tiếp từng phần
        st.markdown("#### Chi tiết các bước tính:")
        
        sum_exp = np.sum(exp_values)
        st.latex(rf"\sum e^{{Q/T}} = e^{{{q_up:.1f}/{temp_calc:.1f}}} + e^{{{q_down:.1f}/{temp_calc:.1f}}} + e^{{{q_left:.1f}/{temp_calc:.1f}}} + e^{{{q_right:.1f}/{temp_calc:.1f}}} = {sum_exp:.3f}")
        
        st.markdown(f"""
        *   **Xác suất Lên (Up):** $e^{{{q_up:.1f}/{temp_calc:.1f}}} / {sum_exp:.3f} = {probabilities[0]*100:.1f}\%$
        *   **Xác suất Xuống (Down):** $e^{{{q_down:.1f}/{temp_calc:.1f}}} / {sum_exp:.3f} = {probabilities[1]*100:.1f}\%$
        *   **Xác suất Trái (Left):** $e^{{{q_left:.1f}/{temp_calc:.1f}}} / {sum_exp:.3f} = {probabilities[2]*100:.1f}\%$
        *   **Xác suất Phải (Phải):** $e^{{{q_right:.1f}/{temp_calc:.1f}}} / {sum_exp:.3f} = {probabilities[3]*100:.1f}\%$
        """)
        
        # Tung xúc xắc chọn hành động ngẫu nhiên theo phân phối
        actions = ["Lên (Up)", "Xuống (Down)", "Trái (Left)", "Phải (Right)"]
        chosen_action = np.random.choice(actions, p=probabilities)
        st.success(f"🎯 Hành động được AI rút thăm chọn: **{chosen_action}**")

# =====================================================================
# TAB 3: 📖 GIẢI THÍCH LÝ THUYẾT
# =====================================================================
with tab3:
    st.markdown("### 📖 Tổng quan về Softmax Action Selection")
    
    st.markdown("""
    <div class="theory-card">
        <h4>1. Khái niệm cơ bản</h4>
        Trong Học tăng cường (Reinforcement Learning), <b>Exploration (Khám phá)</b> và <b>Exploitation (Khai thác)</b> luôn mâu thuẫn nhau:
        <ul>
            <li><b>Khai thác (Exploitation):</b> Chọn hành động tốt nhất hiện tại để đạt phần thưởng tối đa (Greedy). Nhưng điều này có thể bỏ lỡ các con đường tốt hơn chưa từng khám phá.</li>
            <li><b>Khám phá (Exploration):</b> Chọn các hành động ngẫu nhiên để tìm hiểu thêm về môi trường. Nhưng nếu lạm dụng sẽ lãng phí tài nguyên và làm giảm hiệu quả.</li>
        </ul>
        <b>Softmax Policy</b> giải quyết mâu thuẫn này bằng cách gán xác suất cho mỗi hành động tỉ lệ thuận với ước lượng giá trị <b>Q-Value</b> của chúng.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="theory-card">
        <h4>2. Công thức toán học</h4>
        Xác suất chọn hành động $a$ ở trạng thái $s$ được cho bởi:
    </div>
    """, unsafe_allow_html=True)
    st.latex(r"P(a | s) = \frac{e^{Q(s,a) / T}}{\sum_{b} e^{Q(s,b) / T}}")
    st.markdown("""
    <div class="theory-card" style="margin-top: -15px;">
        Trong đó:
        <ul>
            <li><b>$Q(s,a)$:</b> Giá trị ước lượng của hành động $a$ tại trạng thái $s$.</li>
            <li><b>$T$ (Nhiệt độ - Temperature):</b> Tham số kiểm soát độ phân tán xác suất.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="theory-card">
        <h4>3. Ý nghĩa vật lý của Nhiệt độ $T$ (Temperature)</h4>
        <ul>
            <li><b>Khi $T$ tiến về 0 ($T \to 0$):</b>
                Phân phối xác suất trở nên cực đoan. Hành động có Q-value cao nhất sẽ có xác suất gần bằng <b>100%</b>, hành động khác gần <b>0%</b>. 
                👉 AI hành xử hoàn toàn <b>Greedy (Khai thác)</b>.
            </li>
            <li><b>Khi $T$ rất lớn ($T \to \infty$):</b>
                Mẫu số và tử số của tất cả hành động đều có giá trị tương đương nhau. 
                👉 Tất cả hành động có xác suất chọn bằng nhau (phân phối đều). AI hành xử hoàn toàn <b>Ngẫu nhiên (Khám phá)</b>.
            </li>
        </ul>
    </div>
    
    <div class="theory-card">
        <h4>4. So sánh với chiến lược ε-Greedy</h4>
        <table style="width: 100%; border-collapse: collapse; text-align: left; color: white;">
            <tr style="border-bottom: 2px solid rgba(255,255,255,0.2); font-weight: bold;">
                <th style="padding: 10px 0;">Đặc điểm</th>
                <th>ε-Greedy</th>
                <th>Softmax Policy</th>
            </tr>
            <tr style="border-bottom: 1px solid rgba(255,255,255,0.1);">
                <td style="padding: 10px 0; font-weight: bold;">Đánh giá hành động không tối ưu</td>
                <td>Đối xử với mọi hành động không tối ưu như nhau (đều chia đều xác suất ε).</td>
                <td>Phân cấp hành động dựa trên Q-value. Hành động tệ nhì vẫn có xác suất được chọn lớn hơn hành động tệ nhất.</td>
            </tr>
            <tr>
                <td style="padding: 10px 0; font-weight: bold;">Ứng dụng phù hợp</td>
                <td>Thích hợp khi các hành động tệ không quá gây hại.</td>
                <td>Quan trọng khi các hành động tệ nhất có thể gây hậu quả nghiêm trọng (ví dụ: đâm xe, phá hủy hệ thống). Softmax sẽ tránh xa các hành động này hơn.</td>
            </tr>
        </table>
    </div>
    """, unsafe_allow_html=True)
