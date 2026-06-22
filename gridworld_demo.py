import streamlit as st
import numpy as np
import time
import pandas as pd

st.set_page_config(page_title="RL GridWorld Demo", layout="wide")

# --- ĐỊNH NGHĨA MÔI TRƯỜNG GRIDWORLD ---
GRID_SIZE = 5
START = (0, 0)
GOAL = (4, 4)
TRAPS = [(1, 1), (1, 3), (3, 1), (3, 3)]
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)] # Lên, Xuống, Trái, Phải
ACTION_SYMBOLS = ['⬆️', '⬇️', '⬅️', '➡️']

def get_next_state(state, action_idx):
    action = ACTIONS[action_idx]
    next_state = (state[0] + action[0], state[1] + action[1])
    if next_state[0] < 0 or next_state[0] >= GRID_SIZE or next_state[1] < 0 or next_state[1] >= GRID_SIZE:
        return state # Đụng tường
    return next_state

def get_reward(state):
    if state == GOAL: return 100
    if state in TRAPS: return -100
    return -1

# --- GIAO DIỆN STREAMLIT ---
st.title("🤖 AI Maze Escape - Trực quan hóa quá trình học")
st.markdown("Bản demo thuật toán Reinforcement Learning trong môi trường GridWorld.")

if "q_table" not in st.session_state:
    st.session_state.q_table = np.zeros((GRID_SIZE, GRID_SIZE, 4))
if "is_trained" not in st.session_state:
    st.session_state.is_trained = False

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("⚙️ Bảng Điều Khiển")
    episodes = st.slider("Số chặng (Episodes) huấn luyện:", 10, 1000, 100)
    
    if st.button("🚀 1. Huấn luyện AI ngay!"):
        with st.spinner("AI đang cày cuốc trong mê cung..."):
            # Thuật toán Q-Learning cơ bản
            q_table = np.zeros((GRID_SIZE, GRID_SIZE, 4))
            for _ in range(episodes):
                state = START
                while state != GOAL and state not in TRAPS:
                    # Epsilon-greedy
                    if np.random.rand() < 0.1:
                        action = np.random.choice(4)
                    else:
                        action = np.argmax(q_table[state[0], state[1]])
                    
                    next_state = get_next_state(state, action)
                    reward = get_reward(next_state)
                    
                    # Cập nhật Q-Table
                    best_next_action = np.argmax(q_table[next_state[0], next_state[1]])
                    q_table[state[0], state[1], action] += 0.1 * (reward + 0.9 * q_table[next_state[0], next_state[1], best_next_action] - q_table[state[0], state[1], action])
                    state = next_state
            
            st.session_state.q_table = q_table
            st.session_state.is_trained = True
        st.success("Huấn luyện hoàn tất! AI đã có não.")

with col2:
    st.subheader("📺 Màn hình mô phỏng")
    board_placeholder = st.empty()

    def draw_board(current_state=None, show_policy=False):
        board = [["⬜" for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
        for trap in TRAPS:
            board[trap[0]][trap[1]] = "💣"
        board[GOAL[0]][GOAL[1]] = "🏆"
        
        if show_policy and st.session_state.is_trained:
            for r in range(GRID_SIZE):
                for c in range(GRID_SIZE):
                    if (r, c) not in TRAPS and (r, c) != GOAL:
                        best_a = np.argmax(st.session_state.q_table[r, c])
                        # Chỉ hiện mũi tên nếu Q-value lớn hơn 0 (đã học được đường)
                        if np.max(st.session_state.q_table[r, c]) != 0:
                            board[r][c] = ACTION_SYMBOLS[best_a]

        if current_state:
            board[current_state[0]][current_state[1]] = "🤖"
            
        # Chuyển ma trận thành giao diện đẹp mắt
        df = pd.DataFrame(board)
        # Sử dụng HTML để render emoji to và căn giữa
        html = "<table style='width:100%; text-align:center; font-size:40px;'>"
        for row in board:
            html += "<tr>"
            for cell in row:
                html += f"<td style='padding: 10px; border: 1px solid #ddd;'>{cell}</td>"
            html += "</tr>"
        html += "</table>"
        board_placeholder.markdown(html, unsafe_allow_html=True)

    # Hiển thị bảng mặc định
    draw_board(current_state=START)

col3, col4 = st.columns(2)
with col3:
    if st.button("👀 2. Xem Chính Sách (Policy)"):
        if not st.session_state.is_trained:
            st.warning("Bạn phải huấn luyện AI trước!")
        else:
            draw_board(show_policy=True)

with col4:
    if st.button("▶️ 3. Xem AI tự chạy (Animation)"):
        if not st.session_state.is_trained:
            st.warning("AI chưa được huấn luyện, nó không biết đường đi đâu!")
        else:
            state = START
            path = [state]
            steps = 0
            while state != GOAL and state not in TRAPS and steps < 20:
                draw_board(current_state=state)
                time.sleep(0.3) # Tốc độ di chuyển của Robot
                action = np.argmax(st.session_state.q_table[state[0], state[1]])
                state = get_next_state(state, action)
                steps += 1
            draw_board(current_state=state)
            if state == GOAL:
                st.balloons()
            else:
                st.error("AI đã đi vào bom hoặc kẹt!")