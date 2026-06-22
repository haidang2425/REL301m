# 📚 Giải thích chi tiết các file Demo: Softmax Policy & Reinforcement Learning

> Tài liệu này giải thích từng file code trong bộ demo thuyết trình về **Softmax Policy** và **Học Tăng Cường (Reinforcement Learning)**.

---

## 🗺️ Tổng quan kiến thức nền

Trước khi đọc từng file, cần nắm được 3 khái niệm cốt lõi:

### 1. Reinforcement Learning (RL) — Học Tăng Cường
Một nhánh của học máy, trong đó một **Agent (Tác nhân)** học cách hành động trong một **Environment (Môi trường)** để tối đa hóa phần thưởng nhận được theo thời gian. Agent không được lập trình sẵn mà tự học qua **thử và sai (Trial & Error)**.

```
Agent ---[Hành động a]---> Môi trường
       <--[Phần thưởng R + Trạng thái mới s']---
```

### 2. Q-Value (Giá trị Hành động — Trạng thái)
`Q(s, a)` là một con số đại diện cho **"mức độ tốt"** của việc thực hiện hành động `a` khi đang ở trạng thái `s`.
- Q-Value **dương (+)** → Hành động tốt, dẫn đến nhiều phần thưởng.
- Q-Value **âm (-)** → Hành động tệ, dẫn đến phạt hoặc nguy hiểm.

### 3. Softmax Policy — Chính sách Softmax
Công thức toán biến Q-Value thành **xác suất** để chọn hành động:

$$P(a | s) = \frac{e^{Q(s, a) / T}}{\sum_{b} e^{Q(s, b) / T}}$$

- **Hành động có Q cao hơn** → Xác suất được chọn cao hơn.
- **Tham số Nhiệt độ T** điều chỉnh mức độ "khám phá" hay "khai thác".

---

---

## 📄 File 1: `softmax_demo.py` — Bộ tính toán Softmax cơ bản

### 🎯 Mục đích
Đây là file **đơn giản nhất**, được thiết kế để giải thích **công thức toán học Softmax** một cách trực quan nhất có thể. Nó hoạt động như một **"Máy tính Softmax"** tương tác.

### 🔧 Cách hoạt động (từng bước)

```
Bước 1: Người dùng nhập Q-Value cho 4 hướng (slider)
        q_up=1.0, q_down=2.0, q_left=0.5, q_right=1.5

Bước 2: Tính scaled_values = Q / T
        (Chia cho Nhiệt độ T để kiểm soát độ phân tán)

Bước 3: Tính exp_values = e^(scaled_values)
        (Hàm mũ để chuyển sang giá trị dương)

Bước 4: Chuẩn hóa → probabilities = exp_values / sum(exp_values)
        (Chia cho tổng để tổng xác suất = 100%)

Bước 5: Hiển thị biểu đồ cột + Rút thăm chọn hành động ngẫu nhiên
```

### 📝 Giải thích từng đoạn code

```python
import streamlit as st
import numpy as np
```
> Nhập thư viện Streamlit (giao diện web) và NumPy (tính toán số học).

```python
q_up    = st.slider("⬆️ Up (Lên)",   -2.0, 5.0, 1.0, 0.1)
q_down  = st.slider("⬇️ Down (Xuống)", -2.0, 5.0, 2.0, 0.1)
q_left  = st.slider("⬅️ Left (Trái)", -2.0, 5.0, 0.5, 0.1)
q_right = st.slider("➡️ Right (Phải)", -2.0, 5.0, 1.5, 0.1)
temp    = st.slider("🌡️ Temperature",  0.1, 5.0, 0.5, 0.1)
```
> Tạo 5 thanh trượt (slider) tương tác. Người dùng kéo để chỉnh **Q-Value thủ công** cho từng hướng và **Nhiệt độ T**.

> ⚠️ **Lưu ý quan trọng:** Q-Value ở đây là nhập tay, không phải do AI tự học ra. Đây là điểm hạn chế của file này.

```python
q_values      = np.array([q_up, q_down, q_left, q_right])
scaled_values = q_values / temp      # Bước 2: Chia cho T
exp_values    = np.exp(scaled_values) # Bước 3: Hàm mũ e^x
probabilities = exp_values / np.sum(exp_values)  # Bước 4: Chuẩn hóa
```
> Đây chính là **công thức Softmax** được triển khai bằng code, tương đương với:
> $$P(a) = \frac{e^{Q_a / T}}{\sum e^{Q_b / T}}$$

```python
st.bar_chart(chart_data)
chosen_action = np.random.choice(actions, p=probabilities)
st.success(f"🎯 Hành động được AI chọn: **{chosen_action}**")
```
> Vẽ biểu đồ cột và **rút thăm ngẫu nhiên** theo phân phối Softmax (xác suất cao hơn → khả năng được chọn cao hơn).

### 🧠 Kiến thức thể hiện được
| Khái niệm | Có hay Không? |
|---|---|
| Công thức Softmax (toán học) | ✅ Có — Trực quan đầy đủ |
| Ảnh hưởng của Nhiệt độ T | ✅ Có — Kéo slider thấy ngay |
| Chọn hành động theo xác suất | ✅ Có — Rút thăm ngẫu nhiên |
| AI tự học (Q-Learning) | ❌ Không — Q-Value nhập tay |
| Môi trường thực tế (Game/GridWorld) | ❌ Không — Không có môi trường |
| Parameterized Policies (θ tự cập nhật) | ❌ Không |

### 📌 Phù hợp để giải thích
> "Nhìn vào đây, khi tôi đặt Q-Down = 2.0 và các giá trị còn lại thấp hơn, hướng Xuống sẽ có xác suất cao nhất. Khi kéo Nhiệt độ T về gần 0, xác suất tập trung gần 100% vào hướng tốt nhất (Khai thác - Exploitation). Khi kéo T lên cao, tất cả hướng đều có xác suất gần bằng nhau (Khám phá - Exploration)."

---

---

## 📄 File 2: `gridworld_demo.py` — Demo Q-Learning với ε-Greedy trong Gridworld

### 🎯 Mục đích
File này demo **quá trình học tập thực tế (Learning)** của một AI trong môi trường mê cung (GridWorld). AI sử dụng thuật toán **Q-Learning** kết hợp **ε-Greedy (Epsilon-Greedy)** để tìm đường. **Chưa dùng Softmax Policy.**

### 🗺️ Mô tả môi trường Gridworld

```
[S] [ ] [ ] [ ] [ ]      S = Start (Xuất phát)
[ ] [💣] [ ] [💣] [ ]    💣 = Bom (Bẫy, phạt -100)
[ ] [ ] [ ] [ ] [ ]      🏆 = Goal (Đích đến, thưởng +100)
[ ] [💣] [ ] [💣] [ ]    Mỗi bước di chuyển thường: phạt -1
[ ] [ ] [ ] [ ] [🏆]     Kích thước: 5x5 = 25 ô trạng thái
```

- **4 Hành động:** Lên (⬆️), Xuống (⬇️), Trái (⬅️), Phải (➡️)
- **Q-Table:** Ma trận 3 chiều `[5, 5, 4]` lưu trữ Q-Value cho mỗi cặp (ô, hành động)

### 🔧 Cách hoạt động chi tiết

#### Bước 1: Khởi tạo Q-Table toàn số 0
```python
q_table = np.zeros((GRID_SIZE, GRID_SIZE, 4))
# q_table[row][col][action] = 0.0 (lúc đầu AI không biết gì cả)
```

#### Bước 2: Lặp qua nhiều Episode (Chặng học)
```python
for _ in range(episodes):      # Lặp 100 lần (100 episodes)
    state = START              # Mỗi episode, robot bắt đầu lại từ ô (0,0)
    while state != GOAL and state not in TRAPS:
        # Chọn hành động bằng ε-Greedy
        if np.random.rand() < 0.1:
            action = np.random.choice(4)          # 10%: Chọn ngẫu nhiên (Khám phá)
        else:
            action = np.argmax(q_table[state])    # 90%: Chọn tốt nhất (Khai thác)
        
        # Di chuyển và nhận phần thưởng
        next_state = get_next_state(state, action)
        reward     = get_reward(next_state)
        
        # Cập nhật Q-Table (công thức Q-Learning)
        q_table[state][action] += 0.1 * (
            reward + 0.9 * max(q_table[next_state]) - q_table[state][action]
        )
        state = next_state
```

#### Công thức Q-Learning được sử dụng:
$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ R + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$

| Ký hiệu | Giá trị trong code | Ý nghĩa |
|---|---|---|
| $\alpha$ (alpha) | `0.1` | Tốc độ học (Learning Rate) |
| $\gamma$ (gamma) | `0.9` | Hệ số chiết khấu (Discount Factor) — coi trọng phần thưởng tương lai |
| $R$ | `+100` / `-100` / `-1` | Phần thưởng nhận được |
| $\max Q(s', a')$ | `np.argmax(q_table[next_state])` | Giá trị tốt nhất có thể đạt được ở bước tiếp theo |

#### Bước 3: Hiển thị Chính sách (Policy) sau khi học
```python
best_a = np.argmax(q_table[r, c])   # Hướng có Q-Value cao nhất tại ô (r, c)
board[r][c] = ACTION_SYMBOLS[best_a] # Hiện mũi tên chỉ hướng tốt nhất
```
> Đây chính là **Chính sách Greedy (Greedy Policy)**: Luôn chọn hành động có Q-Value lớn nhất.

#### Bước 4: Cho robot tự chạy theo chính sách đã học
```python
while state != GOAL and state not in TRAPS:
    action = np.argmax(q_table[state])  # Chọn hành động tốt nhất (Greedy)
    state  = get_next_state(state, action)
```

### 🧠 Kiến thức thể hiện được
| Khái niệm | Có hay Không? |
|---|---|
| Môi trường thực tế (Gridworld) | ✅ Có — Mê cung 5x5 với bom và đích |
| Quá trình học tập (Q-Learning) | ✅ Có — AI tự học qua nhiều Episodes |
| Q-Table tự cập nhật | ✅ Có — Công thức Q-Learning đầy đủ |
| Chiến lược chọn hành động | ✅ ε-Greedy (Epsilon-Greedy) |
| **Softmax Policy** | ❌ Không — Dùng ε-Greedy, không phải Softmax |
| Parameterized Policies | ❌ Không |

### ⚠️ Điểm yếu của ε-Greedy trong file này
Khi robot đang **khám phá ngẫu nhiên (10% cơ hội)**, nó có thể bước thẳng vào ô chứa **bom 💣** mà không cân nhắc gì — vì ε-Greedy không phân biệt hành động "hơi tệ" với hành động "cực kỳ tệ". Đây chính là lý do cần Softmax Policy.

---

---

## 📄 File 3: `softmax_gridworld.py` — Demo Q-Learning với Softmax Policy trong Gridworld

### 🎯 Mục đích
File này là **bộ demo đầy đủ nhất**, kết hợp cả ba yếu tố:
1. **Môi trường thực tế (Gridworld)** — như file 2
2. **Quá trình học Q-Learning** — như file 2
3. **Softmax Policy thay thế ε-Greedy** — điểm khác biệt cốt lõi

Đây là file phù hợp nhất để thuyết trình về **"The Softmax Policy Example"**.

### 🗺️ Mô tả môi trường Gridworld (khác file 2)

```
[S] [ ] [ ] [ ] [ ]      S = Start (Xuất phát)
[ ] [🧱] [💀] [🧱] [ ]  🧱 = Tường (Đi vào = phạt -0.2, bị đẩy lại)
[ ] [ ] [ ] [ ] [ ]      💀 = Bẫy (Phạt -10, kết thúc episode)
[ ] [🧱] [💀] [🧱] [ ]  🏆 = Đích (Thưởng +10, kết thúc episode)
[ ] [ ] [ ] [ ] [🏆]     Mỗi bước thường: phạt nhỏ -0.1
```

| Đối tượng | file 2 (`gridworld_demo.py`) | file 3 (`softmax_gridworld.py`) |
|---|---|---|
| Bom/Bẫy | `-100` điểm | `-10` điểm |
| Đích đến | `+100` điểm | `+10` điểm |
| Tường | Không đi qua được | Đi vào bị phạt `-0.2`, đứng yên |
| Chọn hành động | ε-Greedy | **Softmax Policy** ✅ |

### 🔧 Cách hoạt động chi tiết — Phần khác biệt chính

#### ❌ Cách cũ (ε-Greedy trong file 2):
```python
if np.random.rand() < 0.1:
    action = np.random.choice(4)    # 10% ngẫu nhiên hoàn toàn
else:
    action = np.argmax(q_table[state])  # 90% chọn tốt nhất tuyệt đối
```
> Không có sự linh hoạt. Chỉ có "ngẫu nhiên tuyệt đối" hoặc "tốt nhất tuyệt đối".

#### ✅ Cách mới (Softmax Policy trong file 3):
```python
# Bước 1: Lấy Q-Value hiện tại của ô đang đứng
q_vals_np = np.array(q_vals)

# Bước 2: Trừ giá trị lớn nhất (trick kỹ thuật tránh tràn số)
max_q    = np.max(q_vals_np)
scaled_q = (q_vals_np - max_q) / temp  # Chia cho Nhiệt độ T

# Bước 3: Áp dụng hàm mũ e^x
exp_q = np.exp(scaled_q)

# Bước 4: Chuẩn hóa → Phân phối xác suất
probs = exp_q / np.sum(exp_q)

# Bước 5: Rút thăm theo phân phối Softmax
action = np.random.choice([0, 1, 2, 3], p=probs)
```

> 🎯 **Điểm mấu chốt:** Hành động nào có Q-Value tốt hơn sẽ có **xác suất được chọn cao hơn** — nhưng các hành động kém hơn vẫn có **cơ hội nhỏ** được chọn, không bị triệt tiêu hoàn toàn như Greedy.

#### Minh họa so sánh trực quan:

Giả sử Q-Value hiện tại tại ô đang đứng là:
```
⬆️ Lên:    Q = 3.0
⬇️ Xuống:  Q = 1.0
⬅️ Trái:   Q = 0.5
➡️ Phải:   Q = -5.0  (← hướng có bẫy bom)
```

| Phương pháp | ⬆️ Lên | ⬇️ Xuống | ⬅️ Trái | ➡️ Phải (Bẫy) |
|---|---|---|---|---|
| **ε-Greedy** | 90% | 3.3% | 3.3% | **3.3%** |
| **Softmax (T=0.5)** | 98.2% | 1.2% | 0.6% | **~0.00001%** |
| **Softmax (T=2.0)** | 56% | 24% | 18% | **2%** |

> ε-Greedy **coi hướng Phải (bẫy bom)** ngang bằng hướng Xuống và Trái khi khám phá ngẫu nhiên, trong khi Softmax biết hướng đó rất nguy hiểm (Q âm thấp) và cho nó xác suất gần bằng 0.

### 🌡️ Ý nghĩa Nhiệt độ T (Temperature) trong file này

```python
temp = st.slider("🌡️ Nhiệt độ T (Temperature)", 0.05, 5.0, 0.5, 0.05)
```

| Giá trị T | Hành vi Agent | Giải thích |
|---|---|---|
| `T = 0.05` (rất nhỏ) | Luôn chọn hướng tốt nhất (Greedy) | Xác suất tập trung ~100% vào Q-max |
| `T = 0.5` (vừa phải) | Ưu tiên đường tốt, đôi khi thử đường khác | Cân bằng Exploitation vs Exploration |
| `T = 3.0` (rất lớn) | Đi gần như ngẫu nhiên | Xác suất 4 hướng gần bằng nhau (25%) |

### 🔄 Vòng đời một Episode trong file 3

```
1. Agent bắt đầu tại ô (0,0)
2. Lấy Q-Value của ô hiện tại từ Q-Table
3. Tính Softmax → Phân phối xác suất 4 hướng
4. Rút thăm chọn hành động theo xác suất đó
5. Di chuyển → Nhận phần thưởng R
6. Cập nhật Q-Table bằng công thức Q-Learning
7. Lặp lại từ bước 2 đến khi đến 🏆 hoặc rơi vào 💀
```

### 📊 Heatmap Q-Value (điểm đặc biệt của file 3)

```python
if max_q > 0.05:
    alpha    = min(0.7, max_q / 5.0)
    bg_style = f"background: rgba(46, 213, 115, {alpha:.2f});"  # Xanh lá
elif max_q < -0.05:
    alpha    = min(0.7, abs(max_q) / 5.0)
    bg_style = f"background: rgba(255, 71, 87, {alpha:.2f});"   # Đỏ
```

> Sau khi Train, bản đồ lưới sẽ tự động tô màu:
> - 🟢 **Xanh lá** (Q > 0): Đường dẫn đến thành công — Agent đã học được đây là hướng tốt.
> - 🔴 **Đỏ** (Q < 0): Vùng nguy hiểm — Agent đã học được đây gần bẫy/tệ.
> - ⬛ **Tối** (Q ≈ 0): Chưa khám phá hoặc trung lập.

### 🧠 Kiến thức thể hiện được
| Khái niệm | Có hay Không? |
|---|---|
| Môi trường thực tế (Gridworld) | ✅ Có — Mê cung 5x5 đầy đủ |
| Quá trình học tập (Q-Learning) | ✅ Có — AI tự học qua nhiều Episodes |
| **Softmax Policy chọn hành động** | ✅ Có — Thay thế hoàn toàn ε-Greedy |
| Ảnh hưởng của Nhiệt độ T | ✅ Có — Slider điều chỉnh trực tiếp |
| Heatmap Q-Value trực quan | ✅ Có — Màu sắc ô thay đổi theo learning |
| Bảng phân tích xác suất từng hành động | ✅ Có — Hiển thị Q, e^(Q/T), % realtime |
| Parameterized Policies (θ tự học) | ⚠️ Một phần — Q-Table là dạng bảng, chưa phải Neural Network |

---

---

## 🔁 So sánh tổng thể 3 file

| Tiêu chí | `softmax_demo.py` | `gridworld_demo.py` | `softmax_gridworld.py` |
|---|:---:|:---:|:---:|
| **Công thức Softmax** | ✅ Chi tiết | ❌ Không có | ✅ Đầy đủ |
| **Môi trường Game** | ❌ | ✅ GridWorld | ✅ GridWorld |
| **Q-Learning (tự học)** | ❌ | ✅ | ✅ |
| **Chiến lược chọn HĐ** | Softmax tĩnh | ε-Greedy | **Softmax động** ✅ |
| **Điều chỉnh T trực tiếp** | ✅ | ❌ | ✅ |
| **Heatmap Q-Value** | ❌ | ❌ | ✅ |
| **Độ phức tạp** | 🟢 Đơn giản | 🟡 Trung bình | 🔴 Phức tạp nhất |

---

## 🎓 Kết luận: File nào phù hợp với kiến thức nào?

### Nếu thuyết trình về "The Softmax Policy Example":
> ✅ **Dùng `softmax_demo.py`** để giải thích công thức toán học trước.  
> ✅ **Dùng `softmax_gridworld.py`** để demo thực tế Softmax Policy hoạt động trong môi trường RL.

### Nếu thuyết trình về "Learning Parameterized Policies":
> ✅ **Dùng `softmax_gridworld.py`** — Giải thích rằng Q-Table là một dạng parameterization đơn giản. Trong các hệ thống nâng cao hơn (Policy Gradient, Actor-Critic), phần tham số $\theta$ này được thay bằng trọng số của mạng Neural Network, nhưng hàm Softmax vẫn là cầu nối để chuyển tham số thành phân phối xác suất hành động.

### Nếu muốn thể hiện cả quá trình học Q-Learning cơ bản:
> ✅ **Dùng `gridworld_demo.py`** — Demo trực quan, dễ hiểu, có animation robot chạy và bóng bay khi thành công.

---

## 📖 Tham khảo công thức tổng kết

### Q-Learning Update Rule:
$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ R + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$

### Softmax Policy:
$$\pi(a | s) = P(a | s) = \frac{e^{Q(s, a) / T}}{\sum_{b \in A} e^{Q(s, b) / T}}$$

### Parameterized Softmax Policy (Nâng cao):
$$\pi(a | s, \theta) = \frac{e^{h(s, a, \theta)}}{\sum_{b} e^{h(s, b, \theta)}}$$
> Trong đó $h(s, a, \theta)$ là hàm ưu tiên (preference function) được tham số hóa bởi $\theta$ (có thể là trọng số mạng neural).
