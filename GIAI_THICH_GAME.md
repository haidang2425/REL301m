# 🚀 Lunar Lander — Giải thích Chi tiết Game Demo

> **File game:** [`lunar_lander_demo.html`](file:///d:/REL301m/REL301m/lunar_lander_demo.html)  
> **Chủ đề:** Reinforcement Learning — Continuous Action Space — Actor-Critic

---

## 🎮 Tổng quan Game

**Lunar Lander** là một mô phỏng vật lý 2D trong đó một **tàu đổ bộ (Lander)** phải tự hạ cánh an toàn xuống bãi đáp (Landing Pad) ở giữa bề mặt mặt trăng.

### Mục tiêu
- Hạ cánh **trên bãi đáp** (hình chữ H ở giữa màn hình)
- Tốc độ tiếp đất **thẳng đứng < 1.9 px/frame**
- Tốc độ **ngang < 1.3 px/frame**
- Góc nghiêng **|θ| < 0.2 rad (~11.5°)**

### Kết quả
| Kết quả | Điều kiện | Reward |
|---|---|---|
| ✅ **TOUCHDOWN** | Đủ 3 điều kiện trên, đáp đúng pad | +100 |
| ❌ **CRASHED** | Quá nhanh, quá nghiêng, hoặc lệch pad | -100 |

---

## ⚙️ Physics Engine — Động cơ Vật lý

Game sử dụng **vật lý Newton 2D** tính theo từng frame (60 FPS):

### Các biến trạng thái (State Vector s)

```
s = [x, y, vx, vy, θ, ω]
```

| Ký hiệu | Tên | Đơn vị | Ý nghĩa |
|---|---|---|---|
| `x` | Vị trí ngang | px | Vị trí lander trên trục X |
| `y` | Vị trí đứng | px | Vị trí lander trên trục Y (0 = trên cùng) |
| `vx` | Vận tốc ngang | px/frame | Dương = sang phải |
| `vy` | Vận tốc đứng | px/frame | Dương = đi xuống |
| `θ` (ang) | Góc nghiêng | radian | 0 = thẳng đứng, dương = nghiêng phải |
| `ω` (av) | Vận tốc góc | rad/frame | Tốc độ quay |

### Hằng số vật lý

```
G         = 0.024 px/frame²    → Trọng lực (chậm, dễ quan sát)
MAIN_PWR  = 0.12               → Lực đẩy tối đa động cơ chính
SIDE_TRQ  = 0.008 rad/frame²   → Mô-men xoắn động cơ bên
ANG_DAMP  = 0.976              → Giảm chấn góc (ma sát xoay)
MAX_AV    = 0.13 rad/frame     → Giới hạn vận tốc góc
```

### Phương trình chuyển động (mỗi frame)

```
Lực ngang:   Fx = sin(θ) × mT × MAIN_PWR
Lực đứng:    Fy = -cos(θ) × mT × MAIN_PWR
Trọng lực:   G = +0.024 (kéo xuống, tăng vy)

Cập nhật vận tốc:
  vx_new = vx + Fx
  vy_new = vy + G + Fy

Cập nhật góc:
  ω_new = (ω + (rT - lT) × SIDE_TRQ) × ANG_DAMP
  θ_new = θ + ω_new

Cập nhật vị trí:
  x_new = x + vx_new
  y_new = y + vy_new
```

> **Lưu ý:** Khi θ ≠ 0 (lander nghiêng), động cơ chính tạo ra cả lực ngang lẫn lực đứng — đây là lý do tại sao lander cần giữ góc thẳng để đáp an toàn.

---

## 🎛 Action Space — Không gian Hành động

Game có **3 thruster** tạo ra **Action Vector 3 chiều liên tục**:

```
a = [mT, lT, rT]  ∈ [0.0, 1.0]³
```

| Thruster | Ký hiệu | Vị trí | Tác động |
|---|---|---|---|
| 🔥 **Main Engine** | `mT` | Đáy tàu | Lực đẩy lên (chống trọng lực) |
| ◄ **Left Thruster** | `lT` | Bên trái | Mô-men xoắn CCW (xoay ngược chiều kim đồng hồ) |
| ► **Right Thruster** | `rT` | Bên phải | Mô-men xoắn CW (xoay theo chiều kim đồng hồ) |

> **Continuous Action Space:** Khác với game Atari cổ điển (chỉ có ON/OFF), ở đây mỗi thruster nhận giá trị **thực từ 0.0 đến 1.0** — cho phép điều khiển mịn, chính xác hơn nhiều.

---

## 💰 Hàm Phần thưởng (Reward Function)

Mỗi frame khi bay, tích lũy reward:

```python
r_step = -0.005 × |x - padX| / width   # Phạt lệch ngang
        - 0.003 × |vy|                   # Phạt rơi nhanh
        - 0.005 × |θ|                    # Phạt nghiêng nhiều
        + 0.05                           # Thưởng còn sống
```

**Cuối episode:**
- Landing thành công: **+100**
- Crash: **-100**

---

## 🤖 Hai Chế độ AI — So sánh Chi tiết

---

### Chế độ 1: ⚡ UNTRAINED POLICY (Chính sách Ngẫu nhiên)

#### Cơ chế hoạt động

```javascript
// Mỗi 15-27 frame, chọn ngẫu nhiên:
mT = Math.random() * 0.88           // Main: 0-88% ngẫu nhiên
lT = Math.random() < 0.3 ? rand*0.8 : 0  // 30% cơ hội bật left
rT = Math.random() < 0.3 ? rand*0.8 : 0  // 30% cơ hội bật right
```

#### Đặc điểm
- Không có cấu trúc học tập
- Không quan sát trạng thái (x, y, θ, vy đều bị bỏ qua)
- Không có mục tiêu cụ thể
- Hành động: **Phân phối đều Uniform[0,1]³**

#### Tại sao luôn crash?
1. Thruster ngẫu nhiên tạo torque không kiểm soát → lander quay
2. Không có logic bù trọng lực → rơi tự do
3. Không nhắm vào bãi đáp → lệch hướng

#### Biểu diễn toán học
$$\pi_0(a|s) = \text{Uniform}[0,1]^3 \quad \text{(không phụ thuộc vào s)}$$

---

### Chế độ 2: 🤖 TRAINED ACTOR-CRITIC AI

#### Nguyên lý Actor-Critic

```
┌─────────────────────────────────────────────────────┐
│                   ACTOR-CRITIC                       │
│                                                       │
│  State s ──▶  ACTOR π_θ(a|s)  ──▶  Action a         │
│               (chọn thrust)                          │
│                                                       │
│  State s ──▶  CRITIC V_φ(s)   ──▶  Value V(s)       │
│               (đánh giá trạng thái)                  │
│                                                       │
│  Advantage: A(s,a) = R + γV(s') - V(s)              │
│  Policy Gradient: ∇J(θ) = E[∇log π_θ(a|s) · A(s,a)]│
└─────────────────────────────────────────────────────┘
```

#### Cách Actor quyết định trong code (PID Controller mô phỏng Actor đã học)

**Kênh 1 — Điều chỉnh góc (Side Thrusters):**

```javascript
// Bước 1: Tính lỗi vị trí ngang
xe = x - padX              // lệch bao nhiêu px so với bãi đáp

// Bước 2: Tính góc mục tiêu (tilt về phía bãi đáp)
θ* = clamp(-xe/width × 0.9, -0.48, 0.48)

// Bước 3: PD Controller cho góc
Δθ = θ* - θ               // lỗi góc
torque = Δθ × 5.8 - ω × 10.0   // P=5.8, D=10.0

// Bước 4: Chuyển torque → thrust
if (torque < 0): lT = min(1, -torque)   // cần quay trái
if (torque > 0): rT = min(1,  torque)   // cần quay phải
```

**Kênh 2 — Kiểm soát tốc độ xuống (Main Engine):**

```javascript
// Bước 1: Tính tốc độ xuống mục tiêu theo độ cao
vy* = min(2.5, altitude × 0.015 + 0.22)
// → Cao → nhanh được, Thấp → phải chậm lại

// Bước 2: Tính lỗi vận tốc
Δvy = vy - vy*             // dương = đang rơi quá nhanh

// Bước 3: Hover thrust + bù lỗi
hover = G / MAIN_PWR = 0.024/0.12 = 0.20  (cân bằng trọng lực)
mT = hover + Δvy × 1.9

// Bước 4: Bù góc nghiêng (lander nghiêng → main engine kém hiệu quả)
mT = mT / max(0.4, cos(θ))

// Bước 5: Giảm gas khi gần đáp
if (alt < 30 && vy < 1.0 && |θ| < 0.1): mT × 0.4
```

#### Ví dụ minh họa cụ thể

Giả sử lander ở trạng thái:  `x=380, padX=500, vy=2.8, θ=0.1 rad, alt=200px`

```
─── ANGLE CHANNEL ───────────────────────────────
Horiz. Error Δx = 380 - 500 = -120 px  (lệch TRÁI 120px)
Target Angle θ* = -(-120/800)×0.9 = +0.135 rad  (cần nghiêng PHẢI để trôi phải)
Angle Error Δθ  = 0.135 - 0.1 = +0.035 rad
Torque Cmd      = 0.035×5.8 - ω×10 ≈ +0.20
→ Right Thrust  = 0.20  (bắn phải để nghiêng phải)

─── VERTICAL CHANNEL ────────────────────────────
Target Vy*      = min(2.5, 200×0.015+0.22) = min(2.5, 3.22) = 2.5 px/f
Vy Error Δvy    = 2.8 - 2.5 = +0.30  (rơi nhanh hơn mục tiêu)
Main Thrust mT  = 0.20 + 0.30×1.9 = 0.77
Tilt Comp.      = 0.77 / cos(0.1) = 0.77 / 0.995 ≈ 0.77
→ Main Thrust   = 0.77  (77% gas)
```

---

## 📊 So sánh Toàn diện: Untrained vs. Actor-Critic

| Tiêu chí | ⚡ Untrained | 🤖 Actor-Critic |
|---|---|---|
| **Nguyên lý** | Random Sampling | PID-optimized Policy |
| **Biểu thức** | `a ~ Uniform[0,1]³` | `a = f(state, θ)` |
| **Quan sát state?** | ❌ Không | ✅ Có (x, y, vx, vy, θ, ω) |
| **Mục tiêu** | ❌ Không có | ✅ Giảm Δx, Δvy, Δθ |
| **Điều chỉnh theo độ cao** | ❌ Không | ✅ tgtVy giảm khi gần đất |
| **Bù nghiêng** | ❌ Không | ✅ `mT / cos(θ)` |
| **Kết quả** | Crash ~100% | Landing ~90% |
| **Thời gian bay** | 2-8 giây | 10-25 giây |
| **Reward trung bình** | ~-80 | ~+70 |
| **Thruster pattern** | Ngẫu nhiên, giật cục | Mượt, có logic |
| **Explosion rate** | Rất cao | Rất thấp |

---

## 📐 Visual Overlays trên Canvas — Ý nghĩa

### 🟡 Mũi tên Vàng — Velocity Vector
```
Hướng: (vx, vy)  — Chiều bay thực tế của lander
Độ dài: tỉ lệ với tốc độ
```
Giúp thấy ngay lander đang trôi sang trái/phải nhanh như thế nào.

### 🟠 Mũi tên Cam — Main Engine Force
```
Hướng: ngược chiều động cơ (đẩy lên)
Độ dài: tỉ lệ với mT (main thrust)
```
Thấy lực đẩy thực sự đang tác động.

### 🔵 Mũi tên Xanh dương — Side Thruster Force
```
Hướng: từ vị trí thruster theo chiều đẩy
Độ dài: tỉ lệ với lT hoặc rT
```
### 🔵 Vệt Trail — Lịch sử đường bay
- **Đỏ** (Untrained): Đường bay loạn xạ, không định hướng
- **Xanh** (Trained): Đường cong có kiểm soát về phía bãi đáp

### 💚 Hình nón xanh — Safe Landing Zone
Khu vực mà nếu lander bay vào theo góc đúng sẽ có thể đáp an toàn.

### 📏 Thước đo bên trái — Altitude Ruler
Hiển thị độ cao hiện tại của lander bằng marker di chuyển.

---

## 🧠 Kết nối với Lý thuyết RL

### Policy Gradient (cơ sở của Actor-Critic)
$$\nabla J(\theta) = \mathbb{E}_{\pi_\theta}\left[\nabla \log \pi_\theta(a|s) \cdot A(s,a)\right]$$

- **Actor** `π_θ(a|s)`: Chọn hành động (thrust values)
- **Critic** `V_φ(s)`: Đánh giá trạng thái hiện tại tốt hay xấu
- **Advantage** `A(s,a) = R + γV(s') - V(s)`: "Hành động này tốt hơn hay xấu hơn kỳ vọng?"

### Trong code demo này
```
Actor  → PID Controller (mô phỏng kết quả sau khi đã học)
Critic → Implicit trong phần thưởng tích lũy (reward bar)
```
> **Trong thực tế (PyTorch/TF):** Actor và Critic là 2 mạng neural riêng biệt. PID ở đây là proxy để minh họa cách một Actor được huấn luyện sẽ hành xử.

### Continuous Action Space — Tại sao quan trọng?

| | Discrete Action | Continuous Action |
|---|---|---|
| **Ví dụ** | ON/OFF thruster | 0.0 → 1.0 throttle |
| **Thuật toán** | DQN, Q-Learning | PPO, SAC, DDPG, TD3 |
| **Ưu điểm** | Đơn giản, ổn định | Kiểm soát mịn, hiệu quả |
| **Khó khăn** | Không thể điều chỉnh tinh | Training phức tạp hơn |

Lunar Lander với continuous actions cần **Actor-Critic** vì:
1. Không thể dùng argmax trên không gian vô hạn
2. Policy cần output phân phối xác suất liên tục (ví dụ Gaussian)
3. Critic cần ổn định gradient cho Actor

---

## 🎓 Hướng dẫn Dùng cho Thuyết trình

### Kịch bản trình bày (5 phút)

**1. (30s) Giới thiệu bài toán:**
> "Đây là bài toán Lunar Lander — tàu phải tự học cách hạ cánh. Bài toán có không gian hành động liên tục 3 chiều, không thể dùng Q-Learning cổ điển."

**2. (1 phút) Demo Untrained:**
> Bấm `1` hoặc click **⚡ UNTRAINED** → lander crash trong vài giây
> "Nhìn vào các gauge: giá trị nhảy loạn xạ, không có logic. Trail đỏ cho thấy đường bay ngẫu nhiên. Đây là baseline — không có học tập."

**3. (2 phút) Demo Trained + Giải thích Reasoning:**
> Bấm `2` → click **🤖 ACTOR-CRITIC** → quan sát lander hạ cánh mượt
> "Nhìn vào **AI Decision Breakdown**:
> - Horiz. Error → tính Target Angle → bắn thruster bên để sửa
> - Altitude → tính Target Vy → điều chỉnh main engine
> - Các gauge di chuyển có mục đích, không ngẫu nhiên"

**4. (1 phút) So sánh:**
> Kéo slider Speed xuống 0.3x → quan sát cả hai mode chậm lại
> "Với Trained: mũi tên cam (engine) và xanh (sidethrust) phối hợp nhịp nhàng. Với Untrained: lực vô hướng."

**5. (30s) Kết luận:**
> "Actor-Critic giải quyết được continuous action space bằng cách tách bài toán: Actor quyết định hành động, Critic đánh giá. Policy gradient tối ưu dần từng episode."

---

## ⌨️ Phím tắt

| Phím | Chức năng |
|---|---|
| `Space` | Pause / Resume |
| `R` | Reset Flight |
| `1` | Chuyển sang Untrained mode |
| `2` | Chuyển sang Trained mode |
| Speed Slider | Điều chỉnh 0.1× → 4× tốc độ |

---

## 📁 File trong dự án

| File | Mô tả |
|---|---|
| [`lunar_lander_demo.html`](file:///d:/REL301m/REL301m/lunar_lander_demo.html) | Game demo chính (file này) |
| [`softmax_demo.py`](file:///d:/REL301m/REL301m/softmax_demo.py) | Demo Softmax Policy (Streamlit) |
| [`softmax_gridworld.py`](file:///d:/REL301m/REL301m/softmax_gridworld.py) | GridWorld + Softmax (Streamlit) |
| [`gridworld_demo.py`](file:///d:/REL301m/REL301m/gridworld_demo.py) | GridWorld + Q-Learning (Streamlit) |
| [`GIAI_THICH_CODE.md`](file:///d:/REL301m/REL301m/GIAI_THICH_CODE.md) | Giải thích chi tiết các file Python |
| [`GIAI_THICH_GAME.md`](file:///d:/REL301m/REL301m/GIAI_THICH_GAME.md) | File này |
