# %% [markdown]
# # Từ tín hiệu thu đến quyết định bit
#
# Dữ liệu của Bảng 2 trong báo cáo, Rayleigh 10 dB, seed 7101, frame 0. Chạy từ thư mục gốc của repo với NumPy, SciPy, Matplotlib và Clarabel. Chỉ số symbol bắt đầu từ 0 sau hai pilot.
#
# ## 1. Bộ thu cần tìm gì?
#
# Hai anten phát hai symbol QPSK cùng lúc. Bốn anten thu quan sát tín hiệu y. Dùng kênh A ước lượng từ pilot, ta tìm hai số phức z sao cho Az gần với y. Tách phần thực và phần ảo cho bốn ẩn theo thứ tự Re(z₁), Re(z₂), Im(z₁), Im(z₂).
# %%
from pathlib import Path
import json
import sys

import numpy as np
from numpy.linalg import norm

start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
root = next(p for p in [start, *start.parents] if (p / "results/paper/input_frame.npz").exists())
sys.path.insert(0, str(root / "src"))
folder = root / "results/paper"
meta = json.loads((folder / "input_frame.json").read_text())
with np.load(folder / "input_frame.npz") as frame:
    data = dict(frame)
lam = meta["noise_variance"]
c = 1 / np.sqrt(2)
np.set_printoptions(precision=5, suppress=True)


def observation(symbol, tone):
    index = symbol * data["rx_data"].shape[1] + tone
    channel = data["effective_ls"][tone].astype(complex)
    received = data["rx_data"][symbol, tone].astype(complex)
    return index, channel, received


index, A, y = observation(3, 3)
C = np.block([[A.real, -A.imag], [A.imag, A.real]])
b = np.r_[y.real, y.imag]
Q = C.T @ C + lam * np.eye(4)
p = C.T @ b
print("Ô (3, 3)  ·  symbol dữ liệu 3, tone 3")
print("A có kích thước", A.shape, "và y có", y.size, "phần tử.")
print("Q =\n", Q)
print("Các trị riêng của Q =", np.linalg.eigvalsh(Q))
# %% [markdown]
# ## 2. Vì sao dùng hộp QPSK?
#
# Mỗi tọa độ QPSK nhận một trong hai giá trị ±1/√2. Cho phép mọi giá trị ở giữa tạo thành một hộp lồi. Vì Q = CᵀC + λI với λ dương, hàm chi phí có độ cong dương theo mọi hướng. Kẹp nghiệm LMMSE một lần đưa nó vào hộp và giữ nguyên dấu.
# %%
def cost(u):
    return (norm(b - C @ u)**2 + lam * norm(u)**2) / 2


ridge = np.linalg.solve(Q, p)
clipped = np.clip(ridge, -c, c)
print(f"Giới hạn mỗi tọa độ là ±{c:.5f}")
print("LMMSE       ", ridge)
print("Sau khi kẹp ", clipped)
print(f"Chi phí sau khi kẹp = {cost(clipped):.4f}")
assert np.array_equal(ridge < 0, clipped < 0)
# %% [markdown]
# ## 3. PGD cập nhật cả bốn tọa độ
#
# Bắt đầu ở 0, đi ngược gradient rồi kẹp vào hộp. Sau mỗi lần kẹp, tính lại gradient để các tọa độ có thể điều chỉnh theo nhau. Ta dừng khi độ lớn bước sau chiếu chia cho α(1 + ‖p‖) đạt ngưỡng 10⁻⁵. Ở đây ta giải riêng một ô. Khi chạy cả frame, code chờ mọi ô đạt ngưỡng.
# %%
alpha = 1 / (norm(A, "fro")**2 + lam)
u = np.zeros(4)
history = []
for k in range(3001):
    gradient = Q @ u - p
    candidate = np.clip(u - alpha * gradient, -c, c)
    residual = norm(u - candidate) / (alpha * (1 + norm(p)))
    history.append((k, u[3], cost(u), residual))
    if residual <= 1e-5:
        break
    u = candidate
else:
    raise RuntimeError("PGD chưa hội tụ")

print("Bước    Im(z₂)      Chi phí     Sai số dừng")
for step, imag, value, eta in history:
    if step in (0, 1, 2, 5, 10, k):
        print(f"{step:4}   {imag:+.5f}      {value:.5f}     {eta:.2e}")
print("Nghiệm PGD", u)
assert np.max(np.abs(u)) <= c
assert cost(u) <= cost(clipped)
# %% [markdown]
# ## 4. Một bit được sửa như thế nào?
#
# Ở ô (3, 3), ta theo dõi phần ảo của luồng thứ hai. Một giá trị âm cho bit 1. Để so với bảng trong báo cáo, dùng nghiệm đã chạy theo cả frame. Bây giờ mới lấy bit thật để chấm.
# %%
if "__file__" in globals():
    import matplotlib
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

estimate = data["solution_box_pgd"][index]
truth = int(data["payload_bits"][3, 3, 1, 1])
assert np.array_equal(u < 0, np.r_[estimate.real, estimate.imag] < 0)
print(f"Kẹp một lần  {clipped[3]:+.4f}  → bit {int(clipped[3] < 0)}")
print(f"Box-PGD      {estimate[1].imag:+.4f}  → bit {int(estimate[1].imag < 0)}")
print(f"Bit phát là {truth}.")

steps, components, values, residuals = np.array(history).T
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
axes[0].semilogy(steps, residuals, color="#006d69", lw=2)
axes[0].axhline(1e-5, ls="--", color="#a04317", label="Ngưỡng dừng")
axes[0].set(ylabel="Sai số dừng tương đối", xlabel="Số bước PGD")
axes[1].axhline(0, color="#526273", lw=1)
axes[1].axhline(clipped[3], ls="--", color="#a04317", label="Kẹp một lần")
axes[1].plot(steps, components, color="#006d69", lw=2, label="Box-PGD")
axes[1].set(ylabel="Phần ảo của luồng 2", xlabel="Số bước PGD")
for ax in axes:
    ax.set_xlim(0, k)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
if "__file__" in globals():
    if "--save-plot" in sys.argv:
        fig.savefig(folder / "sign_walkthrough.png", dpi=165)
    plt.close(fig)
else:
    plt.show()
# %% [markdown]
# ## 5. Chi phí robust giảm nhưng bit có thể sai
#
# Xét ô (0, 4). Khi bán kính bất định đủ lớn, nghiệm 0 có chi phí robust nhỏ nhất. Bộ thu đọc bốn thành phần bằng 0 thành bốn bit 0. Ta chấm cả hai nghiệm bằng cùng hàm chi phí và cùng bán kính.
# %%
from commopt_sionna.conic_receiver import solve_box_minimax

idx, channel, received = observation(0, 4)
eps = meta["epsilon95"]
threshold = norm(channel.conj().T @ received) / norm(received)
robust, zero, retries = solve_box_minimax(received[None], channel[None], lam, eps)
assert zero[0] == (eps >= threshold)
print(f"Ngưỡng nghiệm 0 = {threshold:.4f}, bán kính = {eps:.4f}")
for label, z in [("Box-PGD", data["solution_box_pgd"][idx]), ("Robust95", robust[0])]:
    phi = (norm(received - channel @ z) + eps * norm(z))**2 + lam * norm(z)**2
    predicted = np.stack([z.real, z.imag], axis=-1) < 0
    errors = np.count_nonzero(predicted != data["payload_bits"][0, 4])
    print(f"{label:9}  Φ95 = {phi:.4f}   {errors}/4 bit sai")
# %% [markdown]
# ## 6. Từ một frame đến kết quả chính
#
# Mỗi frame có 12 symbol dữ liệu, 16 tone và 4 bit trên mỗi ô. Cột đầu dùng đúng frame vừa xem. Cột sau tổng hợp 200 frame tại Rayleigh 10 dB. Mỗi bộ thu được chấm trên cùng tập bit phát.
# %%
import csv

with (root / "results/final_study/summary.csv").open(newline="") as stream:
    rows = {r["method"]: r for r in csv.DictReader(stream) if r["case"] == meta["case"]}
bits = data["payload_bits"].reshape(-1, 2, 2)
print("Bộ thu       Lỗi / 768     Lỗi / 153.600    BER 200 frame")
for name, label in [("lmmse", "LMMSE"), ("box_pgd", "Box-PGD"),
                    ("robust_1", "Robust95"), ("ml16", "ML16")]:
    z = data["solution_" + name]
    errors = np.count_nonzero((np.stack([z.real, z.imag], axis=-1) < 0) != bits)
    row = rows[name]
    print(f"{label:10} {errors:8} {int(row['bit_errors']):16} {float(row['ber']):15.3%}")
