# %% [markdown]
# # Từ một ô OFDM đến bốn bit
#
# **Câu hỏi.** Khi Box-PGD đổi một bit, làm sao biết đó là hệ quả của hàm mục tiêu hay vì thuật toán chưa hội tụ?
#
# Chạy lần lượt từ trên xuống. Dữ liệu là frame 0, seed 12101, Rayleigh 10 dB trong phụ lục. Mỗi lần giải dùng đúng $A,y$ của ô đã chọn. Chỉ dùng bit thật để chấm kết quả. Mã cần NumPy, SciPy, Matplotlib và Clarabel như trong môi trường project.
#
# ## 1. Từ hai số phức đến bốn ẩn thực
#
# Hệ thu quan sát $y\in\mathbb C^4$. Kênh hiệu dụng ước lượng từ pilot là $A\in\mathbb C^{4\times2}$. Nhân $(A_R+jA_I)(z_R+jz_I)$ rồi tách phần thực và ảo cho ma trận khối bên dưới. Với $u=[\Re z_1,\Re z_2,\Im z_1,\Im z_2]^T$, ta có $\|y-Az\|^2=\|b-Cu\|^2$. Vị trí Python số 2 là phần ảo của luồng 1.
# %%
from pathlib import Path
import sys
import numpy as np
from numpy.linalg import norm, eigvalsh, solve
from scipy.stats import chi2

start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
root = next(p for p in [start, *start.parents] if (p/"results/solution_study/example.npz").is_file())
sys.path.insert(0, str(root/"src"))
with np.load(root/"results/solution_study/example.npz") as frame:
    data = dict(frame)
c, lam = 1/np.sqrt(2), 10**(-10/10)
np.set_printoptions(precision=5, suppress=True)

def problem(symbol, tone):
    i = 16*symbol + tone
    A, y = data["a"][i], data["y"][i]
    C = np.block([[A.real, -A.imag], [A.imag, A.real]])
    b = np.r_[y.real, y.imag]
    return i, C, b, C.T@C + lam*np.eye(4), C.T@b

i, C, b, Q, p = problem(5, 7)
print(f"Ô (5, 7) → chỉ số {i}. C có kích thước {C.shape}, b có {len(b)} phần tử.")
print("Q =\n", Q, "\np =", p)
print("Trị riêng của Q =", eigvalsh(Q))
# %% [markdown]
# ## 2. Tại sao nghiệm tự do chưa đủ?
#
# Khai triển $f(u)=\tfrac12\|b-Cu\|^2+\tfrac\lambda2\|u\|^2$ cho gradient $g=Qu-p$. Do $\lambda>0$, mọi trị riêng của $Q$ đều dương. Nghiệm tự do duy nhất thỏa $Qu=p$. Sau khi kẹp, kiểm tra xem còn hướng khả thi nào làm giảm chi phí hay không.
# %%
def f(x, C, b):
    return (norm(b-C@x)**2 + lam*norm(x)**2)/2

def box(x):
    return np.clip(x, -c, c)

ridge = solve(Q, p)
clipped = box(ridge)
for label, x in [("Ridge", ridge), ("Clipped", clipped)]:
    print(label, x, f" f={f(x,C,b):.6f}  Trong hộp: {bool(np.all(abs(x)<=c))}")
g_clip = Q@clipped-p
print("Gradient sau kẹp =", g_clip)
direction = np.array([0., 0., -1., 0.])
trial = clipped + 0.01*direction
print(f"Đạo hàm theo hướng giảm u₃ = {g_clip@direction:.6f}")
print(f"Giảm riêng u₃ đi 0.01 → f={f(trial,C,b):.6f}")
assert np.all(abs(trial)<=c) and f(trial,C,b) < f(clipped,C,b)
# %% [markdown]
# **Điểm cần chỉ.** Tọa độ thứ ba nằm trong hộp nhưng gradient của nó dương. Giảm nhẹ tọa độ này vẫn khả thi và làm giảm $f$. Chỉ cần một phản ví dụ như vậy là đủ bác bỏ tính tối ưu của nghiệm kẹp ở ô này.
#
# ## 3. Tại sao cần chiếu sau mỗi bước?
#
# Bước gradient có thể vượt cận. Phép chiếu lấy điểm trong hộp gần bước đó nhất theo khoảng cách Euclid. Với $\alpha=1/(\|A\|_F^2+\lambda)$, ta có $\alpha\leq1/\lambda_{\max}(Q)$. Ở đây tính chuẩn Frobenius từ $A$ phức. Ma trận thực $C$ chứa hai bản sao của từng phần nên $\|C\|_F^2=2\|A\|_F^2$.
# %%
alpha = 1/(norm(data["a"][i], "fro")**2 + lam)
m, L = eigvalsh(Q)[[0,-1]]
raw = alpha*p  # u0 = 0, nên gradient đầu tiên bằng -p
print(f"alpha={alpha:.6f}, 1/L={1/L:.6f}, hệ số co tối đa={1-alpha*m:.6f}")
print("Trước chiếu", raw)
print("Sau chiếu  ", box(raw))
assert alpha <= 1/L and np.allclose(norm(C)**2, 2*norm(data["a"][i])**2)
# %% [markdown]
# ## 4. Đến bước nào thì có thể dừng?
#
# Nếu cập nhật sau chiếu trả lại chính điểm hiện tại thì điều kiện tối ưu bậc nhất được thỏa. Vì vậy ta đo độ lớn bước sau chiếu chia cho $\alpha(1+\|p\|)$. Chạy một ô độc lập để dễ theo dõi. Trong thí nghiệm chính, cả batch tiếp tục đến khi ô chậm nhất đạt ngưỡng.
# %%
def pgd(C, b, Q, p, alpha):
    x = np.zeros(4)
    history = []
    for k in range(3001):
        g = Q@x - p
        nxt = box(x-alpha*g)
        eta = norm(nxt-x)/(alpha*(1+norm(p)))
        gap = g@x + c*abs(g).sum()
        history.append((k, x.copy(), f(x,C,b), eta, gap))
        if eta <= 1e-5:
            return history
        x = nxt
    raise RuntimeError("PGD chưa đạt ngưỡng dừng")

history = pgd(C,b,Q,p,alpha)
print(" k    Im(z1)        f        mapping        gap")
for k, x, cost, eta, gap in history:
    if k in (0,1,2,3,5,10,len(history)-1):
        print(f"{k:2}  {x[2]:+9.5f}   {cost:8.6f}    {eta:.2e}    {gap:.2e}")
k, u, cost, eta, G = history[-1]
print("PGD dừng ở", u)
print("KKT độc lập", data["kkt"][i])
assert np.all(np.diff([row[2] for row in history]) <= 1e-12)
# %% [markdown]
# ## 5. Gradient khác 0 ở nghiệm có phải là lỗi?
#
# Ở cận trên chỉ có thể đi theo chiều giảm. Nếu gradient âm, đi theo chiều đó sẽ tăng chi phí. Ở cận dưới thì ngược lại. Chỉ tọa độ trong miền mới yêu cầu gradient bằng 0. Ở ô này, cố định ba tọa độ 1, 2, 4 tại cận trên rồi dùng $g_3=0$ để giải tọa độ còn lại. Sau đó phải kiểm tra dấu gradient tại cả ba cận.
# %%
ref = np.full(4,c)
active = [0,1,3]
ref[2] = (p[2] - Q[2,active]@ref[active])/Q[2,2]
grad = Q@ref-p
print("Nghiệm suy ra từ KKT", ref)
print("Gradient tại nghiệm ", grad)
print("Sai số điểm cố định", norm(ref-box(ref-alpha*grad)))
assert abs(ref[2]) < c and abs(grad[2])<1e-10 and np.all(grad[active]<=0)
assert np.allclose(ref,data["kkt"][i],atol=1e-10,rtol=0)
# %% [markdown]
# ## 6. Chứng minh một quyết định không thể đổi dấu
#
# Trên hộp, giá trị nhỏ nhất của $g^Tv$ là $-c\sum_j|g_j|$. Dùng tiếp tuyến tại $u$ cho chặn $f(u)-f^\star\le G$. Tính lồi mạnh cho $\|u-u^\star\|\le r=\sqrt{2G/m}$. Nếu khoảng $[u_j-r,u_j+r]$ nằm hoàn toàn về một phía của 0 thì dấu đã được chứng nhận. Việc tính $r$ không dùng đáp án KKT hay dữ liệu phát.
# %%
def radius(gap):
    return np.sqrt(2*max(gap,0)/m)

for j in [1,5,8,9,10,k]:
    x = history[j][1]
    r = radius(history[j][4])
    print(f"k={j:2}: Im(z1*) ∈ [{x[2]-r:+.5f}, {x[2]+r:+.5f}]",
          "→ đã xác nhận dấu" if abs(x[2])>r else "→ chưa kết luận")
print(f"Chênh lệch f thực tế={cost-f(ref,C,b):.3e}   Chặn G={G:.3e}")
print(f"Khoảng cách thực tế={norm(u-ref):.3e}   Chặn r={radius(G):.3e}")
assert -1e-12 <= cost-f(ref,C,b) <= G+1e-12 and norm(u-ref) <= radius(G)+1e-12
# %% [markdown]
# ## 7. Nhìn thấy thời điểm dấu được chứng nhận
#
# Trục ngang là số lần cập nhật trên riêng ô (5, 7). Vùng tô là chặn toán học cho tọa độ của nghiệm chính xác. Đó không phải khoảng tin cậy thống kê.
# %%
import matplotlib.pyplot as plt
steps = np.arange(len(history))
imag = np.array([v[1][2] for v in history])
bounds = np.array([radius(v[4]) for v in history])
first = np.flatnonzero(abs(imag)>bounds)[0]
fig, axes = plt.subplots(1,2,figsize=(10.4,3.7),layout="constrained")
a, d = axes
a.semilogy(steps, [v[2]-f(ref,C,b) for v in history], label="Cost error vs. KKT",color="#006d69",lw=2)
a.semilogy(steps, [v[4] for v in history], label="Dual bound G",color="#1d4167",lw=2)
a.set(title="How close is the objective?",xlabel="PGD updates",ylabel="Absolute gap")
a.legend(frameon=False)
d.fill_between(steps, imag-bounds,imag+bounds,color="#cde8e4",label="Certified interval")
d.plot(steps,imag,color="#006d69",label="PGD estimate",lw=2)
d.axhline(0,color="#b23c16",ls="--")
d.axvline(first,color="#1d4167",ls=":")
d.text(first+.25,.092,f"k = {first}",color="#1d4167")
d.set(xlim=(3,k),ylim=(-.22,.14),title="When is the sign certain?",xlabel="PGD updates",ylabel="Im(z₁), zoomed view")
d.legend(frameon=False,fontsize=9,loc="lower right")
for ax in axes:
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.17)
if "__file__" in globals():
    if "--save-plot" in sys.argv:
        fig.savefig(root/"results/paper/sign_walkthrough.png",dpi=165)
    plt.close(fig)
else:
    plt.show()
print(f"Dấu của Im(z1) được chứng nhận lần đầu ở bước {first}. Ô dừng ở bước {k}.")
# %% [markdown]
# ## 8. Nếu giải đúng QP thì bit có đúng không?
#
# Bây giờ mới dùng symbol thật để chấm bit. Chạy lại PGD cho hai ô đổi dấu trong phụ lục. Cùng một quy tắc lấy dấu âm thành bit 1, cùng mức dừng. Giá trị hiển thị có thể khác chữ số cuối của lần chạy theo batch.
# %%
for symbol,tone in [(5,7),(1,8)]:
    idx, M, obs, H, rhs = problem(symbol,tone)
    a_step = 1/(norm(data["a"][idx])**2+lam)
    x = pgd(M,obs,H,rhs,a_step)[-1][1]
    x_clip = box(solve(H,rhs))
    bit = int(data["truth"][idx,2]<0)
    print(f"Ô ({symbol},{tone}), bit phát = {bit}")
    for name,v in [("Clipping",x_clip), ("Box-PGD",x)]:
        guess = int(v[2]<0)
        print(f"  {name:9s} f={f(v,M,obs):.4f}, Im(z1)={v[2]:+.4f}, bit={guess}",
              "→ đúng" if guess==bit else "→ sai")
    assert np.array_equal(x<0,data["kkt"][idx]<0)
# %% [markdown]
# ## 9. Tại sao Robust95 có thể chọn hai symbol bằng 0?
#
# Tại gốc, $0$ thuộc đạo hàm dưới khi $\|A^Hy\|\le\varepsilon\|y\|$. Với $y\ne0$, tỷ số hai chuẩn chính là ngưỡng bán kính. Dùng ô (1, 11) và thay duy nhất bán kính. Ở bán kính lớn, code dùng điều kiện giải tích để trả nghiệm 0. Cả hai phương án đều được chấm lại bằng cùng $\Phi_{95}$.
# %%
from commopt_sionna.conic_receiver import solve_box_minimax

idx, M, obs, H, rhs = problem(1,11)
A, y = data["a"][idx], data["y"][idx]
epsilon95 = np.sqrt(lam*chi2.ppf(.95,16)/4)
threshold = norm(A.conj().T@y)/norm(y)
print(f"Ngưỡng nghiệm 0 = {threshold:.5f}, ε95 = {epsilon95:.5f}")
nom = pgd(M,obs,H,rhs,1/(norm(A)**2+lam))[-1][1]
znom = nom[:2]+1j*nom[2:]
def score(name,z):
    phi = (norm(y-A@z)+epsilon95*norm(z))**2+lam*norm(z)**2
    errors = np.count_nonzero((np.r_[z.real,z.imag]<0)!=(data["truth"][idx]<0))
    print(f"{name:12s} ‖z‖={norm(z):.4f}   Φ95={phi:.4f}   {errors}/4 bit lỗi")

score("Box-PGD",znom)
for scale in [.5,1.]:
    eps = scale*epsilon95
    z,zero,_ = solve_box_minimax(y[None], A[None], lam, eps)
    score(f"{scale:g} × ε95",z[0])
    assert bool(zero[0]) == (eps>=threshold)
assert np.array_equal(z[0],np.zeros(2)) and data["zero"][idx]
# %% [markdown]
# **Kết luận.** KKT kiểm tra nghiệm của bài toán. Chặn đối ngẫu cho biết sai số số học có thể đổi dấu hay không. BER so trực tiếp với bit thật. Ba phép kiểm tra trả lời ba câu hỏi khác nhau. Ba ô này được chọn để minh họa cơ chế. Dùng tập nhiều frame trong paper để đánh giá hiệu quả trung bình.
