"""Composite Loss cho MSLG-CAE: bản cố định (Fixed) và bản cân bằng động (Adaptive).

Nội dung file gồm 2 phần:

    PHẦN A - SV1 (Tuần 5): augment_char_ids() và fixed_composite_loss().
             GIỮ NGUYÊN hành vi, notebook đang gọi trực tiếp 2 hàm này.

    PHẦN B - SV2 (Tuần 5): cơ chế Adaptive Gradient Weighting cho lambda_con,
             lấy cảm hứng từ GradNorm, kèm sanity check độ mở của Gate.

Công thức Phần B (PHẢI trích dẫn khi trình bày ở Chương 3):

    G_rec(t) = ||∇_W L_rec(t)||_F        (chuẩn Frobenius trên tham số Encoder dùng chung W)
    G_con(t) = ||∇_W L_con(t)||_F
    λ̂(t)     = G_rec(t) / (G_con(t) + eps)
    λ(t)     = β·λ(t-1) + (1-β)·λ̂(t)     (EMA làm mượt, β = 0.9 hoặc 0.99)

Nguồn: Chen, Z., Badrinarayanan, V., Lee, C.-Y., & Rabinovich, A. (2018).
       GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep
       Multitask Networks. ICML 2018 (PMLR 80).

Lưu ý: đây là bản *lấy cảm hứng từ* GradNorm, KHÔNG phải GradNorm nguyên bản.
GradNorm gốc coi trọng số loss là tham số học được và tối ưu chúng bằng một hàm
mất mát riêng. Ở đây λ_con chỉ là một tỉ số vô hướng đã detach, không có gradient
chảy ngược vào nó. Phải nói rõ điểm khác biệt này ở Chương 3 để tránh trích dẫn sai.
"""

import torch
import torch.nn.functional as F


# ===========================================================================
# PHẦN A - SV1 (Tuần 5). Không đổi hành vi.
# ===========================================================================

def augment_char_ids(input_ids, probability=0.05, pad_index=0, unk_index=1):
    """Sinh mẫu tăng cường nhẹ x' bằng cách thay ngẫu nhiên một tỉ lệ nhỏ token thành <UNK>.

    Vị trí <PAD> được giữ nguyên để không làm thay đổi độ dài thực của chuỗi.
    """
    mask = (torch.rand(input_ids.shape, device=input_ids.device) < probability) & input_ids.ne(pad_index)
    return input_ids.masked_fill(mask, unk_index)


def fixed_composite_loss(reconstruction, target, z_tilde, z_tilde_prime, gate, lambda_con=0.1, lambda_sparse=1e-3, reconstruction_loss=None):
    """Composite Loss với trọng số CỐ ĐỊNH (bản gốc của SV1).

    Giữ nguyên chữ ký VÀ giữ nguyên đúng 4 khóa trả về (L_rec, L_con, L_sparse,
    L_total) để notebook hiện tại chạy không cần sửa.

    QUAN TRỌNG - vì sao phải lọc bớt khóa: `train_composite_epoch` trong notebook
    cộng dồn bằng vòng lặp

        for name in losses:
            totals[name] += losses[name].item() * len(input_ids)

    nên nếu dict trả về có thêm khóa lạ (lambda_con là float, không có .item())
    thì vòng lặp đó sẽ chết vì KeyError/AttributeError. Muốn xem lambda_con,
    lambda_hat, G_rec, G_con thì gọi thẳng composite_loss() thay vì hàm này.
    """
    losses = composite_loss(reconstruction, target, z_tilde, z_tilde_prime, gate, lambda_con=lambda_con, lambda_sparse=lambda_sparse, reconstruction_loss=reconstruction_loss, mode="fixed")
    return {ten: losses[ten] for ten in ("L_rec", "L_con", "L_sparse", "L_total")}


# ===========================================================================
# PHẦN B - SV2 (Tuần 5): Adaptive Gradient Weighting
# ===========================================================================

def shared_encoder_parameters(model):
    """Trả về danh sách tham số Encoder dùng chung W để tính chuẩn gradient.

    Theo kế hoạch Tuần 5, W là "tham số Encoder dùng chung". Trong MS1DCNNAE,
    khối `model.encoder` nằm trên đường lan truyền của CẢ HAI loss:

        L_rec: x -> embedding -> branches -> encoder -> gate -> decoder -> x̂
        L_con: x -> embedding -> branches -> encoder -> gate -> z_g   (không qua decoder)

    Ghi chú trung thực: `embedding` và `branches` cũng dùng chung, nhưng kế hoạch
    chỉ định rõ "Encoder" nên mặc định lấy đúng `model.encoder`. Muốn dùng tập rộng
    hơn thì truyền thẳng danh sách tham số vào `shared_parameters`, kết quả λ̂ sẽ
    khác - cần ghi rõ đã chọn tập nào khi báo cáo ở Chương 3.
    """
    if not hasattr(model, "encoder"):
        raise AttributeError("Model không có thuộc tính `encoder`; hãy tự truyền `shared_parameters`.")
    parameters = [parameter for parameter in model.encoder.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("Encoder không có tham số nào cần gradient.")
    return parameters


def _frobenius_norm(gradients):
    """Chuẩn Frobenius của toàn bộ gradient, cộng dồn ở float64.

    Vì sao cộng dồn ở float64: các gradient được cộng dồn ở float32 sẽ cho kết quả
    lệch nhẹ giữa CPU và GPU (thứ tự cộng khác nhau, và GPU Ampere trở lên có thể
    dùng TF32). λ̂ là một TỈ SỐ nên sai số đó bị khuếch đại. Ép về float64 chỉ tốn
    thêm một bản sao nhỏ nhưng giúp λ ổn định và so sánh được giữa 2 môi trường.
    """
    total = torch.zeros((), dtype=torch.float64, device=gradients[0].device)
    for gradient in gradients:
        total = total + gradient.detach().double().pow(2).sum()
    return total.sqrt()


def gradient_norm_ratio(L_rec, L_con, shared_parameters, eps=1e-8):
    """Tính G_rec, G_con và λ̂ = G_rec / (G_con + eps).

    Trả về: (lambda_hat, G_rec, G_con) - đều là số thực Python đã tách khỏi đồ thị.

    QUAN TRỌNG: hàm này gọi torch.autograd.grad(..., retain_graph=True) hai lần,
    nên phải gọi TRƯỚC `L_total.backward()`. Đồ thị vẫn được giữ lại nguyên vẹn
    để backward() sau đó chạy bình thường.

    Chi phí (ĐÃ ĐO trên kiến trúc thật của SV1, 879.079 tham số, CPU, batch 64):
        fixed                       1,196 s/bước
        adaptive, update_every=1    1,586 s/bước  (x1,33)
        adaptive, update_every=10   1,248 s/bước  (x1,04)
    Rẻ hơn dự đoán vì autograd chỉ lan truyền ngược tới tham số Encoder chứ không
    đi hết đồ thị. Dùng `update_every` của AdaptiveLambdaCon nếu vẫn muốn giảm tiếp.
    """
    parameters = list(shared_parameters)
    # allow_unused=True: một vài tham số có thể không nằm trên đường của loss này,
    # khi đó autograd trả về None và ta bỏ qua thay vì báo lỗi.
    gradients_rec = torch.autograd.grad(L_rec, parameters, retain_graph=True, allow_unused=True)
    gradients_con = torch.autograd.grad(L_con, parameters, retain_graph=True, allow_unused=True)
    gradients_rec = [gradient for gradient in gradients_rec if gradient is not None]
    gradients_con = [gradient for gradient in gradients_con if gradient is not None]
    if not gradients_rec or not gradients_con:
        raise ValueError("Một trong hai loss không phụ thuộc vào tham số dùng chung nào - kiểm tra lại `shared_parameters`.")
    G_rec = _frobenius_norm(gradients_rec)
    G_con = _frobenius_norm(gradients_con)
    lambda_hat = (G_rec / (G_con + eps)).item()
    return lambda_hat, G_rec.item(), G_con.item()


class AdaptiveLambdaCon:
    """Bộ điều khiển λ_con theo GradNorm, làm mượt bằng EMA.

    Ý tưởng: nếu gradient của L_con nhỏ hơn hẳn gradient của L_rec thì L_con gần
    như bị bỏ quên trong tổng loss. Tỉ số λ̂ = G_rec/G_con kéo hai gradient về cùng
    độ lớn, để không thành phần nào lấn át thành phần kia.

    Tham số:
        beta          Hệ số EMA (0.9 hoặc 0.99 theo kế hoạch). Càng gần 1 càng mượt,
                      nhưng phản ứng càng chậm với thay đổi của gradient.
        lambda_init   Giá trị λ khởi điểm, cũng là giá trị dùng ở bước đầu tiên.
        eps           Chống chia cho 0 trong λ̂.
        lambda_min,   Chặn trên/dưới. BẮT BUỘC phải có: khi latent của x và x' hội tụ
        lambda_max    về gần nhau thì G_con -> 0 và λ̂ -> vô cùng, làm L_total nổ.
                      Đây là rủi ro thật, không phải phòng xa thừa - đo trên dữ liệu
                      thật ở bước 5 đã thấy G_con ~ 0,0014 còn G_rec ~ 0,35, tức
                      λ̂ ~ 246. Xem ghi chú "Lưu ý khi so sánh với Fixed" bên dưới.
        update_every  Chỉ tính lại λ̂ sau mỗi N bước, các bước còn lại dùng lại λ hiện
                      hành. N = 1 đúng công thức nhất nhưng chậm nhất.
    """

    def __init__(self, beta=0.9, lambda_init=1.0, eps=1e-8, lambda_min=1e-4, lambda_max=1e3, update_every=1):
        if not 0.0 <= beta < 1.0:
            raise ValueError("beta phải nằm trong [0, 1).")
        if lambda_min <= 0 or lambda_max <= lambda_min:
            raise ValueError("Cần 0 < lambda_min < lambda_max.")
        if update_every < 1:
            raise ValueError("update_every phải >= 1.")
        self.beta, self.eps = beta, eps
        self.lambda_min, self.lambda_max = lambda_min, lambda_max
        self.update_every = update_every
        self.lambda_value = float(min(max(lambda_init, lambda_min), lambda_max))
        self.step_count = 0
        self.history = []  # mỗi phần tử: dict thông tin một lần cập nhật, để vẽ biểu đồ hội tụ

    # Lưu ý khi so sánh với Fixed (quan sát thực nghiệm, 24 bước trên dữ liệu thật):
    # G_rec lớn hơn G_con khoảng 2 bậc, nên λ̂ ~ 120-250 và EMA đưa λ_con lên ~136 -
    # gấp hơn 1.000 lần giá trị cố định 0,1 mà SV1 đang dùng. Hệ quả quan sát được:
    # L_con giảm mạnh (0,0106 -> 0,0007) nhưng L_rec XẤU ĐI (2,88 -> 3,08).
    # Nghĩa là cân bằng chuẩn gradient KHÔNG đồng nghĩa với cân bằng tốt cho bài toán.
    # Đây là dữ kiện cần đưa vào so sánh Cấu hình 3 vs 4 ở Ablation, không nên coi
    # Adaptive mặc nhiên tốt hơn Fixed.

    def update(self, L_rec, L_con, shared_parameters):
        """Cập nhật λ cho bước hiện tại. Trả về dict thông tin để ghi log/vẽ biểu đồ."""
        recomputed = self.step_count % self.update_every == 0
        if recomputed:
            lambda_hat, G_rec, G_con = gradient_norm_ratio(L_rec, L_con, shared_parameters, self.eps)
            # EMA: giữ phần lớn giá trị cũ, pha thêm một phần giá trị mới.
            smoothed = self.beta * self.lambda_value + (1.0 - self.beta) * lambda_hat
            self.lambda_value = float(min(max(smoothed, self.lambda_min), self.lambda_max))
        else:
            lambda_hat, G_rec, G_con = float("nan"), float("nan"), float("nan")
        self.step_count += 1
        record = {"step": self.step_count, "lambda_con": self.lambda_value, "lambda_hat": lambda_hat, "G_rec": G_rec, "G_con": G_con, "recomputed": recomputed}
        self.history.append(record)
        return record

    def state_dict(self):
        return {"lambda_value": self.lambda_value, "step_count": self.step_count, "beta": self.beta}

    def load_state_dict(self, state):
        self.lambda_value = float(state["lambda_value"])
        self.step_count = int(state["step_count"])


def is_adaptive_unstable(loss_history, window=5, blowup_ratio=5.0, lambda_history=None, lambda_max=None, ty_le_cham_tran=0.9):
    """Phát hiện Adaptive Loss mất ổn định -> nên chuyển sang Fallback (kế hoạch Tuần 6).

    Trả về `(bat_on, ly_do)`: `bat_on` là bool, `ly_do` là chuỗi mô tả (rỗng nếu ổn).
    Trả về cả lý do chứ không chỉ True/False vì kế hoạch yêu cầu ghi lại quyết định
    chuyển Fallback bằng văn bản - có sẵn câu chữ để dán vào log.

    Ba dấu hiệu được kiểm tra, theo thứ tự nghiêm trọng giảm dần:

    1. `L_total` thành NaN hoặc Inf -> hỏng hẳn, phải dừng ngay.
    2. `L_total` tăng đột biến: lớn hơn `blowup_ratio` lần trung bình `window` bước
       liền trước -> dấu hiệu nổ gradient.
    3. `lambda_con` bị ép sát trần `lambda_max` (mặc định: vượt 90% trần). Đây là
       dấu hiệu ÂM THẦM và nguy hiểm nhất: loss vẫn hữu hạn, vẫn giảm, nhìn biểu đồ
       không thấy gì bất thường, nhưng lambda đã chạm trần nghĩa là tỉ số GradNorm
       thô đang đòi một giá trị lớn hơn nhiều so với mức hợp lý.

    Vì sao có dấu hiệu 3: đo trên dữ liệu thật ở Tuần 5, chạy Adaptive KHÔNG chặn biên
    cho `lambda_con` leo tới ~926 trong khi giá trị cố định SV1 dùng là 0,1. Loss không
    hề NaN, không hề nổ - nhưng AUROC tụt từ 0,9175 xuống 0,8898. Nếu chỉ canh NaN và
    blowup thì bỏ lọt hoàn toàn trường hợp này.
    """
    n = len(loss_history)
    if n:
        gan_nhat = float(loss_history[-1])
        if gan_nhat != gan_nhat or gan_nhat in (float("inf"), float("-inf")):
            return True, f"L_total = {gan_nhat} (NaN/Inf) ở bước {n}"
        if n >= window + 1:
            nen = sum(float(v) for v in loss_history[-window - 1:-1]) / window
            if nen > 0 and gan_nhat > nen * blowup_ratio:
                return True, (f"L_total tăng đột biến ở bước {n}: {gan_nhat:.6g} > "
                              f"{blowup_ratio}× trung bình {window} bước trước ({nen:.6g})")
    if lambda_history and lambda_max:
        lam = float(lambda_history[-1])
        if lam >= lambda_max * ty_le_cham_tran:
            return True, (f"lambda_con = {lam:.4g} đã chạm {lam / lambda_max:.0%} trần "
                          f"lambda_max = {lambda_max:.4g} - tỉ số GradNorm thô đang đòi giá trị quá lớn")
    return False, ""


def fallback_loss(reconstruction, target, z_tilde, z_tilde_prime, lambda_con=1.0, reconstruction_loss=None):
    """Fallback Loss cố định theo đúng kế hoạch Tuần 6: `L = L_rec + lambda * L_con`.

    Dùng khi Adaptive Loss mất ổn định (xem `is_adaptive_unstable`) và cần giữ tiến độ.

    Khác `fixed_composite_loss` ở đúng một điểm: **không có** thành phần `L_sparse`.
    Đây là chủ ý, viết theo nguyên văn công thức trong kế hoạch - bỏ bớt một thành phần
    để giảm số thứ có thể hỏng khi đang phải chữa cháy. Đổi lại, Gate mất động lực đóng
    nên PHẢI theo dõi `g` trung bình bằng `GateActivationMonitor`; nếu `g` trôi về ~1
    thì quay lại `fixed_composite_loss` (có `L_sparse`) thay vì ở lại Fallback.

    Trả về dict 3 khóa: L_rec, L_con, L_total.
    """
    L_rec = reconstruction_loss(reconstruction, target) if reconstruction_loss is not None else F.mse_loss(reconstruction, target)
    L_con = F.mse_loss(z_tilde, z_tilde_prime)
    return {"L_rec": L_rec, "L_con": L_con, "L_total": L_rec + lambda_con * L_con}


class GateActivationMonitor:
    """Sanity check BẮT BUỘC theo kế hoạch: theo dõi g trung bình.

    Nếu g hội tụ về ~1 nghĩa là Gate mở hết mọi kênh, tức là nó không còn lọc gì -
    thành phần L_sparse đang quá yếu. Khi đó đề xuất tăng lambda_sparse.

    Quyết định thiết kế (cần nêu khi báo cáo): mặc định monitor chỉ **phát hiện và
    đề xuất**, KHÔNG tự đổi lambda_sparse giữa chừng.
        - Lợi: siêu tham số giữ nguyên trong suốt một lần chạy nên kết quả tái lập
          được và bảo vệ được; nếu sửa giữa chừng thì "lambda_sparse" trong báo cáo
          không còn là một con số duy nhất.
        - Hại: phải chạy lại thủ công khi có cảnh báo.
    Đặt `auto_apply=True` nếu chấp nhận đánh đổi đó, nhưng khi ấy phải ghi lại
    toàn bộ lịch sử thay đổi vào báo cáo.

    Ngưỡng mặc định 0.95 là giá trị khởi điểm có cơ sở (sigmoid đã bão hòa), không
    phải hằng số tuyệt đối - có thể chỉnh theo quan sát thực nghiệm.
    """

    def __init__(self, nguong_mo=0.95, kien_nhan=3, he_so_tang=10.0, auto_apply=False):
        if not 0.0 < nguong_mo < 1.0:
            raise ValueError("nguong_mo phải nằm trong (0, 1).")
        if kien_nhan < 1:
            raise ValueError("kien_nhan phải >= 1.")
        if he_so_tang <= 1.0:
            raise ValueError("he_so_tang phải > 1 thì mới có tác dụng siết Gate.")
        self.nguong_mo, self.kien_nhan = nguong_mo, kien_nhan
        self.he_so_tang, self.auto_apply = he_so_tang, auto_apply
        self.so_lan_lien_tiep = 0
        self.history = []

    def update(self, g_mean, lambda_sparse):
        """Nạp g trung bình của một epoch. Trả về dict gồm cảnh báo và đề xuất."""
        g_mean = float(g_mean)
        self.so_lan_lien_tiep = self.so_lan_lien_tiep + 1 if g_mean >= self.nguong_mo else 0
        canh_bao = self.so_lan_lien_tiep >= self.kien_nhan
        lambda_de_xuat = lambda_sparse * self.he_so_tang if canh_bao else lambda_sparse
        lambda_ap_dung = lambda_de_xuat if (canh_bao and self.auto_apply) else lambda_sparse
        if canh_bao:
            self.so_lan_lien_tiep = 0  # đã báo rồi thì đếm lại, tránh báo liên tục mỗi epoch
        record = {"g_mean": g_mean, "canh_bao": canh_bao, "lambda_sparse_hien_tai": lambda_sparse, "lambda_sparse_de_xuat": lambda_de_xuat, "lambda_sparse_ap_dung": lambda_ap_dung,
                  "thong_diep": f"Gate mở hết (g_mean={g_mean:.4f} >= {self.nguong_mo}) trong {self.kien_nhan} lần liên tiếp -> nên tăng lambda_sparse lên {lambda_de_xuat:.2e}" if canh_bao else ""}
        self.history.append(record)
        return record


def composite_loss(reconstruction, target, z_tilde, z_tilde_prime, gate, lambda_con=0.1, lambda_sparse=1e-3, reconstruction_loss=None, mode="fixed", controller=None, shared_parameters=None):
    """Composite Loss với CỜ BẬT/TẮT giữa trọng số cố định và cân bằng động.

        L_total = L_rec + λ_con · L_con + λ_sparse · L_sparse

    mode="fixed"    : dùng đúng `lambda_con` được truyền vào (hành vi của SV1).
    mode="adaptive" : lấy λ_con từ `controller` (AdaptiveLambdaCon) dựa trên tỉ số
                      chuẩn gradient; cần truyền thêm `shared_parameters`.

    Giá trị trả về là dict có các khóa L_rec, L_con, L_sparse, L_total (tensor) và
    lambda_con, lambda_sparse (số thực) - chỉ THÊM khóa so với bản của SV1, không
    bỏ khóa nào, nên code cũ duyệt `for name in losses` vẫn chạy.
    """
    if mode not in ("fixed", "adaptive"):
        raise ValueError('mode phải là "fixed" hoặc "adaptive".')

    L_rec = reconstruction_loss(reconstruction, target) if reconstruction_loss is not None else F.mse_loss(reconstruction, target)
    L_con = F.mse_loss(z_tilde, z_tilde_prime)
    L_sparse = gate.abs().mean()

    thong_tin_lambda = None
    if mode == "adaptive":
        if controller is None or shared_parameters is None:
            raise ValueError('mode="adaptive" cần cả `controller` và `shared_parameters`.')
        thong_tin_lambda = controller.update(L_rec, L_con, shared_parameters)
        lambda_con = thong_tin_lambda["lambda_con"]

    # lambda_con là số thực Python (đã detach) nên không có gradient chảy ngược vào
    # trọng số này - khác với GradNorm gốc, xem ghi chú đầu file.
    losses = {"L_rec": L_rec, "L_con": L_con, "L_sparse": L_sparse}
    losses["L_total"] = L_rec + lambda_con * L_con + lambda_sparse * L_sparse
    losses["lambda_con"] = float(lambda_con)
    losses["lambda_sparse"] = float(lambda_sparse)
    if thong_tin_lambda is not None:
        losses["lambda_hat"] = thong_tin_lambda["lambda_hat"]
        losses["G_rec"] = thong_tin_lambda["G_rec"]
        losses["G_con"] = thong_tin_lambda["G_con"]
    return losses


def train_composite_epoch(model, loader, optimizer, device, lambda_con, lambda_sparse, mode="fixed", controller=None, gate_monitor=None):
    """Một epoch huấn luyện với Composite Loss - hỗ trợ cả Fixed lẫn Adaptive.

    Với mode="fixed" hàm này lặp lại đúng logic `train_composite_epoch` trong
    notebook của SV1 (denoising theo `model.denoising_probability`, target là ID
    nguyên khi model có `reconstruction_loss`, ngược lại là one-hot).

    Trả về dict trung bình theo mẫu: L_total, L_rec, L_con, L_sparse, g_mean,
    kèm lambda_con (giá trị cuối epoch) để tiện vẽ biểu đồ hội tụ.
    """
    model.train()
    totals = {name: 0.0 for name in ("L_total", "L_rec", "L_con", "L_sparse", "g_mean")}
    for input_ids, _ in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        input_ids_prime = augment_char_ids(input_ids, probability=0.05)
        target = input_ids if getattr(model, "reconstruction_loss", None) is not None else F.one_hot(input_ids, num_classes=model.vocab_size).permute(0, 2, 1).float()
        optimizer.zero_grad()
        # Chỉ bản MSLG được cấu hình denoising mới che thêm input; target vẫn là chuỗi sạch.
        train_ids = augment_char_ids(input_ids, probability=model.denoising_probability) if getattr(model, "denoising_probability", 0.0) else input_ids
        reconstruction, z_tilde, g = model(train_ids, return_latent=True)
        z_tilde_prime, _ = model.encode(input_ids_prime)
        losses = composite_loss(reconstruction, target, z_tilde, z_tilde_prime, g, lambda_con, lambda_sparse, getattr(model, "reconstruction_loss", None),
                                mode=mode, controller=controller, shared_parameters=shared_encoder_parameters(model) if mode == "adaptive" else None)
        losses["L_total"].backward()
        optimizer.step()
        for name in totals:
            if name != "g_mean":
                totals[name] += losses[name].item() * len(input_ids)
        totals["g_mean"] += g.mean().item() * len(input_ids)
    ket_qua = {name: value / len(loader.dataset) for name, value in totals.items()}
    ket_qua["lambda_con"] = controller.lambda_value if mode == "adaptive" else float(lambda_con)
    if gate_monitor is not None:
        ket_qua["gate_check"] = gate_monitor.update(ket_qua["g_mean"], lambda_sparse)
    return ket_qua
