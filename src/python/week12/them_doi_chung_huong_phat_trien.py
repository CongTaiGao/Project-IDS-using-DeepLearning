"""Bổ sung lần 2 cho báo cáo giữa kỳ (docs/report/Baocao_SV2_bo_sung.docx) — SV2, Tuần 12.

Thêm:
  - Tóm tắt, Abstract: thay câu "các thí nghiệm … được thiết kế để …" bằng 1 câu kết quả chính (giữ mỗi phần 1 trang).
  - 2.5: một đoạn mô tả ba phương pháp đối chứng học một lớp (Deep SVDD [24], MemAE [6], NeuTraL AD [25]).
  - 3.6.4 (mới): lý do chọn, kết quả kiểm tra tái lập, cách chuyển sang chuỗi ký tự.
  - 4.2.3 (mới): chỗ chờ kết quả chạy GPU (tô vàng để dễ thấy và thay).
  - 4.4.5: nói rõ "nhanh hơn" chỉ đúng khi chấm theo lô 256; độ trễ lô 1 chưa đo trong lượt này.
  - 5.3 Hướng phát triển (mới).
  - Mục lục (3.6.4, 4.2.3, 5.3), tài liệu tham khảo [24], [25], chữ viết tắt SVDD, MemAE, NeuTraL AD.
Mọi con số đọc từ file kết quả trong repo. Định dạng nhân bản từ đoạn/tiêu đề có sẵn ở đúng chỗ chèn.
Chạy lại nhiều lần không thêm trùng. bo_sung_bao_cao_giua_ky.py gọi lại script này khi dựng từ đầu.

Cách chạy (từ thư mục gốc repo):  python src/python/week12/them_doi_chung_huong_phat_trien.py
"""

import copy
import json
import os
import re
import sys

import docx
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
F = os.path.join(ROOT, "docs", "report", "Baocao_SV2_bo_sung.docx")
KQ = os.path.join(HERE, "ket_qua")


def so(v, n=4):
    return f"{v:.{n}f}".replace(".", ",")


def doc(t):
    return json.load(open(os.path.join(KQ, t), encoding="utf-8"))


def _tim(d, bat_dau, kieu=None, chua=False):
    for p in d.paragraphs:
        ok = (bat_dau in p.text) if chua else p.text.startswith(bat_dau)
        if ok and (kieu is None or p.style.name == kieu):
            return p
    raise SystemExit(f"Không thấy đoạn: {bat_dau!r} ({kieu})")


def _co(d, bat_dau, kieu=None):
    return any(p.text.startswith(bat_dau) and (kieu is None or p.style.name == kieu) for p in d.paragraphs)


def _dat_chu(el, chu):
    runs = [r for r in el.iter(qn("w:r")) if r.find(qn("w:t")) is not None]
    t = runs[0].find(qn("w:t"))
    t.text = chu
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    for x in [x for x in runs[0] if x.tag == qn("w:t") and x is not t]:
        runs[0].remove(x)
    for r in runs[1:]:
        for x in r.findall(qn("w:t")):
            r.remove(x)


def _bm_moi(d, dem=[0]):
    ids = [int(b.get(qn("w:id"))) for b in d.element.body.iter(qn("w:bookmarkStart"))]
    dem[0] = max(ids + [dem[0]]) + 1
    return dem[0], f"sv2_bo_sung2_{dem[0]}"


def _nhan_ban(d, mau, chu, giu_bookmark):
    el = copy.deepcopy(mau)
    for a in (qn("w14:paraId"), qn("w14:textId")):
        if a in el.attrib:
            del el.attrib[a]
    _dat_chu(el, chu)
    ten = None
    for b in el.findall(qn("w:bookmarkStart")):
        e = el.find(qn("w:bookmarkEnd"))
        if giu_bookmark:
            i, ten = _bm_moi(d)
            b.set(qn("w:id"), str(i)); b.set(qn("w:name"), ten)
            if e is not None:
                e.set(qn("w:id"), str(i))
        else:
            el.remove(b)
            if e is not None:
                el.remove(e)
    return el, ten


def _sau(neo, el):
    neo.addnext(el)
    return el


def _muc_luc(d, sau_muc, mau_muc, chu, ten_bm):
    """Chèn dòng mục lục sau dòng có tiêu đề sau_muc, nhân bản dòng mau_muc."""
    dong = [p for p in d.paragraphs if p.style.name == "Normal" and p.text.startswith(sau_muc)
            and any("PAGEREF" in (i.text or "") for i in p._p.iter(qn("w:instrText")))]
    mau = [p for p in d.paragraphs if p.style.name == "Normal" and p.text.startswith(mau_muc)
           and any("PAGEREF" in (i.text or "") for i in p._p.iter(qn("w:instrText")))]
    el = copy.deepcopy(mau[0]._p)
    for a in (qn("w14:paraId"), qn("w14:textId")):
        if a in el.attrib:
            del el.attrib[a]
    _dat_chu(el, chu)
    for it in el.iter(qn("w:instrText")):
        it.text = re.sub(r"PAGEREF \S+", f"PAGEREF {ten_bm}", it.text)
    dong[0]._p.addnext(el)


def _them_cuoi_doan(d, bat_dau, cau, dau_hieu):
    p = _tim(d, bat_dau)
    if dau_hieu in p.text:
        return False
    runs = [r for r in p.runs if r.text]
    runs[-1].text = runs[-1].text + cau
    return True


def ap_dung(d):
    da = []
    RQ = doc("bang_rq1.json")
    B, K = RQ["bang"]["Test"], RQ["kiem_dinh_test"]
    AB = doc("kiem_dinh_ablation.json")["cap"]
    TS = doc("tai_lap_deep_svdd_mnist.json")["luot"]
    TN = doc("tai_lap_neutral_ad.json")["bo_du_lieu"]
    m = B["MSLG-CAE"]
    h2 = AB["Có Gate: thêm L_con và L_sparse (H2)"]
    ds = {(r["cau_hinh"]["normal_class"], r["cau_hinh"]["seed"], r["cau_hinh"]["ae_weight_decay"]): r["auc_deep_svdd"] for r in TS}
    lop2 = [ds[(2, s, 0.0005)] for s in (1, 2, 3)]
    tb2 = sum(lop2) / 3
    sd2 = (sum((x - tb2) ** 2 for x in lop2) / 2) ** 0.5

    # ---------------- Tóm tắt, Abstract: thay câu "được thiết kế để…" bằng 1 câu kết quả (giữ mỗi phần trong 1 trang)
    cau_vn = ("Trên năm lần chia, MSLG-CAE đạt Recall {}, F1 {} và AUROC {} trên tập kiểm thử, vượt CNN-AE, LOF và "
              "One-Class SVM về AUROC, tương đương Isolation Forest và thấp hơn LSTM-AE; tổ hợp mất mát nhất quán và điều "
              "chuẩn cổng đóng góp nhiều nhất (Recall +{}).").format(so(m["Recall"]["mean"]), so(m["F1"]["mean"]),
                                                                    so(m["AUROC"]["mean"]), so(h2["Recall"]["chenh"]))
    cau_en = ("Over five splits, MSLG-CAE reaches a test Recall of {}, F1 of {} and AUROC of {}, exceeding CNN-AE, LOF and "
              "One-Class SVM in AUROC, comparable to Isolation Forest and below LSTM-AE; the consistency loss combined with "
              "gate regularization contributes the largest gain (Recall +{}).").format(
        f"{m['Recall']['mean']:.4f}", f"{m['F1']['mean']:.4f}", f"{m['AUROC']['mean']:.4f}", f"{h2['Recall']['chenh']:.4f}")
    for dau, cat_tai, cau, ten in (
            ("Quy trình thực nghiệm sử dụng riêng mẫu thường",
             ("Các thí nghiệm loại bỏ thành phần, phân tích điểm bất thường", "Trên năm lần chia, MSLG-CAE"), cau_vn, "Tóm tắt"),
            ("Only benign training samples are used",
             ("Ablation experiments, anomaly-score analysis", "Over five splits, MSLG-CAE"), cau_en, "Abstract")):
        p = _tim(d, dau)
        if p.text.endswith(cau):
            continue
        vt = min(k for k in (p.text.find(c) for c in cat_tai) if k >= 0)
        runs = [r for r in p.runs if r.text]
        runs[0].text = p.text[:vt] + cau
        for r in runs[1:]:
            r.text = ""
        da.append(ten)

    # ---------------- 2.5: một đoạn về ba phương pháp đối chứng
    if not any("Deep SVDD [24]" in p.text for p in d.paragraphs):
        neo = _tim(d, "Trong đề tài, các phương pháp học máy sử dụng đặc trưng")
        el, _ = _nhan_ban(d, neo._p, (
            "Ngoài các mô hình trên, đề tài bổ sung ba phương pháp phát hiện bất thường học sâu một lớp có mã nguồn chính "
            "thức làm đối chứng. Deep SVDD [24] huấn luyện mạng ánh xạ mẫu thường vào gần một tâm cố định trong không gian "
            "biểu diễn và dùng khoảng cách tới tâm làm điểm bất thường; mạng không dùng hệ số chệch để tránh nghiệm suy biến. "
            "MemAE [6] đặt một bộ nhớ các mẫu thường giữa bộ mã hóa và bộ giải mã, buộc biểu diễn ẩn được tái tạo từ tổ hợp "
            "thưa của các phần tử nhớ, nhằm hạn chế việc tái tạo tốt cả mẫu bất thường. NeuTraL AD [25] học đồng thời một "
            "tập phép biến đổi và một bộ mã hóa sao cho mỗi phiên bản biến đổi vừa gần mẫu gốc vừa phân biệt được với các "
            "phiên bản khác theo một hàm mất mát tương phản xác định; giá trị mất mát này đồng thời là điểm bất thường. Ba "
            "phương pháp ra đời trong giai đoạn 2018–2021 và được dùng như các phương pháp đối chứng tiêu biểu, không phải "
            "trạng thái tốt nhất hiện nay."), False)
        _sau(neo._p, el); da.append("2.5")

    # ---------------- 3.6.4
    if not _co(d, "3.6.4", "Heading 3"):
        neo = _tim(d, "Với mạng học sâu, báo cáo ghi số tham số học được")
        tieu_de, bm = _nhan_ban(d, _tim(d, "3.6.3 Tổng hợp kết quả và chi phí", "Heading 3")._p,
                                "3.6.4 Các phương pháp đối chứng học một lớp", True)
        x = _sau(neo._p, tieu_de)
        for chu in (
            "Các nghiên cứu phát hiện yêu cầu web bất thường mà nhóm đã khảo sát, trong đó có [5] và [20], không công bố mã "
            "nguồn, nên không thể tái lập chính xác các phương pháp này. Vì vậy, phần đối chứng bổ sung sử dụng ba phương pháp "
            "ở mục 2.5 có mã nguồn chính thức của tác giả. Trước khi áp dụng cho SR-BH 2020, mã nguồn của mỗi phương pháp được "
            "chạy lại trên dữ liệu của bài gốc, không sửa mã, để kiểm tra khả năng tái lập.",
            "Với Deep SVDD, AUC trên MNIST đạt {} và {} khi lớp 0 và lớp 6 là lớp thường (bài gốc: 98,0 ± 0,7 và 98,3 ± 0,5); "
            "với lớp 2, AUC qua ba lần chạy là {} ± {} (bài gốc: 91,7 ± 0,8), thấp hơn do kết quả dao động mạnh theo giá trị "
            "khởi tạo. Với NeuTraL AD, AUC trung bình trên NATOPS và Racket Sports đạt {} và {} (bài gốc: 94,5 ± 0,8 và "
            "86,5 ± 0,6). Mã nguồn chính thức của MemAE chỉ hỗ trợ dữ liệu video nên không tái lập được trên dữ liệu của bài; "
            "mô-đun bộ nhớ và hàm mất mát entropy được sử dụng nguyên văn."
            .format(so(ds[(0, 1, 0.0005)], 2), so(ds[(6, 1, 0.0005)], 2), so(tb2, 2), so(sd2, 2),
                    so(TN["NATOPS"]["auc_trung_binh"], 2), so(TN["RS"]["auc_trung_binh"], 2)),
            "Khi chuyển sang chuỗi ký tự, hàm mất mát, cách huấn luyện và cách chấm điểm của từng phương pháp được giữ nguyên; "
            "chỉ đầu vào và khung mạng thay đổi. Deep SVDD và MemAE dùng khung tích chập của CNN-AE, gồm lớp nhúng 32 chiều và "
            "một nhánh có độ rộng nhân 17; Deep SVDD bỏ toàn bộ hệ số chệch theo yêu cầu của phương pháp. NeuTraL AD nhận chuỗi "
            "ký tự dạng mã hóa một-nóng và dùng nguyên cấu hình mà bài gốc áp dụng cho bộ dữ liệu có độ dài chuỗi gần nhất. "
            "Với MemAE, ngưỡng co thưa mặc định của mã nguồn làm toàn bộ trọng số truy xuất bộ nhớ bằng không ngay khi khởi tạo, "
            "nên ngưỡng 1/N theo gợi ý của bài gốc được sử dụng. Cả ba phương pháp dùng cùng các lần chia, giới hạn 30 vòng, "
            "tiêu chí lưu trạng thái trên mẫu thường và quy tắc chọn ngưỡng ở mục 3.5.2."):
            el, _ = _nhan_ban(d, neo._p, chu, False)
            x = _sau(x, el)
        _muc_luc(d, "3.6.3 Tổng hợp kết quả và chi phí", "3.6.3 Tổng hợp kết quả và chi phí",
                 "3.6.4 Các phương pháp đối chứng học một lớp", bm)
        da.append("3.6.4")

    # ---------------- 4.2.3 chỗ chờ kết quả GPU
    if not _co(d, "4.2.3", "Heading 3"):
        neo = _tim(d, "Các kết quả trên phản ánh toàn bộ quy trình đã cấu hình")
        tieu_de, bm = _nhan_ban(d, _tim(d, "4.2.2 Báo nhầm và bỏ sót", "Heading 3")._p,
                                "4.2.3 So sánh với các phương pháp đối chứng học một lớp", True)
        x = _sau(neo._p, tieu_de)
        el, _ = _nhan_ban(d, neo._p, (
            "[CHỜ KẾT QUẢ — thay đoạn này khi có số liệu] Deep SVDD, MemAE và NeuTraL AD (mục 3.6.4) đang được chạy trên GPU "
            "theo đúng quy trình ở mục 4.1, trên năm lần chia. Mục này sẽ trình bày kết quả trên tập xác thực và tập kiểm thử, "
            "kiểm định ghép cặp với MSLG-CAE và chi phí tính toán của ba phương pháp."), False)
        _sau(x, el)
        for r in Paragraph(el, d).runs:
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        _muc_luc(d, "4.2.2 Báo nhầm và bỏ sót", "4.2.2 Báo nhầm và bỏ sót",
                 "4.2.3 So sánh với các phương pháp đối chứng học một lớp", bm)
        da.append("4.2.3")

    # ---------------- 4.4.5: điều kiện của "nhanh hơn"
    p = _tim(d, "MSLG-CAE có số tham số gấp khoảng")
    if "nhưng chấm điểm nhanh hơn" in p.text:
        runs = [r for r in p.runs if r.text]
        toan = p.text.replace("nhưng chấm điểm nhanh hơn", "nhưng khi chấm theo lô 256 thì nhanh hơn")
        toan += (" Độ trễ khi chấm từng yêu cầu đơn lẻ (lô 1) chưa được đo trong lượt chạy này, nên chưa thể kết luận cho "
                 "tình huống đó.")
        runs[0].text = toan
        for r in runs[1:]:
            r.text = ""
        da.append("4.4.5")

    # ---------------- 5.3 Hướng phát triển
    if not _co(d, "5.3", "Heading 2"):
        neo = _tim(d, "Ở các mức báo nhầm chặt hơn (mục 4.4.2)")
        tieu_de, bm = _nhan_ban(d, _tim(d, "5.2 Hạn chế", "Heading 2")._p, "5.3 Hướng phát triển", True)
        x = _sau(neo._p, tieu_de)
        for chu in (
            "Thứ nhất, cần hoàn thiện phép so sánh với ba phương pháp đối chứng học một lớp (mục 3.6.4) trên đủ năm lần chia, "
            "đồng thời chạy thí nghiệm loại bỏ thành phần trên năm lần chia thay vì ba để kiểm định có đủ độ nhạy: với ba lần "
            "chia, mức tăng do tổ hợp mất mát chưa đạt ý nghĩa sau hiệu chỉnh Holm (mục 4.4.1). Thiết kế loại bỏ cũng cần thêm "
            "cấu hình tách riêng L_con với L_sparse và cấu hình giữ mất mát nhất quán nhưng bỏ cổng.",
            "Thứ hai, cần xử lý đặc điểm nhãn của lớp thường (mục 4.4.4): huấn luyện lại với tập mẫu thường đã loại các yêu "
            "cầu chứa chuỗi tấn công, rồi đánh giá theo cả nhãn gốc và nhãn đã rà soát, để tách khả năng phát hiện khỏi khả "
            "năng tái hiện nhãn của bộ dữ liệu.",
            "Thứ ba, có thể cải thiện biểu diễn đầu vào và cách kết hợp mô hình. Khuôn mẫu bỏ sót phổ biến nhất của MSLG-CAE "
            "là Path Traversal được mã hóa URL (mục 4.4.3), gợi ý bước giải mã URL trước khi mã hóa ký tự. MSLG-CAE và LSTM-AE "
            "bỏ sót những mẫu khác nhau, nên kết hợp điểm của hai mô hình là hướng có cơ sở. Mở rộng đầu vào sang các trường "
            "tiêu đề và phần thân là cần thiết với các tấn công không nằm trong dòng yêu cầu.",
            "Thứ tư, cần một tiêu chí dừng huấn luyện không dùng nhãn tấn công nhưng phản ánh tốt hơn khả năng phát hiện. Trong "
            "thực nghiệm, MSLG-CAE chọn trạng thái ở vòng cuối cùng của giới hạn 30 vòng ở cả năm lần chia, nghĩa là cơ chế "
            "dừng sớm chưa lần nào được kích hoạt; khi huấn luyện lâu hơn, mất mát trên mẫu thường tiếp tục giảm trong khi khả "
            "năng phân biệt không tăng tương ứng.",
            "Cuối cùng, trước khi xem xét triển khai, cần đánh giá ở các mức báo nhầm thấp hơn (mục 4.4.2), đo độ trễ khi chấm "
            "từng yêu cầu đơn lẻ và đóng gói quy trình suy luận thành công cụ có thể chạy trên lưu lượng mới."):
            el, _ = _nhan_ban(d, neo._p, chu, False)
            x = _sau(x, el)
        _muc_luc(d, "5.2 Hạn chế", "5.2 Hạn chế", "5.3 Hướng phát triển", bm)
        da.append("5.3")

    # ---------------- tài liệu tham khảo [24], [25]
    if not any(p.text.startswith("[24]") for p in d.paragraphs):
        mau = _tim(d, "[23]")
        x = mau._p
        for chu in (
            "[24]\tRuff, L., Vandermeulen, R., Goernitz, N., Deecke, L., Siddiqui, S. A., Binder, A., Müller, E., và Kloft, M. "
            "(2018). Deep one-class classification. Proceedings of the 35th International Conference on Machine Learning, PMLR "
            "80, 4393–4402. https://proceedings.mlr.press/v80/ruff18a.html",
            "[25]\tQiu, C., Pfrommer, T., Kloft, M., Mandt, S., và Rudolph, M. (2021). Neural transformation learning for deep "
            "anomaly detection beyond images. Proceedings of the 38th International Conference on Machine Learning, PMLR 139, "
            "8703–8714. https://proceedings.mlr.press/v139/qiu21a.html"):
            el, _ = _nhan_ban(d, mau._p, chu, False)
            x = _sau(x, el)
        da.append("TLTK [24], [25]")

    # ---------------- chữ viết tắt
    bang_vt = [t for t in d.tables if t.rows[0].cells[0].text.strip() == "AE"][0]
    for vt, nghia in (("MemAE", "Memory-augmented Autoencoder"),
                      ("NeuTraL AD", "Neural Transformation Learning for Anomaly Detection"),
                      ("SVDD", "Support Vector Data Description")):
        if vt in {r.cells[0].text.strip() for r in bang_vt.rows}:
            continue
        hang = list(bang_vt.rows)
        truoc = max((r for r in hang if r.cells[0].text.strip().lower() < vt.lower()), key=lambda r: r.cells[0].text.strip().lower())
        moi = copy.deepcopy(truoc._tr)
        truoc._tr.addnext(moi)
        tcs = moi.findall(qn("w:tc"))
        _dat_chu(tcs[0].find(qn("w:p")), vt)
        _dat_chu(tcs[1].find(qn("w:p")), nghia)
        da.append("viết tắt " + vt)
    return da


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    d = docx.Document(F)
    da = ap_dung(d)
    d.save(F)
    print("Đã thêm/sửa:", da if da else "không có gì (đã có đủ)")
