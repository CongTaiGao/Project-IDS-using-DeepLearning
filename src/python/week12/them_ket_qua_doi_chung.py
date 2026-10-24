"""Bổ sung lần 3 cho báo cáo giữa kỳ: kết quả ba phương pháp đối chứng học một lớp — SV2, Tuần 12.

Mọi con số đọc từ ket_qua/doi_chung_sota.json (doi_chung_sota.py) và ket_qua/bang_rq1.json. Sửa:
  - Bảng 4.4, 4.5: thêm hai dòng Deep SVDD, MemAE (nhân bản dòng LOF); sửa tên bảng ở chú thích và danh mục bảng.
  - 4.1.4, 4.2.1: một câu về nguồn và vị trí hai dòng mới.
  - 4.2.3: thay đoạn giữ chỗ tô vàng bằng kết quả, chẩn đoán MemAE, chẩn đoán NeuTraL AD (đã thử hai cấu hình,
    không dùng được) và chi phí.
  - Bảng 4.10: thêm ba dòng; 4.4.1: họ Holm từ 5 lên 8 phép so sánh mỗi chỉ số, thêm một đoạn nhận xét.
  - 4.2.1, 5.1: cập nhật p sau hiệu chỉnh Holm theo họ 8; 5.1 thêm một câu; 5.2 thêm một đoạn hạn chế; 5.3 sửa ý thứ nhất.
Phải chạy SAU them_holm_bao_cao.py và them_doi_chung_huong_phat_trien.py (bo_sung_bao_cao_giua_ky.py gọi đúng thứ tự).
Chạy lại nhiều lần không thêm trùng.

Cách chạy (từ thư mục gốc repo):  python src/python/week12/them_ket_qua_doi_chung.py
"""

import copy
import json
import os
import sys

import docx
from docx.oxml.ns import qn

from them_doi_chung_huong_phat_trien import _nhan_ban, _sau, _tim, so

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
F = os.path.join(ROOT, "docs", "report", "Baocao_SV2_bo_sung.docx")
TEN_CU = {"Bảng 4.4": "Kết quả xác thực của sáu mô hình qua năm lần chia",
          "Bảng 4.5": "Kết quả kiểm thử của sáu mô hình qua năm lần chia"}
DUOI_TEN = " và hai phương pháp đối chứng học một lớp"


def pv(p, co_p=True):
    s = "< 0,001" if p < 0.001 else "= " + so(p, 3)
    return ("p " + s) if co_p else s.replace("= ", "")


def _dat(p, chu):
    runs = [r for r in p.runs if r.text]
    runs[0].text = chu
    for r in runs[1:]:
        r.text = ""


def _thay_trong_doan(d, cu, moi):
    """Thay chuỗi cu bằng moi trong đoạn duy nhất chứa nó; đã thay rồi thì bỏ qua. Trả về True nếu có sửa."""
    hit = [p for p in d.paragraphs if cu in p.text]
    if not hit:
        assert any(moi in p.text for p in d.paragraphs), "không thấy cả chuỗi cũ lẫn chuỗi mới: " + cu[:50]
        return False
    assert len(hit) == 1, cu[:50]
    _dat(hit[0], hit[0].text.replace(cu, moi))
    return True


def _o(tc, dong1, dong2=None):
    """Ô bảng dạng 'giá trị' <br/> 'dòng 2'. File đã qua Word tách thành hai run; file vừa dựng có thể chỉ có một."""
    ts = list(tc.iter(qn("w:t")))
    ts[0].text = dong1
    if dong2 is None:
        return
    if len(ts) > 1:
        ts[1].text = dong2
        return
    r = ts[0].getparent()
    r.append(r.makeelement(qn("w:br"), {}))
    t = r.makeelement(qn("w:t"), {})
    t.text = dong2
    r.append(t)


def _them_dong(bang, mau, cac_dong):
    """Nhân bản hàng mau (đối tượng _Row) cho mỗi phần tử của cac_dong = [(tên, [(dòng1, dòng2), ...]), ...]."""
    co = {r.cells[0].text.strip() for r in bang.rows}
    neo = bang.rows[-1]._tr
    them = 0
    for ten, o in cac_dong:
        if ten in co:
            continue
        tr = copy.deepcopy(mau._tr)
        for a in (qn("w14:paraId"), qn("w14:textId")):
            for el in tr.iter():
                if a in el.attrib:
                    del el.attrib[a]
        tcs = tr.findall(qn("w:tc"))
        _o(tcs[0], ten)
        for tc, (a, b) in zip(tcs[1:], o):
            _o(tc, a, b)
        neo.addnext(tr)
        neo = tr
        them += 1
    # bảng dài hơn nên có thể bị cắt sang trang sau: giữ cả bảng trên một trang
    for r in list(bang.rows)[:-1]:
        for c in r.cells:
            for p in c.paragraphs:
                p.paragraph_format.keep_with_next = True
    return them


def ap_dung(d):
    da = []
    K = json.load(open(os.path.join(HERE, "ket_qua", "doi_chung_sota.json"), encoding="utf-8"))
    RQ = json.load(open(os.path.join(HERE, "ket_qua", "bang_rq1.json"), encoding="utf-8"))
    B, KD, H8, H5, CP, TS, NT = (K["bang"], K["kiem_dinh_test"], K["holm_8"], K["holm_5_cu"], K["chi_phi"],
                                 K["theo_split"], K["neutral"])
    mslg = RQ["bang"]["Test"]["MSLG-CAE"]
    ds, me = B["Test"]["Deep SVDD"], B["Test"]["MemAE"]
    ntr, nmul = NT["colab"]["residual"], NT["colab"]["mul"]
    oc, ls = "One-Class SVM", "LSTM-AE"
    hp = lambda c, m: pv(H8[c][m]["p_holm"])
    hp5 = lambda c, m: pv(H5[c][m])

    # ---------------- Bảng 4.4, 4.5: hai dòng Deep SVDD, MemAE
    chi_so = ["Precision", "Recall", "F1", "F2", "AUROC", "AUPRC"]
    for so_bang, tap in (("Bảng 4.4", "Validation"), ("Bảng 4.5", "Test")):
        cap = _tim(d, so_bang + ".", "Table Caption")
        bang = [t for t in d.tables if t._tbl is cap._p.getnext()]
        assert bang, so_bang
        bang = bang[0]
        dong = [(m, [(so(B[tap][m][c]["mean"]), "± " + so(B[tap][m][c]["std"])) for c in chi_so])
                for m in ("Deep SVDD", "MemAE")]
        if _them_dong(bang, bang.rows[-1], dong):
            da.append(so_bang + ": thêm 2 dòng")
        for p in d.paragraphs:  # chú thích và dòng trong danh mục bảng
            if p.text.startswith(so_bang + ".") and TEN_CU[so_bang] in p.text and DUOI_TEN not in p.text:
                # dòng danh mục bảng bị tách thành nhiều run ("sáu", " ", "mô", " ", "hình qua năm", ...)
                r = [r for r in p.runs if "hình qua" in r.text]
                assert len(r) == 1, p.text
                r[0].text = r[0].text.replace("hình qua", "hình" + DUOI_TEN + " qua")
                da.append(f"tên {so_bang} ({p.style.name})")

    # ---------------- 4.1.4, 4.2.1: câu về hai dòng mới
    for dau, cau, dau_hieu in (
            ("Bảng 4.4–4.6 và Hình 4.1–4.4 được cập nhật",
             " Hai dòng Deep SVDD và MemAE ở Bảng 4.4–4.5 lấy từ một lượt chạy riêng ngày 23–24/10/2026 trên cùng GPU, "
             "cùng năm lần chia, cùng các mẫu xác thực và kiểm thử, theo cùng quy trình; Bảng 4.6 và các hình chỉ gồm sáu "
             "mô hình.", "Hai dòng Deep SVDD và MemAE"),
            ("Mô hình đề xuất được đối sánh với CNN-AE",
             " Hai dòng cuối của mỗi bảng là Deep SVDD và MemAE, hai phương pháp đối chứng học một lớp được phân tích "
             "riêng ở mục 4.2.3.", "Hai dòng cuối của mỗi bảng")):
        p = _tim(d, dau)
        if dau_hieu not in p.text:
            _dat(p, p.text + cau)
            da.append(dau[:30])

    # ---------------- 4.2.3: thay đoạn giữ chỗ
    giu_cho = [p for p in d.paragraphs if p.text.startswith("[CHỜ KẾT QUẢ")]
    if giu_cho:
        neo = _tim(d, "Các kết quả trên phản ánh toàn bộ quy trình đã cấu hình")
        ms = TS["MemAE"]
        hoi_tu = [ms[s] for s in ("1", "3", "5")]
        assert all(ms[s]["val_loss_tot_nhat"] < 0.2 for s in ("1", "3", "5")), "ba lần chia hội tụ của MemAE đã đổi"
        cnn = K["cnn_ae_auroc_theo_split"]
        assert all(ms[s]["AUROC"] < cnn[s] for s in ("1", "3", "5"))
        dsv = TS["Deep SVDD"]
        sat_b, sat_t = NT["ti_le_sat_day_test"]["benign"], NT["ti_le_sat_day_test"]["tan_cong"]
        cd_r, cd_m = ntr["chan_doan"], nmul["chan_doan"]
        z_r = [cd_r["cos_cheo_z_goc"]] + cd_r["cos_cheo_z_view"]
        pct = lambda v: so(100 * v, 1).replace(",0", "") if round(100 * v, 1) == 100 else so(100 * v, 1)
        doan = [
            "Deep SVDD và MemAE được chạy trên đúng năm lần chia và đúng các mẫu xác thực, kiểm thử của sáu mô hình ở "
            "mục 4.2.1, theo cùng quy trình: huấn luyện chỉ trên mẫu thường, giới hạn 30 vòng với số vòng chờ 10, lưu "
            "trạng thái theo mất mát của chính mô hình trên mẫu thường của tập xác thực và chọn ngưỡng T* với FPR ≤ 0,10. "
            "Kết quả nằm ở hai dòng cuối của Bảng 4.4–4.5. Trên tập kiểm thử, Deep SVDD đạt Recall {} ± {}, F1 {} và AUROC "
            "{} ± {}; MemAE đạt Recall {} ± {}, F1 {} và AUROC {} ± {}. Cả hai thấp hơn sáu mô hình ở mục 4.2.1 về Recall, "
            "F1 và AUROC, trong khi FPR kiểm thử tương đương ({} và {})."
            .format(so(ds["Recall"]["mean"]), so(ds["Recall"]["std"]), so(ds["F1"]["mean"]), so(ds["AUROC"]["mean"]),
                    so(ds["AUROC"]["std"]), so(me["Recall"]["mean"]), so(me["Recall"]["std"]), so(me["F1"]["mean"]),
                    so(me["AUROC"]["mean"]), so(me["AUROC"]["std"]), so(ds["FPR"]["mean"]), so(me["FPR"]["mean"])),
            "Deep SVDD huấn luyện ổn định ở cả năm lần chia: mất mát trên mẫu thường của tập xác thực giảm từ khoảng {} ở "
            "vòng đầu xuống khoảng {}, AUROC kiểm thử nằm trong khoảng {}–{}. MSLG-CAE cao hơn Deep SVDD ở cả năm lần chia, "
            "Recall cao hơn {} và AUROC cao hơn {}; chênh lệch có ý nghĩa cả sau hiệu chỉnh Holm ({} và {}, mục 4.4.1). "
            "Deep SVDD chọn trạng thái ở vòng {}–{}, tức mất mát vẫn còn giảm khi chạm giới hạn 30 vòng."
            .format(so(min(v["val_loss_epoch1"] for v in dsv.values()), 2),
                    so(max(v["val_loss_tot_nhat"] for v in dsv.values()), 3),
                    so(min(v["AUROC"] for v in dsv.values()), 3), so(max(v["AUROC"] for v in dsv.values()), 3),
                    so(KD["Recall"]["Deep SVDD"]["chenh"]), so(KD["AUROC"]["Deep SVDD"]["chenh"]),
                    hp("Recall", "Deep SVDD"), hp("AUROC", "Deep SVDD"),
                    min(CP["Deep SVDD"]["epoch_chon"]), max(CP["Deep SVDD"]["epoch_chon"])),
            "Kết quả của MemAE phụ thuộc mạnh vào lần chia. Ở lần chia 1, 3 và 5, mô hình hội tụ, mất mát trên mẫu thường "
            "của tập xác thực còn {}–{}, Recall đạt {}–{} và AUROC {}–{}. Ở lần chia 2, mất mát chỉ giảm còn {} (Recall {}, "
            "AUROC {}). Ở lần chia 4, mô hình gần như không học: mất mát chỉ giảm từ {} xuống {} sau 30 vòng, Recall còn {} "
            "và AUROC {}; nguyên nhân chưa được xác định. Lần chia này không bị loại, vì loại kết quả sau khi đã xem tập "
            "kiểm thử sẽ làm lệch phép so sánh; nó là nguồn chính của độ lệch chuẩn lớn ở Bảng 4.5. MSLG-CAE cao hơn MemAE "
            "ở cả năm lần chia (Recall cao hơn {}, AUROC cao hơn {}), nhưng do độ dao động này, kiểm định ghép cặp chưa có "
            "ý nghĩa ({} với Recall, {} với AUROC, trước hiệu chỉnh). Ngay cả ở ba lần chia hội tụ, AUROC của MemAE vẫn thấp "
            "hơn CNN-AE có cùng khung mạng trên cùng lần chia ({}–{}); tuy nhiên hai mô hình khác tốc độ học (0,0001 so với "
            "0,001) và cách tổng hợp điểm, nên chưa thể quy chênh lệch cho mô-đun bộ nhớ."
            .format(so(min(v["val_loss_tot_nhat"] for v in hoi_tu), 2), so(max(v["val_loss_tot_nhat"] for v in hoi_tu), 2),
                    so(min(v["Recall"] for v in hoi_tu), 3), so(max(v["Recall"] for v in hoi_tu), 3),
                    so(min(v["AUROC"] for v in hoi_tu), 3), so(max(v["AUROC"] for v in hoi_tu), 3),
                    so(ms["2"]["val_loss_tot_nhat"], 2), so(ms["2"]["Recall"], 3), so(ms["2"]["AUROC"], 3),
                    so(ms["4"]["val_loss_epoch1"], 2), so(ms["4"]["val_loss_tot_nhat"], 2), so(ms["4"]["Recall"], 3),
                    so(ms["4"]["AUROC"], 3), so(KD["Recall"]["MemAE"]["chenh"]), so(KD["AUROC"]["MemAE"]["chenh"]),
                    pv(KD["Recall"]["MemAE"]["p_ttest"]), pv(KD["AUROC"]["MemAE"]["p_ttest"]),
                    so(min(cnn[s] for s in ("1", "3", "5")), 3), so(max(cnn[s] for s in ("1", "3", "5")), 3)),
            "NeuTraL AD cũng được chạy đủ năm lần chia theo cùng quy trình, nhưng không cho kết quả dùng được để so sánh "
            "nên không đưa vào Bảng 4.4–4.5. Với cấu hình bài gốc dùng cho bộ Epilepsy (phép biến đổi cộng phần dư, "
            "{} phiên bản gồm cả bản gốc, nhiệt độ {}), mất mát DCL trên mẫu thường của tập xác thực đạt {} sau một đến "
            "hai vòng và gần như không đổi đến khi dừng, ở cả năm lần chia. Giá trị này trùng với giá trị nhỏ nhất về lý "
            "thuyết của DCL với cùng số phiên bản và nhiệt độ ({}), tính bằng cách tối ưu trực tiếp các vectơ đơn vị, "
            "không cần dữ liệu. Vì mất mát cũng là điểm bất thường, mô hình chấm gần như cùng một điểm cho mọi yêu cầu: "
            "trên tập kiểm thử, {}–{}% mẫu thường và {}–{}% mẫu tấn công có điểm cách giá trị nhỏ nhất dưới {}. Kết quả "
            "đo được, Recall {} ± {} và AUROC {} ± {}, chỉ đến từ số ít mẫu tấn công nằm ngoài vùng này."
            .format(ntr["cau_hinh"]["num_trans"] + 1, so(ntr["cau_hinh"]["loss_temp"], 1),
                    so(NT["dcl_day_residual"]), so(NT["dcl_day_residual"], 6),
                    pct(min(sat_b)), pct(max(sat_b)), pct(min(sat_t)), pct(max(sat_t)), so(NT["nguong_sat_day"], 3),
                    so(B["Test"]["NeuTraL AD"]["Recall"]["mean"]), so(B["Test"]["NeuTraL AD"]["Recall"]["std"]),
                    so(B["Test"]["NeuTraL AD"]["AUROC"]["mean"]), so(B["Test"]["NeuTraL AD"]["AUROC"]["std"])),
            "Để tìm nguyên nhân, lần chia thứ nhất được huấn luyện lại hai vòng với cấu hình này và đo độ tương đồng cosin "
            "trung bình giữa hai yêu cầu thường khác nhau trên {} mẫu của tập xác thực. Ở đầu vào gốc, giá trị này là {}. "
            "Sau phép biến đổi, các phiên bản giống nhau hơn hẳn ({}–{}), và độ lớn phần được cộng thêm gấp {}–{} lần độ "
            "lớn đầu vào. Biểu diễn ẩn của bản gốc và của mọi phiên bản biến đổi có độ tương đồng {}–{}, nghĩa là bộ mã "
            "hóa cho gần như cùng một kết quả với mọi yêu cầu. Số đo này phù hợp với giả thuyết sau: trên đầu vào mã hóa "
            "một-nóng thưa, mỗi phép biến đổi cộng thêm một mẫu hình riêng lấn át nội dung, nên bộ mã hóa chỉ cần nhận ra "
            "mẫu hình đó là đạt mất mát nhỏ nhất với mọi đầu vào, kể cả yêu cầu tấn công. Khi đó, giả định nền tảng của "
            "phương pháp, rằng mẫu bất thường khó đạt mất mát thấp, không còn đúng."
            .format(f"{cd_r['so_mau']:,}".replace(",", "."), so(cd_r["cos_cheo_dau_vao"], 3), so(min(cd_r["cos_cheo_x_T"]), 3),
                    so(max(cd_r["cos_cheo_x_T"]), 3), so(min(cd_r["do_lon_bien_doi_so_voi_dau_vao"]), 1),
                    so(max(cd_r["do_lon_bien_doi_so_voi_dau_vao"]), 1), so(min(z_r), 3), so(max(z_r), 3)),
            "Nhóm đã thử thêm cấu hình bài gốc dùng cho bộ Character Trajectories, trong đó phép biến đổi là phép nhân với "
            "mặt nạ: phiên bản biến đổi chỉ giữ hoặc xóa phần tử có sẵn của đầu vào nên không thể cộng thêm mẫu hình "
            "({} phiên bản, nhiệt độ {}). Sau hai vòng trên lần chia thứ nhất, độ tương đồng giữa các phiên bản biến đổi "
            "vẫn gần với đầu vào gốc ({}–{} so với {}), nhưng mất mát đứng yên ở {}, đúng giá trị khi mọi phiên bản có "
            "cùng biểu diễn; biểu diễn ẩn giống nhau giữa mọi yêu cầu (độ tương đồng {}) và AUROC kiểm thử là {}. Hai vòng "
            "mất khoảng {} phút trên GPU T4, nên lượt đầy đủ năm lần chia với cấu hình này không được tiến hành."
            .format(nmul["cau_hinh"]["num_trans"] + 1, so(nmul["cau_hinh"]["loss_temp"], 1),
                    so(min(cd_m["cos_cheo_x_T"]), 3), so(max(cd_m["cos_cheo_x_T"]), 3), so(cd_m["cos_cheo_dau_vao"], 3),
                    so(nmul["lich_su"][-1]["Val loss benign"]), so(min([cd_m["cos_cheo_z_goc"]] + cd_m["cos_cheo_z_view"]), 3),
                    so(nmul["test"]["AUROC"], 3), round(sum(r["Seconds"] for r in nmul["lich_su"]) / 60)),
            "Cả hai cấu hình đều lấy nguyên từ bài gốc và không được dò lại siêu tham số trên SR-BH 2020, theo nguyên tắc "
            "chung của ba phương pháp đối chứng (mục 3.6.4). Vì vậy, kết quả chỉ cho thấy NeuTraL AD không chuyển trực tiếp "
            "được sang chuỗi ký tự mã hóa một-nóng theo các cách đã thử, chưa đủ để kết luận về bản thân phương pháp. Kiểm "
            "định với NeuTraL AD vẫn được ghi ở Bảng 4.10 để họ hiệu chỉnh Holm bao gồm mọi phép so sánh đã thực hiện.",
            "Về chi phí trên cùng GPU, Deep SVDD có khoảng {} triệu tham số và huấn luyện trung bình {} giây mỗi lần chia, "
            "đã gồm giai đoạn tiền huấn luyện bộ tự mã hóa; MemAE có khoảng {} triệu tham số và {} giây; NeuTraL AD có "
            "{}–{} triệu tham số và {} giây. Để đối chiếu, MSLG-CAE có khoảng {} triệu tham số và {} giây."
            .format(so(CP["Deep SVDD"]["params_max"] / 1e6, 2), round(CP["Deep SVDD"]["train_s_mean"]),
                    so(CP["MemAE"]["params_max"] / 1e6, 2), round(CP["MemAE"]["train_s_mean"]),
                    so(CP["NeuTraL AD"]["params_min"] / 1e6, 2), so(CP["NeuTraL AD"]["params_max"] / 1e6, 2),
                    f"{round(CP['NeuTraL AD']['train_s_mean']):,}".replace(",", "."),
                    so(K["mslg_chi_phi"]["params"] / 1e6, 2), round(K["mslg_chi_phi"]["train_s"])),
        ]
        x = giu_cho[0]._p
        for chu in doan:
            el, _ = _nhan_ban(d, neo._p, chu, False)
            x = _sau(x, el)
        giu_cho[0]._p.getparent().remove(giu_cho[0]._p)
        da.append("4.2.3")

    # ---------------- Bảng 4.10: ba dòng mới
    cap = _tim(d, "Bảng 4.10.", "Table Caption")
    bang = [t for t in d.tables if t._tbl is cap._p.getnext()][0]
    dong = [(ten, [(("+" if KD[c][m]["chenh"] >= 0 else "−") + so(abs(KD[c][m]["chenh"])) +
                    f" ({KD[c][m]['so_split_mslg_cao_hon']}/{KD[c][m]['n']})", pv(KD[c][m]["p_ttest"]))
                   for c in ("Recall", "F1", "AUROC")])
            for m, ten in (("Deep SVDD", "Deep SVDD"), ("MemAE", "MemAE"), ("NeuTraL AD", "NeuTraL AD (suy biến)"))]
    if _them_dong(bang, bang.rows[-1], dong):
        da.append("Bảng 4.10: thêm 3 dòng")

    # ---------------- Holm: họ 5 -> họ 8
    sua = [
        ("Vì năm phép so sánh được thực hiện trên cùng một chỉ số, giá trị p còn được hiệu chỉnh theo phương pháp Holm. "
         "Sau hiệu chỉnh, chênh lệch với One-Class SVM về Recall và F1 không còn ý nghĩa ({} và {}), trong khi AUROC vẫn "
         "có ý nghĩa ({}); các kết luận với LOF, CNN-AE và về AUROC của LSTM-AE ({}) không thay đổi."
         .format(hp5("Recall", oc), pv(H5["F1"][oc], False), hp5("AUROC", oc), hp5("AUROC", ls)),
         "Vì tám phép so sánh, gồm cả ba phương pháp đối chứng học một lớp ở mục 4.2.3, được thực hiện trên cùng một chỉ "
         "số, giá trị p còn được hiệu chỉnh theo phương pháp Holm. Sau hiệu chỉnh, chênh lệch với One-Class SVM về Recall "
         "và F1 không còn ý nghĩa ({} và {}), trong khi AUROC vẫn có ý nghĩa ({}); các kết luận với LOF, CNN-AE và về "
         "AUROC của LSTM-AE ({}) không thay đổi."
         .format(hp("Recall", oc), pv(H8["F1"][oc]["p_holm"], False), hp("AUROC", oc), hp("AUROC", ls))),
        ("không còn ý nghĩa sau hiệu chỉnh Holm cho năm phép so sánh ({})".format(hp5("Recall", oc)),
         "không còn ý nghĩa sau hiệu chỉnh Holm cho tám phép so sánh ({})".format(hp("Recall", oc))),
        ("AUROC của LSTM-AE cao hơn có ý nghĩa ({} sau hiệu chỉnh).".format(hp5("AUROC", ls)),
         "AUROC của LSTM-AE cao hơn có ý nghĩa ({} sau hiệu chỉnh). So với hai phương pháp học một lớp có mã nguồn chính "
         "thức, MSLG-CAE cao hơn Deep SVDD có ý nghĩa ở Recall, F1 và AUROC, và cao hơn MemAE ở cả năm lần chia nhưng "
         "chưa có ý nghĩa thống kê do MemAE không hội tụ ở một lần chia; NeuTraL AD không chuyển được sang chuỗi ký tự "
         "với hai cấu hình đã thử của bài gốc (mục 4.2.3).".format(hp("AUROC", ls))),
    ]
    for cu, moi in sua:
        if _thay_trong_doan(d, cu, moi):
            da.append("Holm 8: " + cu[:40])

    # ---------------- 4.4.1: đoạn nhận xét ba dòng mới
    if not any(p.text.startswith("Với ba phương pháp đối chứng học một lớp") for p in d.paragraphs):
        neo = _tim(d, "Mỗi ô ghi chênh lệch trung bình")
        el, _ = _nhan_ban(d, neo._p, (
            "Với ba phương pháp đối chứng học một lớp, MSLG-CAE cao hơn Deep SVDD ở cả năm lần chia và cả ba chỉ số, có ý "
            "nghĩa sau hiệu chỉnh ({} với Recall, {} với AUROC). MSLG-CAE cũng cao hơn MemAE ở cả năm lần chia, nhưng "
            "chênh lệch chưa có ý nghĩa ({} với Recall sau hiệu chỉnh) vì kết quả của MemAE dao động rất mạnh giữa các lần "
            "chia. Dòng NeuTraL AD có chênh lệch lớn và có ý nghĩa, nhưng mô hình này suy biến (mục 4.2.3), nên con số chỉ "
            "được giữ để họ hiệu chỉnh đầy đủ, không dùng để đánh giá phương pháp."
            .format(hp("Recall", "Deep SVDD"), hp("AUROC", "Deep SVDD"), hp("Recall", "MemAE"))), False)
        _sau(neo._p, el)
        da.append("4.4.1: đoạn đối chứng")

    # ---------------- 5.2: một đoạn hạn chế
    if not any(p.text.startswith("Phần đối chứng với các phương pháp học một lớp") for p in d.paragraphs):
        neo = _tim(d, "Thiết kế cắt bỏ chưa cô lập đầy đủ mọi thành phần")
        el, _ = _nhan_ban(d, neo._p, (
            "Phần đối chứng với các phương pháp học một lớp còn hạn chế. Ba phương pháp được chuyển từ ảnh, video và chuỗi "
            "thời gian sang chuỗi ký tự với cấu hình của bài gốc, không dò lại siêu tham số. MemAE không hội tụ ở một trong "
            "năm lần chia, NeuTraL AD suy biến ở cả hai cấu hình đã thử, còn Deep SVDD và MemAE chọn trạng thái ở vòng 29–30, "
            "tức vẫn đang cải thiện khi chạm giới hạn 30 vòng. Các con số vì vậy phản ánh bản chuyển đổi đã thực hiện hơn là "
            "năng lực tốt nhất của từng phương pháp. Ba phương pháp này là các đại diện tiêu biểu giai đoạn 2018–2021, "
            "chưa phải các phương pháp mới nhất."), False)
        _sau(neo._p, el)
        da.append("5.2")

    # ---------------- 5.3: ý thứ nhất
    if _thay_trong_doan(
            d, "Thứ nhất, cần hoàn thiện phép so sánh với ba phương pháp đối chứng học một lớp (mục 3.6.4) trên đủ năm lần "
               "chia, đồng thời chạy thí nghiệm loại bỏ thành phần trên năm lần chia thay vì ba",
            "Thứ nhất, cần hoàn thiện phần đối chứng học một lớp: xác định nguyên nhân MemAE không hội tụ ở một lần chia và "
            "tìm cách biểu diễn đầu vào giúp NeuTraL AD không suy biến trên chuỗi ký tự (mục 4.2.3). Cần chạy thí nghiệm "
            "loại bỏ thành phần trên năm lần chia thay vì ba"):
        da.append("5.3")
    return da


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    d = docx.Document(F)
    da = ap_dung(d)
    d.save(F)
    print("Đã thêm/sửa:", da if da else "không có gì (đã có đủ)")
