"""[BẢN LÀM TRƯỚC — nhánh test] Nhãn "000 - Normal" của SR-BH 2020 có sạch không? — SV2, Tuần 12.

Phân tích FP/FN (sv2_phan_tich_fp_fn.py) cho thấy khoảng một nửa số request nhãn Normal SAU KHI KHỬ
TRÙNG LẶP mang payload tấn công ngay trong URL. Script này kiểm tra trên FILE CSV GỐC của bộ dữ liệu
(chưa qua tiền xử lý của nhóm) để trả lời:
  1. Hiện tượng có sẵn trong bộ dữ liệu, hay do pipeline của nhóm tạo ra?
  2. Payload nằm ở trường nào (URL, user-agent, cookie, body...) — pipeline chỉ giữ method + URL + protocol,
     vậy có bao nhiêu request tấn công mà dấu hiệu nằm ở trường đã bị bỏ?
  3. Những request Normal-có-payload là gì (mã trả về, user-agent)?
  4. Cùng một payload thì nhãn có nhất quán không?

"Payload" = khớp bộ biểu thức chính quy thận trọng PAYLOAD (cùng bộ với sv2_phan_tich_fp_fn.py), áp sau
khi giải mã URL hai lần. Đây là ước lượng theo chữ ký, không phải nhãn chuẩn.

ĐẦU VÀO: datasets/SR-BH 2020/data_capec_multilabel.csv (giải nén từ "SR-BH 2020.zip", 436 MB).
Cách chạy (từ thư mục gốc của checkout main, mất khoảng 5 phút):
    python src/snapshots/week12/sv2/sv2_kiem_tra_nhan_csv_goc.py
Ghi ra: ket_qua/kiem_tra_nhan_csv_goc.json
"""

import json
import os
import re
from urllib.parse import unquote_plus

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
KET_QUA = os.path.join(HERE, "ket_qua")
os.makedirs(KET_QUA, exist_ok=True)


def tim_csv():
    goc = os.environ.get("IDS_ROOT")
    d = goc or HERE
    for _ in range(8):
        p = os.path.join(d, "datasets", "SR-BH 2020", "data_capec_multilabel.csv")
        if os.path.isfile(p):
            return p
        d = os.path.dirname(d)
    raise SystemExit('Không thấy datasets/SR-BH 2020/data_capec_multilabel.csv — giải nén "SR-BH 2020.zip" trước.')


TRUONG = ["request_http_request", "request_user_agent", "request_referer", "request_cookie", "request_body",
          "request_host", "request_origin", "request_content_type", "request_accept"]
PAYLOAD = re.compile(
    r"/etc/passwd|\bcat\s+/|[;|&`]\s*sleep\s+\d|\bsleep\s*\(\s*\d|\bwaitfor\s+delay|%systemroot%|win\.ini|"
    r"union\s+(all\s+)?select|\bselect\b.+\bfrom\b|pg_sleep|benchmark\s*\(|information_schema|"
    r"\bcase\s+when\b|randomblob|"
    r"<\s*script|javascript:|onerror\s*=|alert\s*\(|<\?php|\$\{[^}]*\}|"
    r"\.\./|\.\.\\|"
    r"[\r\n]\s*set-cookie|"
    r"owasp\.org|zaproxy|x-zap", re.I | re.S)

if __name__ == "__main__":
    df = pd.read_csv(tim_csv(), dtype=str, keep_default_na=False)
    cot_nhan = [c for c in df.columns if c[:2].isdigit() or c.startswith("000")]
    normal = df["000 - Normal"] == "1"
    co = {t: df[t].map(lambda s: bool(PAYLOAD.search(unquote_plus(unquote_plus(s)))) if s else False) for t in TRUONG}
    url = co["request_http_request"]
    khac = pd.concat([co[t] for t in TRUONG[1:]], axis=1).any(axis=1)

    ket = {"tong": int(len(df)), "normal": int(normal.sum()), "attack": int((~normal).sum()),
           "ti_le_co_payload_theo_truong": {t: {"normal": float(co[t][normal].mean()), "attack": float(co[t][~normal].mean())} for t in TRUONG}}
    for ten, m in (("normal", normal), ("attack", ~normal)):
        ket[ten + "_phan_nhom"] = {"url_co_payload": int((url & m).sum()),
                                   "chi_o_truong_khac": int((~url & khac & m).sum()),
                                   "khong_thay": int((~url & ~khac & m).sum())}

    x = df[normal & url]
    ket["normal_url_co_payload"] = {
        "so_request": int(len(x)), "ti_le_trong_normal": float(len(x) / normal.sum()),
        "ma_tra_ve": {k: int(v) for k, v in x["response_http_status_code"].value_counts().head(5).items()},
        "ti_le_ma_404": float((x["response_http_status_code"] == "404").mean()),
        "user_agent_pho_bien_nhat": x["request_user_agent"].value_counts().index[0],
        "ti_le_user_agent_pho_bien_nhat": float(x["request_user_agent"].value_counts().iloc[0] / len(x)),
        "vi_du": [unquote_plus(t)[:140] for t in x["request_http_request"].drop_duplicates().head(5)]}

    ep = df["request_http_request"].map(lambda t: "/etc/passwd" in unquote_plus(unquote_plus(t)).lower())
    y = df[ep & ~normal]
    ket["cung_payload_etc_passwd"] = {
        "normal": int((ep & normal).sum()), "attack": int((ep & ~normal).sum()),
        "nhan_cua_nhom_attack": {c: int((y[c] == "1").sum()) for c in cot_nhan if c != "000 - Normal" and (y[c] == "1").sum() > 0},
        "vi_du_normal": [unquote_plus(t)[:110] for t in df[ep & normal]["request_http_request"].drop_duplicates().head(3)],
        "vi_du_attack": [unquote_plus(t)[:110] for t in y["request_http_request"].drop_duplicates().head(3)]}

    # Khử trùng lặp theo (method, URL) viết thường, như pipeline của nhóm
    df["khoa"] = df["request_http_method"].str.lower() + " " + df["request_http_request"].str.lower()
    g = df.assign(normal=normal, url=url).groupby("khoa").agg(co_normal=("normal", "max"), toan_normal=("normal", "min"), url=("url", "max"))
    thuan = g[g["toan_normal"]]
    ket["sau_khu_trung_lap"] = {"url_duy_nhat_thuan_normal": int(len(thuan)), "trong_do_co_payload": int(thuan["url"].sum()),
                                "ti_le": float(thuan["url"].mean()), "so_khoa_duy_nhat": int(len(g))}
    with open(os.path.join(KET_QUA, "kiem_tra_nhan_csv_goc.json"), "w", encoding="utf-8") as f:
        json.dump(ket, f, ensure_ascii=False, indent=1)

    print(f"Tổng {ket['tong']:,} request | Normal {ket['normal']:,} | Attack {ket['attack']:,}")
    for ten in ("normal", "attack"):
        p, n = ket[ten + "_phan_nhom"], ket[ten]
        print(f"{ten:7s}: URL có payload {p['url_co_payload']:,} ({p['url_co_payload']/n:.1%}) | chỉ ở trường khác "
              f"{p['chi_o_truong_khac']:,} ({p['chi_o_truong_khac']/n:.1%}) | không thấy {p['khong_thay']:,} ({p['khong_thay']/n:.1%})")
    k = ket["normal_url_co_payload"]
    print(f"Normal mà URL có payload: {k['so_request']:,} — mã 404 {k['ti_le_ma_404']:.1%}, một user-agent chiếm {k['ti_le_user_agent_pho_bien_nhat']:.1%}")
    e = ket["cung_payload_etc_passwd"]
    print(f"Cùng payload /etc/passwd trong URL: Normal {e['normal']:,} | Attack {e['attack']:,}")
    s = ket["sau_khu_trung_lap"]
    print(f"Sau khử trùng lặp: {s['url_duy_nhat_thuan_normal']:,} URL thuần Normal, {s['trong_do_co_payload']:,} có payload ({s['ti_le']:.1%})")
