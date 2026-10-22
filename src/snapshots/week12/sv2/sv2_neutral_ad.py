"""NeuTraL AD (Qiu và cộng sự, ICML 2021) cho chuỗi ký tự — SV2, Tuần 12. BẢN NHÁP, nhánh test.

GIẤY PHÉP: các lớp/hàm trong khối "chép nguyên văn" lấy từ mã nguồn chính thức
https://github.com/boschresearch/NeuTraL-AD (nhánh NTL_light, commit 6aa0510), Copyright (c) 2022 Robert Bosch GmbH,
phát hành theo GNU Affero General Public License v3.0 (AGPL-3.0). Vì vậy file này cũng thuộc AGPL-3.0; để riêng,
không trộn với phần MemAE (MIT) trong sv2_sota_mo_hinh.py.

Bước 1 (tái lập trên dữ liệu của paper bằng code gốc, không sửa dòng nào, chạy qua lớp bọc gán np.int = int cho
NumPy mới) ghi ở src/python/week12/ket_qua/tai_lap_neutral_ad.json.

Chuyển sang chuỗi ký tự — GIỮ NGUYÊN mạng, phép biến đổi học được, hàm mất mát DCL và cách chấm điểm của bài; chỉ đổi:
  - Đầu vào: chuỗi 216 ký tự mã hoá one-hot thành chuỗi nhiều kênh (số kênh = cỡ bộ ký tự, 55–58), đúng dạng
    (batch, kênh, độ dài) mà SeqNeutralAD nhận. Không dùng embedding học được: NeuTraL AD biến đổi trực tiếp đầu vào,
    nếu đầu vào cũng được học thì mạng có thể tìm lời giải suy biến.
  - Siêu tham số: lấy nguyên cấu hình paper dùng cho Epilepsy (config_epilepsy.yml), bộ có độ dài chuỗi gần nhất
    (206 so với 216): 8 lớp encoder, latent 128, 11 phép biến đổi "residual" 5 lớp, nhiệt độ 0,2, lr 1e-3, l2 1e-5.
    Không dò siêu tham số trên dữ liệu của đề tài.
  - Huấn luyện theo quy trình chốt: tối đa 30 epoch, patience 10, chọn checkpoint theo loss DCL trung bình trên mẫu
    benign của Validation (code gốc dừng theo loss Train, 100 epoch, không có Validation riêng).
Điểm bất thường = giá trị DCL của từng mẫu (DCL(z, eval=True)), đúng như code gốc.
"""

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEUTRAL_CFG = {"num_trans": 11, "trans_type": "residual", "trans_nlayers": 5, "enc_hdim": 32, "enc_nlayers": 8,
               "latent_dim": 128, "enc_bias": False, "batch_norm": False, "loss_temp": 0.2,
               "learning_rate": 1e-3, "l2": 1e-5, "max_epochs": 30, "patience": 10}


# =====================================================================================================================
# Chép NGUYÊN VĂN từ https://github.com/boschresearch/NeuTraL-AD (AGPL-3.0, Copyright (c) 2022 Robert Bosch GmbH)
#   models/SeqNets.py: res_trans1d_block, ConvLayer, SeqTransformNet, res_block, SeqEncoder, SeqNets
#   models/NeutralAD.py: SeqNeutralAD
#   models/Losses.py: DCL
# =====================================================================================================================
class res_trans1d_block(torch.nn.Module):

    def __init__(self, channel,bias=False):
        super(res_trans1d_block, self).__init__()

        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv1d(channel, channel, 3, 1, 1, bias=bias)
        self.in1 = nn.InstanceNorm1d(channel, affine=bias)
        self.conv2 = nn.Conv1d(channel, channel, 3, 1, 1, bias=bias)
        self.in2 = nn.InstanceNorm1d(channel, affine=bias)

    def forward(self, x):
        residual = x
        out = self.relu(self.in1(self.conv1(x)))
        #        out = self.pool(out)
        out = self.in2(self.conv2(out))
        out = out + residual
        out = self.relu(out)
        return out


class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, dilation=1,bias = False):
        super(ConvLayer, self).__init__()
        #        padding = kernel_size // 2
        padding = dilation * (kernel_size // 2)
        self.reflection_pad = nn.ReflectionPad1d(padding)
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride, bias=bias)  # , padding)

    def forward(self, x):
        out = self.reflection_pad(x)
        out = self.conv1d(out)
        return out


class SeqTransformNet(nn.Module):
    def __init__(self, x_dim,hdim,num_layers):
        super(SeqTransformNet, self).__init__()
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        self.conv1 = ConvLayer(x_dim, hdim, 3, 1,bias=False)
        #        self.conv1 = nn.Conv1d(args.x_dim,2*args.x_dim,3,1,0,dilation=2**i)
        self.in1 = nn.InstanceNorm1d(hdim, affine=False)
        res_blocks = []
        for _ in range(num_layers-2):
            res_blocks.append(res_trans1d_block(hdim,False))
        self.res = nn.Sequential(*res_blocks)
        #        self.conv2 = nn.ConvTranspose1d(args.x_dim,2*args.x_dim,3,1,0,dilation=2**i)
        self.conv2 = ConvLayer(hdim, x_dim, 3, 1,bias=False)

    def forward(self, x):
        out = self.relu(self.in1(self.conv1(x)))
        for block in self.res:
            out = block(out)
        out = self.conv2(out)

        return out


class res_block(nn.Module):

    def __init__(self, in_dim, out_dim, conv_param=None, downsample=None, batchnorm=False,bias=False):
        super(res_block, self).__init__()

        self.conv1 = nn.Conv1d(in_dim, in_dim, 1, 1, 0,bias=bias)
        if conv_param is not None:
            self.conv2 = nn.Conv1d(in_dim, in_dim, conv_param[0], conv_param[1], conv_param[2],bias=bias)
        else:
            self.conv2 = nn.Conv1d(in_dim, in_dim, 3, 1, 1,bias=bias)

        self.conv3 = nn.Conv1d(in_dim, out_dim, 1, 1, 0,bias=bias)
        if batchnorm:
            self.bn1 = nn.BatchNorm1d(in_dim)
            self.bn2 = nn.BatchNorm1d(in_dim)
            self.bn3 = nn.BatchNorm1d(out_dim)
            if downsample:
                self.bn4 = nn.BatchNorm1d(out_dim)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.batchnorm = batchnorm

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        if self.batchnorm:
            out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        if self.batchnorm:
            out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        if self.batchnorm:
            out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)
            if self.batchnorm:
                residual = self.bn4(residual)

        out += residual
        out = self.relu(out)

        return out


class SeqEncoder(nn.Module):
    def __init__(self, x_dim,x_len,h_dim,z_dim,bias,num_layers,batch_norm):

        super(SeqEncoder, self).__init__()

        self.bias = bias
        self.batchnorm = batch_norm
        enc = [self._make_layer(x_dim,h_dim,(3,1,1))]
        in_dim = h_dim
        window_size = x_len
        for i in range(num_layers - 2):
            out_dim = h_dim*2**i
            enc.append(self._make_layer(in_dim,out_dim,(3,2,1)))
            in_dim =out_dim
            window_size = np.floor((window_size+2-3)/2)+1


        self.enc = nn.Sequential(*enc)
        self.final_layer = nn.Conv1d(in_dim,z_dim,int(window_size),1,0)


    def _make_layer(self, in_dim, out_dim, conv_param=None):
        downsample = None
        if conv_param is not None:
            downsample = nn.Conv1d(in_dim, out_dim, conv_param[0], conv_param[1], conv_param[2],bias=self.bias)
        elif in_dim != out_dim:
            downsample = nn.Conv1d(in_dim, out_dim, 1, 1, 0,bias=self.bias)

        layer = res_block(in_dim, out_dim, conv_param, downsample=downsample, batchnorm=self.batchnorm,bias = self.bias)

        return layer

    def forward(self, x):

        z = self.enc(x)
        z = self.final_layer(z)

        return z.squeeze(-1)


class SeqNets():

    def _make_nets(self,x_dim,config):
        enc_nlayers = config['enc_nlayers']
        enc_hdim = config['enc_hdim']
        z_dim = config['latent_dim']
        x_len = config['x_length']
        trans_nlayers = config['trans_nlayers']
        num_trans = config['num_trans']
        batch_norm = config['batch_norm']

        enc = nn.ModuleList(
            [SeqEncoder(x_dim,x_len, enc_hdim, z_dim, config['enc_bias'],enc_nlayers,batch_norm) for _ in range(num_trans+1)])
        trans = nn.ModuleList(
            [SeqTransformNet(x_dim, x_dim, trans_nlayers) for _ in range(num_trans)])

        return enc,trans


class SeqNeutralAD(nn.Module):
    def __init__(self, model, x_dim,config):
        super(SeqNeutralAD, self).__init__()

        self.enc,self.trans = model._make_nets(x_dim,config)
        self.num_trans = config['num_trans']
        self.trans_type = config['trans_type']
        self.device = config['device']
        self.z_dim = config['latent_dim']

    def forward(self,x):
        x = x.type(torch.FloatTensor).to(self.device)

        x_T = torch.empty(x.shape[0],self.num_trans,x.shape[1],x.shape[2]).to(x)
        for i in range(self.num_trans):
            mask = self.trans[i](x)

            if self.trans_type == 'forward':
                x_T[:, i] = mask
            elif self.trans_type == 'mul':
                mask = torch.sigmoid(mask)
                x_T[:, i] = mask * x
            elif self.trans_type == 'residual':
                x_T[:, i] = mask + x
        x_cat = torch.cat([x.unsqueeze(1),x_T],1)
        zs = self.enc[0](x_cat.reshape(-1,x.shape[1],x.shape[2]))
        zs = zs.reshape(x.shape[0],self.num_trans+1,self.z_dim)

        return zs


class DCL(nn.Module):
    def __init__(self,temperature=0.1):
        super(DCL, self).__init__()
        self.temp = temperature
    def forward(self,z,eval=False):
        z = F.normalize(z, p=2, dim=-1)
        z_ori = z[:, 0]  # n,z
        z_trans = z[:, 1:]  # n,k-1, z
        batch_size, num_trans, z_dim = z.shape

        sim_matrix = torch.exp(torch.matmul(z, z.permute(0, 2, 1) / self.temp))  # n,k,k
        mask = (torch.ones_like(sim_matrix).to(z) - torch.eye(num_trans).unsqueeze(0).to(z)).bool()
        sim_matrix = sim_matrix.masked_select(mask).view(batch_size, num_trans, -1)
        trans_matrix = sim_matrix[:, 1:].sum(-1)  # n,k-1

        pos_sim = torch.exp(torch.sum(z_trans * z_ori.unsqueeze(1), -1) / self.temp) # n,k-1
        K = num_trans - 1
        scale = 1 / np.abs(K*np.log(1.0 / K))

        loss_tensor = (torch.log(trans_matrix) - torch.log(pos_sim)) * scale

        if eval:
            score = loss_tensor.sum(1)
            return score
        else:
            loss = loss_tensor.sum(1)
            return loss
# =============================================== hết phần chép nguyên văn ==========================================


class CharNeuTraLAD(nn.Module):
    """Bọc SeqNeutralAD: id ký tự (B, L) -> one-hot (B, V, L) -> các view biến đổi -> biểu diễn (B, K+1, z)."""

    def __init__(self, vocab_size, max_len, cfg, device):
        super().__init__()
        self.vocab_size = vocab_size
        config = {**cfg, "x_length": max_len, "device": device}
        self.net = SeqNeutralAD(SeqNets(), vocab_size, config)

    def forward(self, ids):
        x = F.one_hot(ids.long(), self.vocab_size).permute(0, 2, 1).float()
        return self.net(x)

    def so_tham_so_dung(self):
        """SeqNets tạo num_trans + 1 encoder nhưng SeqNeutralAD chỉ dùng enc[0]; chỉ đếm phần thực sự dùng."""
        return sum(p.numel() for p in self.net.enc[0].parameters()) + sum(p.numel() for p in self.net.trans.parameters())


def chay_neutral_ad(train_loader, val_loader, test_loader, vocab_size, device, cfg=NEUTRAL_CFG, max_len=216,
                    huan_luyen=None, diem_tung_mau=None):
    """Huấn luyện bằng hàm huan_luyen của sv2_sota_mo_hinh (quy trình chốt), điểm = DCL(z, eval=True)."""
    model = CharNeuTraLAD(vocab_size, max_len, cfg, str(device)).to(device)
    dcl = DCL(cfg["loss_temp"])
    ham = lambda m, ids: dcl(m(ids), eval=True)
    lich_su, epoch = huan_luyen(model, ham, train_loader, val_loader, device, cfg["learning_rate"], cfg["l2"],
                                cfg["max_epochs"], cfg["patience"], None, "NeuTraL AD")
    s_val, y_val = diem_tung_mau(model, val_loader, ham, device)
    s_test, y_test = diem_tung_mau(model, test_loader, ham, device)
    return {"model": model, "s_val": s_val, "y_val": y_val, "s_test": s_test, "y_test": y_test,
            "history": lich_su, "selected_epoch": epoch, "n_params": model.so_tham_so_dung()}
