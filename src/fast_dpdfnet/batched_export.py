"""
Dynamic [B, T] causal streaming ONNX exporter for DPDFNet-baseline.

Transforms the static T=1, B=1 upstream checkpoint into a self-contained single-file ONNX
artifact supporting:
  - Dynamic Batch Size B (batched inference across concurrent audio streams)
  - Dynamic Chunk Frames T (e.g. T=4 for 40ms or T=10 for 100ms streaming)
  - 8-lane SIMD channel padding on df_convp (5 -> 8 ch/group) for AVX2 Nchwc fusion
  - Embedded ERB filterbank & normalization metadata so runtime requires ONLY numpy + onnxruntime
"""

from __future__ import annotations

import base64
from pathlib import Path
import numpy as np


def export_batched_baseline(
    src_baseline_onnx: str | Path,
    dst_onnx: str | Path,
    pad8_simd: bool = True,
    fixed_t_qint8: int | None = None,
) -> Path:
    """
    Export a self-contained dynamic-[B, T] streaming ONNX model from dpdfnet_baseline.onnx.

    If `fixed_t_qint8` is set (e.g. 4 for 40ms or 10 for 100ms), exports a fixed-chunk
    per-channel QInt8 quantized model (~2.8 MB) with dynamic batch size B.
    """
    import onnx
    from onnx import numpy_helper
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from .graph_opt import _gemms_to_matmul_add

    src_path = Path(src_baseline_onnx)
    dst_path = Path(dst_onnx)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    orig = onnx.load(str(src_path))
    inits = {i.name: numpy_helper.to_array(i).copy() for i in orig.graph.initializer}
    orig_meta = {p.key: p.value for p in orig.metadata_props}
    if orig_meta.get("profile") != "dpdfnet_16khz" or int(orig_meta.get("state_size", "0")) != 38256:
        raise ValueError(
            "export_batched_baseline expects dpdfnet_baseline.onnx (16kHz, state_size=38256). "
            "Use optimize_t1_onnx() for drop-in optimization of DPRNN models (dpdfnet2/4/8)."
        )

    conv_nodes = {node.name: node for node in orig.graph.node if node.op_type == "Conv"}
    for old_id, node_name in [
        (1436, "/model/enc/erb_conv0/erb_conv0.1/Conv"),
        (1439, "/model/enc/erb_conv1/erb_conv1.1/Conv"),
        (1442, "/model/enc/erb_conv2/erb_conv2.1/Conv"),
        (1445, "/model/enc/erb_conv3/erb_conv3.1/Conv"),
        (1448, "/model/enc/df_conv0/df_conv0.2/Conv"),
        (1451, "/model/enc/df_conv1/df_conv1.1/Conv"),
        (1454, "/model/erb_dec/conv3p/conv3p.0/Conv"),
        (1457, "/model/erb_dec/convt3/convt3.1/Conv"),
        (1460, "/model/erb_dec/conv2p/conv2p.0/Conv"),
        (1463, "/model/erb_dec/convt2/convt2.1/Conv"),
        (1466, "/model/erb_dec/conv1p/conv1p.0/Conv"),
        (1469, "/model/erb_dec/convt1/convt1.1/Conv"),
        (1472, "/model/erb_dec/conv0p/conv0p.0/Conv"),
        (1475, "/model/erb_dec/conv0_out/conv0_out.0/Conv"),
        (1478, "/model/df_dec/df_convp/df_convp.2/Conv"),
    ]:
        if f"onnx::Conv_{old_id}" not in inits:
            node = conv_nodes[node_name]
            inits[f"onnx::Conv_{old_id}"] = inits[node.input[1]]
            inits[f"onnx::Conv_{old_id + 1}"] = inits[node.input[2]]

    class GroupedLinearBMM(nn.Module):
        def __init__(self, weight, bias):
            super().__init__()
            self.G, self.Cin, self.Cout = weight.shape
            self.register_buffer("weight", torch.from_numpy(weight))
            self.register_buffer("bias", torch.from_numpy(bias))

        def forward(self, x):
            N = x.shape[0]
            xg = x.view(N, self.G, self.Cin).permute(1, 0, 2)
            yg = torch.bmm(xg, self.weight)
            return yg.permute(1, 0, 2).reshape(N, self.G * self.Cout) + self.bias

    class SubpixelConvT2d(nn.Module):
        def __init__(self, w0, w1, w_pw, b_pw):
            super().__init__()
            k = np.zeros((64, 1, 1, 6), dtype=np.float32)
            k[:, 0, 0, 0] = w0[:, 0, 0, 2]
            k[:, 0, 0, 1] = w1[:, 0, 0, 2]
            k[:, 0, 0, 2] = w0[:, 0, 0, 1]
            k[:, 0, 0, 3] = w1[:, 0, 0, 1]
            k[:, 0, 0, 4] = w0[:, 0, 0, 0]
            k[:, 0, 0, 5] = w1[:, 0, 0, 0]
            self.deconv = nn.ConvTranspose2d(64, 64, (1, 6), stride=(1, 2), padding=(0, 2), groups=64, bias=False)
            self.pw = nn.Conv2d(64, 64, (1, 1), bias=True)
            self.deconv.weight.data.copy_(torch.from_numpy(k))
            self.pw.weight.data.copy_(torch.from_numpy(w_pw))
            self.pw.bias.data.copy_(torch.from_numpy(b_pw))

        def forward(self, x):
            return F.relu(self.pw(self.deconv(x)))

    class BatchedDPDFNetCore(nn.Module):
        def __init__(self):
            super().__init__()
            self.pad8 = pad8_simd
            self.fixed_t = fixed_t_qint8
            self.register_buffer("erb_inv_fb", torch.from_numpy(inits["model.erb_inv_fb"]))

            self.erb_conv0 = nn.Conv2d(1, 64, (3, 3), padding=(0, 1), bias=True)
            self.erb_conv0.weight.data.copy_(torch.from_numpy(inits["onnx::Conv_1436"]))
            self.erb_conv0.bias.data.copy_(torch.from_numpy(inits["onnx::Conv_1437"]))

            self.erb_conv1_dw, self.erb_conv1_pw = self._dw_pw("model.enc.erb_conv1.0.weight", "onnx::Conv_1439", "onnx::Conv_1440", (1, 2))
            self.erb_conv2_dw, self.erb_conv2_pw = self._dw_pw("model.enc.erb_conv2.0.weight", "onnx::Conv_1442", "onnx::Conv_1443", (1, 2))
            self.erb_conv3_dw, self.erb_conv3_pw = self._dw_pw("model.enc.erb_conv3.0.weight", "onnx::Conv_1445", "onnx::Conv_1446", (1, 1))

            w0 = inits["model.enc.df_conv0.1.convs.0.weight"]
            w1 = inits["model.enc.df_conv0.1.convs.1.weight"]
            w_pw = inits["onnx::Conv_1448"]
            b_pw = inits["onnx::Conv_1449"]
            wb = np.zeros((64, 2, 3, 3), dtype=np.float32)
            wb[:32, 0] = w0[:, 0]
            wb[32:, 1] = w1[:, 0]
            wf = np.einsum("oc,cihw->oihw", w_pw[:, :, 0, 0], wb).astype(np.float32)
            self.df_conv0 = nn.Conv2d(2, 64, (3, 3), padding=(0, 1), bias=True)
            self.df_conv0.weight.data.copy_(torch.from_numpy(wf))
            self.df_conv0.bias.data.copy_(torch.from_numpy(b_pw))

            self.df_conv1_dw, self.df_conv1_pw = self._dw_pw("model.enc.df_conv1.0.weight", "onnx::Conv_1451", "onnx::Conv_1452", (1, 2))

            def gl(prefix, G):
                packed = prefix.removesuffix(".layers")
                if f"{packed}.weight" in inits:
                    return GroupedLinearBMM(inits[f"{packed}.weight"], inits[f"{packed}.bias"])
                weight = np.stack([inits[f"{prefix}.{g}.weight"].T for g in range(G)])
                bias = np.concatenate([inits[f"{prefix}.{g}.bias"] for g in range(G)])
                return GroupedLinearBMM(weight, bias)

            self.df_fc_emb = gl("model.enc.df_fc_emb.0.layers", 32)
            self.enc_lin_in = gl("model.enc.emb_gru.linear_in.0.layers", 16)
            self.enc_lin_out = gl("model.enc.emb_gru.linear_out.0.layers", 16)
            self.erb_lin_in = gl("model.erb_dec.emb_gru.linear_in.0.layers", 16)
            self.erb_lin_out = gl("model.erb_dec.emb_gru.linear_out.0.layers", 16)
            self.df_lin_in = gl("model.df_dec.df_gru.linear_in.0.layers", 8)
            self.df_skip = gl("model.df_dec.df_skip.layers", 16)
            self.df_out = gl("model.df_dec.df_out.0.layers", 16)

            enc_p = ["model.enc.emb_gru.gru.0.grucell"]
            erb_p = ["model.erb_dec.emb_gru.gru.0.grucell", "model.erb_dec.emb_gru.gru.1.grucell"]
            df_p = ["model.df_dec.df_gru.gru.0.grucell", "model.df_dec.df_gru.gru.1.grucell"]

            if self.fixed_t is None:
                self.enc_gru = self._make_gru(enc_p)
                self.erb_gru = self._make_gru(erb_p)
                self.df_gru = self._make_gru(df_p)
            else:
                self.enc_ih, self.enc_hh = self._make_split_gru(enc_p)
                self.erb_ih, self.erb_hh = self._make_split_gru(erb_p)
                self.df_ih, self.df_hh = self._make_split_gru(df_p)

            self.conv3p = self._pw64("onnx::Conv_1454", "onnx::Conv_1455")
            self.convt3_dw, self.convt3_pw = self._dw_pw("model.erb_dec.convt3.0.weight", "onnx::Conv_1457", "onnx::Conv_1458", (1, 1))
            self.conv2p = self._pw64("onnx::Conv_1460", "onnx::Conv_1461")
            self.convt2 = SubpixelConvT2d(
                inits["model.erb_dec.convt2.0.convs.0.weight"],
                inits["model.erb_dec.convt2.0.convs.1.weight"],
                inits["onnx::Conv_1463"],
                inits["onnx::Conv_1464"],
            )
            self.conv1p = self._pw64("onnx::Conv_1466", "onnx::Conv_1467")
            self.convt1 = SubpixelConvT2d(
                inits["model.erb_dec.convt1.0.convs.0.weight"],
                inits["model.erb_dec.convt1.0.convs.1.weight"],
                inits["onnx::Conv_1469"],
                inits["onnx::Conv_1470"],
            )
            self.conv0p = self._pw64("onnx::Conv_1472", "onnx::Conv_1473")
            self.conv0_out = nn.Conv2d(64, 1, (1, 3), padding=(0, 1), bias=True)
            self.conv0_out.weight.data.copy_(torch.from_numpy(inits["onnx::Conv_1475"]))
            self.conv0_out.bias.data.copy_(torch.from_numpy(inits["onnx::Conv_1476"]))

            wp0 = inits["model.df_dec.df_convp.1.convs.0.weight"]
            wp1 = inits["model.df_dec.df_convp.1.convs.1.weight"]
            w_p2 = inits["onnx::Conv_1478"]
            b_p2 = inits["onnx::Conv_1479"]
            if self.pad8:
                wp_pad = np.zeros((16, 32, 5, 1), dtype=np.float32)
                wp_pad[0:5] = wp0
                wp_pad[8:13] = wp1
                wp2_pad = np.zeros((16, 16, 1, 1), dtype=np.float32)
                wp2_pad[:10, 0:5] = w_p2[:, 0:5]
                wp2_pad[:10, 8:13] = w_p2[:, 5:10]
                bp2_pad = np.zeros((16,), dtype=np.float32)
                bp2_pad[:10] = b_p2
                self.df_convp1 = nn.Conv2d(64, 16, (5, 1), groups=2, bias=False)
                self.df_convp1.weight.data.copy_(torch.from_numpy(wp_pad))
                self.df_convp2 = nn.Conv2d(16, 16, (1, 1), bias=True)
                self.df_convp2.weight.data.copy_(torch.from_numpy(wp2_pad))
                self.df_convp2.bias.data.copy_(torch.from_numpy(bp2_pad))
            else:
                self.df_convp1 = nn.Conv2d(64, 10, (5, 1), groups=2, bias=False)
                self.df_convp1.weight.data.copy_(torch.from_numpy(np.concatenate([wp0, wp1], axis=0)))
                self.df_convp2 = nn.Conv2d(10, 10, (1, 1), bias=True)
                self.df_convp2.weight.data.copy_(torch.from_numpy(w_p2))
                self.df_convp2.bias.data.copy_(torch.from_numpy(b_p2))

        def _dw_pw(self, dw_n, pw_n, b_n, stride):
            dw = nn.Conv2d(64, 64, (1, 3), stride=stride, padding=(0, 1), groups=64, bias=False)
            dw.weight.data.copy_(torch.from_numpy(inits[dw_n]))
            pw = nn.Conv2d(64, 64, (1, 1), bias=True)
            pw.weight.data.copy_(torch.from_numpy(inits[pw_n]))
            pw.bias.data.copy_(torch.from_numpy(inits[b_n]))
            return dw, pw

        def _pw64(self, wn, bn):
            c = nn.Conv2d(64, 64, (1, 1), groups=64, bias=True)
            c.weight.data.copy_(torch.from_numpy(inits[wn]))
            c.bias.data.copy_(torch.from_numpy(inits[bn]))
            return c

        def _make_gru(self, prefixes):
            gru = nn.GRU(256, 256, num_layers=len(prefixes), batch_first=False)
            for idx, p in enumerate(prefixes):
                getattr(gru, f"weight_ih_l{idx}").data.copy_(torch.from_numpy(inits[f"{p}.weight_ih"]))
                getattr(gru, f"weight_hh_l{idx}").data.copy_(torch.from_numpy(inits[f"{p}.weight_hh"]))
                getattr(gru, f"bias_ih_l{idx}").data.copy_(torch.from_numpy(inits[f"{p}.bias_ih"]))
                getattr(gru, f"bias_hh_l{idx}").data.copy_(torch.from_numpy(inits[f"{p}.bias_hh"]))
            return gru

        def _make_split_gru(self, prefixes):
            ihs, hhs = nn.ModuleList(), nn.ModuleList()
            for p in prefixes:
                lx = nn.Linear(256, 768, bias=True)
                lh = nn.Linear(256, 768, bias=True)
                lx.weight.data.copy_(torch.from_numpy(inits[f"{p}.weight_ih"]))
                lx.bias.data.copy_(torch.from_numpy(inits[f"{p}.bias_ih"]))
                lh.weight.data.copy_(torch.from_numpy(inits[f"{p}.weight_hh"]))
                lh.bias.data.copy_(torch.from_numpy(inits[f"{p}.bias_hh"]))
                ihs.append(lx)
                hhs.append(lh)
            return ihs, hhs

        def _run_split_gru(self, x_bt, h0, ihs, hhs, B, T):
            cur = x_bt
            h_outs = []
            for l_idx in range(len(ihs)):
                gx_all = ihs[l_idx](cur).view(B, T, 3, 256)
                h = h0[l_idx]
                steps = []
                for t in range(T):
                    gh = hhs[l_idx](h).view(B, 3, 256)
                    gx = gx_all[:, t]
                    r = torch.sigmoid(gx[:, 0] + gh[:, 0])
                    z = torch.sigmoid(gx[:, 1] + gh[:, 1])
                    n_g = torch.tanh(gx[:, 2] + r * gh[:, 2])
                    h = (h - n_g) * z + n_g
                    steps.append(h)
                cur = torch.stack(steps, dim=1).reshape(B * T, 256)
                h_outs.append(h)
            return cur, torch.stack(h_outs, dim=0)

        def forward(
            self, erb_feat, spec_feat, spec_scaled,
            erb_c0_buf, df_c0_buf, h_enc, h_erb, h_df,
            df_convp_buf, mask_spec_buf, coefs_buf, df_spec_buf,
        ):
            B = erb_feat.shape[0]
            T = self.fixed_t if self.fixed_t is not None else erb_feat.shape[2]
            BT = B * T

            erb_in = torch.cat([erb_c0_buf, erb_feat], dim=2)
            erb_c0_buf_out = erb_in[:, :, T : T + 2, :]
            e0 = F.relu(self.erb_conv0(erb_in))
            e1 = F.relu(self.erb_conv1_pw(self.erb_conv1_dw(e0)))
            e2 = F.relu(self.erb_conv2_pw(self.erb_conv2_dw(e1)))
            e3 = F.relu(self.erb_conv3_pw(self.erb_conv3_dw(e2)))

            df_in = torch.cat([df_c0_buf, spec_feat], dim=2)
            df_c0_buf_out = df_in[:, :, T : T + 2, :]
            c0 = F.relu(self.df_conv0(df_in))
            c1 = F.relu(self.df_conv1_pw(self.df_conv1_dw(c0)))

            cemb = F.relu(self.df_fc_emb(c1.permute(0, 2, 3, 1).reshape(BT, 48 * 64)))
            emb = e3.permute(0, 2, 3, 1).reshape(BT, 8 * 64)
            comb = torch.cat([emb, cemb], dim=-1)

            enc_in_bt = F.relu(self.enc_lin_in(comb))
            if self.fixed_t is None:
                enc_out, h_enc_out = self.enc_gru(enc_in_bt.view(B, T, 256).permute(1, 0, 2), h_enc)
                enc_out_bt = enc_out.permute(1, 0, 2).reshape(BT, 256)
            else:
                enc_out_bt, h_enc_out = self._run_split_gru(enc_in_bt, h_enc, self.enc_ih, self.enc_hh, B, T)
            lsnr_emb = F.relu(self.enc_lin_out(enc_out_bt))

            erb_gin_bt = F.relu(self.erb_lin_in(lsnr_emb))
            if self.fixed_t is None:
                erb_gout, h_erb_out = self.erb_gru(erb_gin_bt.view(B, T, 256).permute(1, 0, 2), h_erb)
                erb_gout_bt = erb_gout.permute(1, 0, 2).reshape(BT, 256)
            else:
                erb_gout_bt, h_erb_out = self._run_split_gru(erb_gin_bt, h_erb, self.erb_ih, self.erb_hh, B, T)
            erb_emb = F.relu(self.erb_lin_out(erb_gout_bt))
            d3_in = erb_emb.view(B, T, 8, 64).permute(0, 3, 1, 2)

            d3 = F.relu(self.convt3_pw(self.convt3_dw(F.relu(self.conv3p(e3)) + d3_in)))
            d2 = self.convt2(F.relu(self.conv2p(e2)) + d3)
            d1 = self.convt1(F.relu(self.conv1p(e1)) + d2)
            m_erb = torch.sigmoid(self.conv0_out(F.relu(self.conv0p(e0)) + d1))
            mask = torch.matmul(m_erb.squeeze(1), self.erb_inv_fb).unsqueeze(-1)

            spec_cat = torch.cat([mask_spec_buf, spec_scaled], dim=1)
            spec_delayed = spec_cat[:, :T, :, :]
            mask_spec_buf_out = spec_cat[:, T : T + 2, :, :]
            spec_masked = spec_delayed * mask

            df_gin_bt = F.relu(self.df_lin_in(lsnr_emb))
            if self.fixed_t is None:
                df_gout, h_df_out = self.df_gru(df_gin_bt.view(B, T, 256).permute(1, 0, 2), h_df)
                df_gout_bt = df_gout.permute(1, 0, 2).reshape(BT, 256)
            else:
                df_gout_bt, h_df_out = self._run_split_gru(df_gin_bt, h_df, self.df_ih, self.df_hh, B, T)
            df_hidden = df_gout_bt + self.df_skip(lsnr_emb)
            df_fc = torch.tanh(self.df_out(df_hidden)).view(B, T, 96, 10)

            convp_in = torch.cat([df_convp_buf, c0], dim=2)
            df_convp_buf_out = convp_in[:, :, T : T + 4, :]
            cp_raw = F.relu(self.df_convp2(self.df_convp1(convp_in)))
            if self.pad8:
                cp_raw = cp_raw[:, :10, :, :]
            convp = cp_raw.permute(0, 2, 3, 1)
            coefs_cur = (df_fc + convp).view(B, T, 96, 5, 2)

            coefs_cat = torch.cat([coefs_buf, coefs_cur], dim=1)
            coefs_del = coefs_cat[:, :T, :, :, :]
            coefs_buf_out = coefs_cat[:, T : T + 2, :, :, :]

            df_spec_cat = torch.cat([df_spec_buf, spec_masked], dim=1)
            df_spec_buf_out = df_spec_cat[:, T : T + 4, :, :]
            low_cat = df_spec_cat[:, :, :96, :]
            w_taps = torch.stack([low_cat[:, i : i + T, :, :] for i in range(5)], dim=3)
            sr_x, si_x = w_taps[..., 0], w_taps[..., 1]
            cr, ci = coefs_del[..., 0], coefs_del[..., 1]
            out_r = (sr_x * cr - si_x * ci).sum(dim=3)
            out_i = (sr_x * ci + si_x * cr).sum(dim=3)
            out_low = torch.stack([out_r, out_i], dim=-1)
            out_high = df_spec_cat[:, 2 : 2 + T, 96:, :]
            spec_e = torch.cat([out_low, out_high], dim=2) * 320.0

            return (
                spec_e,
                erb_c0_buf_out, df_c0_buf_out, h_enc_out, h_erb_out, h_df_out,
                df_convp_buf_out, mask_spec_buf_out, coefs_buf_out, df_spec_buf_out,
            )

    core = BatchedDPDFNetCore().eval()
    B_dummy = 2
    T_dummy = fixed_t_qint8 if fixed_t_qint8 is not None else 5
    dummy = (
        torch.randn(B_dummy, 1, T_dummy, 32),
        torch.randn(B_dummy, 2, T_dummy, 96),
        torch.randn(B_dummy, T_dummy, 161, 2),
        torch.zeros(B_dummy, 1, 2, 32),
        torch.zeros(B_dummy, 2, 2, 96),
        torch.zeros(1, B_dummy, 256),
        torch.zeros(2, B_dummy, 256),
        torch.zeros(2, B_dummy, 256),
        torch.zeros(B_dummy, 64, 4, 96),
        torch.zeros(B_dummy, 2, 161, 2),
        torch.zeros(B_dummy, 2, 96, 5, 2),
        torch.zeros(B_dummy, 4, 161, 2),
    )
    in_names = [
        "erb_feat", "spec_feat", "spec_scaled",
        "erb_c0_buf", "df_c0_buf", "h_enc", "h_erb", "h_df",
        "df_convp_buf", "mask_spec_buf", "coefs_buf", "df_spec_buf",
    ]
    out_names = [
        "spec_e",
        "erb_c0_buf_out", "df_c0_buf_out", "h_enc_out", "h_erb_out", "h_df_out",
        "df_convp_buf_out", "mask_spec_buf_out", "coefs_buf_out", "df_spec_buf_out",
    ]
    if fixed_t_qint8 is None:
        dyn = {
            "erb_feat": {0: "B", 2: "T"},
            "spec_feat": {0: "B", 2: "T"},
            "spec_scaled": {0: "B", 1: "T"},
            "spec_e": {0: "B", 1: "T"},
            "erb_c0_buf": {0: "B"}, "erb_c0_buf_out": {0: "B"},
            "df_c0_buf": {0: "B"}, "df_c0_buf_out": {0: "B"},
            "h_enc": {1: "B"}, "h_enc_out": {1: "B"},
            "h_erb": {1: "B"}, "h_erb_out": {1: "B"},
            "h_df": {1: "B"}, "h_df_out": {1: "B"},
            "df_convp_buf": {0: "B"}, "df_convp_buf_out": {0: "B"},
            "mask_spec_buf": {0: "B"}, "mask_spec_buf_out": {0: "B"},
            "coefs_buf": {0: "B"}, "coefs_buf_out": {0: "B"},
            "df_spec_buf": {0: "B"}, "df_spec_buf_out": {0: "B"},
        }
    else:
        dyn = {name: {0: "B"} for name in in_names + out_names}
        dyn["h_enc"] = {1: "B"}; dyn["h_enc_out"] = {1: "B"}
        dyn["h_erb"] = {1: "B"}; dyn["h_erb_out"] = {1: "B"}
        dyn["h_df"] = {1: "B"}; dyn["h_df_out"] = {1: "B"}

    raw_export = dst_path if fixed_t_qint8 is None else dst_path.with_suffix(".tmp_bt_fp32.onnx")
    tmp_mm = dst_path.with_suffix(".tmp_bt_mm.onnx")
    try:
        torch.onnx.export(
            core, dummy, str(raw_export),
            input_names=in_names, output_names=out_names,
            dynamic_axes=dyn, opset_version=17, dynamo=False,
        )
        if fixed_t_qint8 is not None:
            m_raw = onnx.load(str(raw_export))
            m_mm, mm_names = _gemms_to_matmul_add(m_raw)
            onnx.save(m_mm, str(tmp_mm))
            quantize_dynamic(
                str(tmp_mm), str(dst_path),
                op_types_to_quantize=["MatMul"],
                nodes_to_quantize=mm_names,
                per_channel=True,
                weight_type=QuantType.QInt8,
            )

        # Attach self-contained metadata (including base64-encoded float32 erb_fb) so runtime needs ONLY onnxruntime + numpy
        final_m = onnx.load(str(dst_path))
        erb_fb_b64 = base64.b64encode(inits["model.erb_fb"].astype("<f4").tobytes()).decode("ascii")
        meta_out = dict(orig_meta)
        meta_out["fast_dpdfnet_format"] = "seq_bt_v1"
        meta_out["fast_dpdfnet_fixed_t"] = "" if fixed_t_qint8 is None else str(fixed_t_qint8)
        meta_out["erb_fb_f32_b64"] = erb_fb_b64
        del final_m.metadata_props[:]
        for k, v in meta_out.items():
            p = final_m.metadata_props.add()
            p.key = k
            p.value = str(v)
        onnx.save(final_m, str(dst_path))
    finally:
        if raw_export != dst_path:
            raw_export.unlink(missing_ok=True)
        tmp_mm.unlink(missing_ok=True)

    return dst_path
