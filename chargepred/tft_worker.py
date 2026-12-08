"""Torch subprocess that trains and applies the TFT benchmark for one fold.

Called by chargepred.tft.run_cv:
    python tft_worker.py in.npz out.npz '<json config>'
Inputs are C-rate profiles on a 101-point SOC grid, observation masks and static inputs
[SOC_0, c_max, temperature, capacity]. Output is the median (Q50) C-rate profile.
"""
import json
import sys

import numpy as np
import torch
import torch.nn as nn

GRID = 101
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]
Q50 = QUANTILES.index(0.5)


class Cfg:
    def __init__(self, p):
        self.STATE_SIZE = int(p.get('state_size', 32))
        self.LSTM_LAYERS = int(p.get('lstm_layers', 1))
        self.MHA_LAYERS = int(p.get('mha_layers', 1))
        self.NUM_HEADS = int(p.get('num_heads', 4))
        self.DROPOUT = float(p.get('dropout', 0.1))
        self.BATCH_SIZE = int(p.get('batch_size', 64))
        self.MAX_LR = float(p.get('max_lr', 1e-3))
        self.EPOCHS = int(p.get('epochs', 100))
        self.GRAD_CLIP = float(p.get('grad_clip', 1.0))
        self.KNOWN_RATIO_MIN = float(p.get('known_ratio_min', 0.10))
        self.KNOWN_RATIO_MAX = float(p.get('known_ratio_max', 0.99))
        self.ALPHA = float(p.get('alpha', 0.1))
        self.PATIENCE = int(p.get('patience', 20))
        self.N_KNOWN = int(p.get('n_known', 1))
        self.NUM_QUANTILES = len(QUANTILES)
        self.NUM_STATIC_NUMERIC = 4
        self.CONNECTOR_TYPE_NUM_EMBEDDINGS = 1
        self.CONNECTOR_TYPE_EMBED_DIM = 8
        self.NUM_TS_FEATURES = 3
        self.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class GatedLinearUnit(nn.Module):
    def __init__(self, isz, osz):
        super().__init__()
        self.fc = nn.Linear(isz, osz * 2)

    def forward(self, x):
        v, g = self.fc(x).chunk(2, dim=-1)
        return v * torch.sigmoid(g)


class GRN(nn.Module):
    def __init__(self, isz, hsz, osz=None, csz=None, dropout=0.1):
        super().__init__()
        osz = osz or hsz
        self.fc1 = nn.Linear(isz, hsz)
        self.fc_context = nn.Linear(csz, hsz, bias=False) if csz else None
        self.elu = nn.ELU()
        self.glu = GatedLinearUnit(hsz, osz)
        self.layer_norm = nn.LayerNorm(osz)
        self.dropout = nn.Dropout(dropout)
        self.residual_proj = (nn.Linear(isz, osz, bias=False)
                              if isz != osz else nn.Identity())

    def forward(self, x, context=None):
        residual = self.residual_proj(x)
        h = self.fc1(x)
        if context is not None and self.fc_context is not None:
            h = h + self.fc_context(context)
        h = self.dropout(self.elu(h))
        h = self.glu(h)
        merged = torch.clamp(h + residual, min=-1e4, max=1e4)
        return self.layer_norm(merged)


class VariableSelectionNetwork(nn.Module):
    def __init__(self, num_features, state_size, context_size=None, dropout=0.1):
        super().__init__()
        self.num_features = num_features
        self.feature_grns = nn.ModuleList([
            GRN(state_size, state_size, dropout=dropout) for _ in range(num_features)])
        self.weight_grn = GRN(num_features * state_size, state_size,
                              osz=num_features, csz=context_size, dropout=dropout)

    def forward(self, feature_list, context=None):
        processed = [grn(f) for grn, f in zip(self.feature_grns, feature_list)]
        concatenated = torch.cat(feature_list, dim=-1)
        if context is not None and self.weight_grn.fc_context is not None:
            ctx = (context.unsqueeze(1).expand(-1, concatenated.shape[1], -1)
                   if concatenated.dim() == 3 else context)
            weights = self.weight_grn(concatenated, ctx)
        else:
            weights = self.weight_grn(concatenated)
        weights = torch.softmax(weights, dim=-1)
        stacked = torch.stack(processed, dim=-1)
        return (stacked * weights.unsqueeze(-2)).sum(-1), weights


class InterpretableMultiHeadAttention(nn.Module):
    def __init__(self, state_size, num_heads, dropout=0.1):
        super().__init__()
        assert state_size % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = state_size // num_heads
        self.scale = (self.head_dim) ** 0.5
        self.W_q = nn.ModuleList([nn.Linear(state_size, self.head_dim, bias=False)
                                  for _ in range(num_heads)])
        self.W_k = nn.ModuleList([nn.Linear(state_size, self.head_dim, bias=False)
                                  for _ in range(num_heads)])
        self.W_v = nn.Linear(state_size, self.head_dim, bias=False)
        self.W_out = nn.Linear(self.head_dim, state_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        B, T, _ = x.shape
        causal = torch.triu(torch.full((T, T), -1e9, device=x.device, dtype=x.dtype),
                            diagonal=1)
        V = self.W_v(x)
        heads = []
        for W_q, W_k in zip(self.W_q, self.W_k):
            Q, K = W_q(x), W_k(x)
            scores = torch.bmm(Q, K.transpose(1, 2)) / self.scale + causal
            if key_padding_mask is not None:
                pad = (key_padding_mask == 0).unsqueeze(1)
                scores = scores.masked_fill(pad, -1e9)
            scores = torch.clamp(scores, min=-1e9, max=1e9)
            attn = torch.softmax(scores, dim=-1)
            attn = torch.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0)
            attn = self.dropout(attn)
            heads.append(torch.bmm(attn, V))
        out = torch.stack(heads, dim=0).mean(dim=0)
        return self.W_out(out)


class ChargingProfileTFT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        D = cfg.STATE_SIZE
        self.static_numeric_projs = nn.ModuleList(
            [nn.Linear(1, D) for _ in range(cfg.NUM_STATIC_NUMERIC)])
        self.connector_type_embed = nn.Embedding(
            cfg.CONNECTOR_TYPE_NUM_EMBEDDINGS + 1, cfg.CONNECTOR_TYPE_EMBED_DIM)
        self.cat_proj = nn.Linear(cfg.CONNECTOR_TYPE_EMBED_DIM, D)
        self.ts_projs = nn.ModuleList([nn.Linear(1, D) for _ in range(cfg.NUM_TS_FEATURES)])
        self.static_vsn = VariableSelectionNetwork(
            cfg.NUM_STATIC_NUMERIC + 1, D, dropout=cfg.DROPOUT)
        self.ctx_grn_s = GRN(D, D, dropout=cfg.DROPOUT)
        self.ctx_grn_h = GRN(D, D, dropout=cfg.DROPOUT)
        self.ctx_grn_e = GRN(D, D, dropout=cfg.DROPOUT)
        self.ctx_grn_c = GRN(D, D, dropout=cfg.DROPOUT)
        self.temporal_vsn = VariableSelectionNetwork(
            cfg.NUM_TS_FEATURES, D, context_size=D, dropout=cfg.DROPOUT)
        self.lstm = nn.LSTM(D, D, num_layers=cfg.LSTM_LAYERS, batch_first=True,
                            dropout=cfg.DROPOUT if cfg.LSTM_LAYERS > 1 else 0.0)
        self.lstm_h0_proj = nn.Linear(D, cfg.LSTM_LAYERS * D)
        self.lstm_c0_proj = nn.Linear(D, cfg.LSTM_LAYERS * D)
        self.lstm_post_glu = GatedLinearUnit(D, D)
        self.lstm_post_norm = nn.LayerNorm(D)
        self.enrichment_grn = GRN(D, D, csz=D, dropout=cfg.DROPOUT)
        self.attn_layers = nn.ModuleList([
            InterpretableMultiHeadAttention(D, cfg.NUM_HEADS, cfg.DROPOUT)
            for _ in range(cfg.MHA_LAYERS)])
        self.attn_post_grns = nn.ModuleList(
            [GRN(D, D, dropout=cfg.DROPOUT) for _ in range(cfg.MHA_LAYERS)])
        self.attn_norms = nn.ModuleList(
            [nn.LayerNorm(D) for _ in range(cfg.MHA_LAYERS)])
        self.output_head = nn.Linear(D, cfg.NUM_QUANTILES)
        self._init_weights()

    def _init_weights(self):
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                gain = 0.01 if ('lstm_h0_proj' in name or 'lstm_c0_proj' in name) else 0.1
                nn.init.xavier_uniform_(m.weight, gain=gain)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for pn, param in m.named_parameters():
                    if 'weight_ih' in pn:
                        nn.init.xavier_uniform_(param, gain=0.1)
                    elif 'weight_hh' in pn:
                        nn.init.orthogonal_(param, gain=0.1)
                    elif 'bias' in pn:
                        nn.init.zeros_(param)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)

    def _encode_static(self, static_numeric, static_categorical):
        numeric = [proj(static_numeric[:, i:i + 1])
                   for i, proj in enumerate(self.static_numeric_projs)]
        cat = self.cat_proj(self.connector_type_embed(static_categorical[:, 0]))
        out, _ = self.static_vsn(numeric + [cat])
        return out

    def forward(self, masked_ts, static_numeric, static_categorical, m_pad):
        B, T, _ = masked_ts.shape
        D, L = self.cfg.STATE_SIZE, self.cfg.LSTM_LAYERS
        static_emb = self._encode_static(static_numeric, static_categorical)
        c_s, c_h = self.ctx_grn_s(static_emb), self.ctx_grn_h(static_emb)
        c_e, c_c = self.ctx_grn_e(static_emb), self.ctx_grn_c(static_emb)
        ts_embs = [self.ts_projs[i](masked_ts[:, :, i:i + 1])
                   for i in range(self.cfg.NUM_TS_FEATURES)]
        temporal_emb, _ = self.temporal_vsn(ts_embs, context=c_e)
        h0 = torch.tanh(self.lstm_h0_proj(c_h)).view(B, L, D).permute(1, 0, 2).contiguous()
        c0 = torch.tanh(self.lstm_c0_proj(c_s)).view(B, L, D).permute(1, 0, 2).contiguous()
        lstm_out, _ = self.lstm(temporal_emb, (h0, c0))
        lstm_glu = self.lstm_post_glu(lstm_out)
        lstm_out = self.lstm_post_norm(
            torch.clamp(lstm_glu + temporal_emb, min=-1e4, max=1e4))
        enriched = self.enrichment_grn(lstm_out, context=c_c.unsqueeze(1).expand(-1, T, -1))
        for attn, post, norm in zip(self.attn_layers, self.attn_post_grns, self.attn_norms):
            a = attn(enriched, key_padding_mask=m_pad)
            enriched = norm(torch.clamp(post(a) + enriched, min=-1e4, max=1e4))
        return self.output_head(enriched)


def quantile_loss(y_pred, y_true, combined_mask):
    norm = combined_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
    total = torch.tensor(0.0, device=y_pred.device)
    for i, q in enumerate(QUANTILES):
        err = y_true - y_pred[:, :, i]
        lq = torch.where(err >= 0, q * err, (q - 1.0) * err)
        total = total + ((combined_mask * lq).sum(dim=-1) / norm.squeeze(-1)).mean()
    return total


def _minmax(v, lo, hi):
    d = hi - lo
    return np.clip((v - lo) / d, 0.0, 1.0) if abs(d) > 1e-8 else np.full_like(v, 0.5)


def _bounds(S):
    b = []
    for j in range(S.shape[1]):
        lo, hi = float(S[:, j].min()), float(S[:, j].max())
        if abs(hi - lo) < 1e-6:
            hi = lo + 1.0
        b.append((lo, hi))
    return b


def _static_norm(S, bounds):
    out = np.empty_like(S, dtype=np.float32)
    for j, (lo, hi) in enumerate(bounds):
        out[:, j] = _minmax(S[:, j].astype(float), lo, hi)
    return out


_SOC = (np.arange(GRID, dtype=np.float32) / 100.0)


def _past_ts(X, M, connector):
    pn = X / np.maximum(connector[:, None], 1e-6)
    pn = np.clip(np.nan_to_num(pn, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 5.0)
    soc = np.broadcast_to(_SOC, X.shape)
    return np.stack([soc, pn.astype(np.float32), M.astype(np.float32)], axis=-1)


def _safe_m_pad(m):
    out = m.clone()
    zero = (m.sum(dim=-1) == 0)
    if zero.any():
        out[zero, 0] = 1.0
    return out


def _mask_random(past_ts, cfg, rng):
    masked = past_ts.copy()
    combined = np.zeros((len(past_ts), GRID), np.float32)
    for i in range(len(past_ts)):
        m_pad = past_ts[i, :, 2]
        valid = np.where(m_pad > 0)[0]
        if len(valid) < 2:
            combined[i] = m_pad
            continue
        ratio = rng.uniform(cfg.KNOWN_RATIO_MIN, cfg.KNOWN_RATIO_MAX)
        nk = max(1, int(len(valid) * ratio))
        known, hidden = valid[:nk], valid[nk:]
        m_train = np.zeros(GRID, np.float32)
        m_hidden = np.zeros(GRID, np.float32)
        m_train[known] = 1.0
        m_hidden[hidden] = 1.0
        masked[i, hidden, 1] = 0.0
        masked[i, :, 2] = m_train
        combined[i] = m_pad * (m_hidden + cfg.ALPHA * m_train)
    return masked, combined


def _mask_nknown(past_ts, cfg):
    masked = past_ts.copy()
    combined = np.zeros((len(past_ts), GRID), np.float32)
    for i in range(len(past_ts)):
        m_pad = past_ts[i, :, 2]
        valid = np.where(m_pad > 0)[0]
        if len(valid) == 0:
            continue
        nk = min(cfg.N_KNOWN, len(valid))
        known, hidden = valid[:nk], valid[nk:]
        m_train = np.zeros(GRID, np.float32)
        m_hidden = np.zeros(GRID, np.float32)
        m_train[known] = 1.0
        m_hidden[hidden] = 1.0
        masked[i, hidden, 1] = 0.0
        masked[i, :, 2] = m_train
        combined[i] = m_pad * (m_hidden + cfg.ALPHA * m_train)
    return masked, combined


def _forward_loss(model, masked, statics, m_pad, y_true, combined, device):
    mt = torch.tensor(masked, dtype=torch.float32, device=device)
    sn = torch.tensor(statics, dtype=torch.float32, device=device)
    sc = torch.zeros(len(masked), 1, dtype=torch.long, device=device)
    mp = _safe_m_pad(torch.tensor(m_pad, dtype=torch.float32, device=device))
    yt = torch.tensor(y_true, dtype=torch.float32, device=device)
    cm = torch.tensor(combined, dtype=torch.float32, device=device)
    return quantile_loss(model(mt, sn, sc, mp), yt, cm)


def main():
    d = np.load(sys.argv[1])
    P = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    cfg = Cfg(P)
    seed = int(P.get('seed', 42))
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = cfg.DEVICE

    Xtr, Mtr, Str, Vtr = d['Xtr'], d['Mtr'], d['Str'], d['Vtr'].astype(bool)
    Xva, Mva, Sva = d['Xva'], d['Mva'], d['Sva']

    # inner validation split of the training fold for early stopping
    itr = ~Vtr
    iva = Vtr
    if iva.sum() == 0 or itr.sum() == 0:
        itr = np.ones(len(Xtr), bool)
        iva = np.zeros(len(Xtr), bool)

    bounds = _bounds(Str[itr])
    conn_tr = Str[:, 1]
    past_tr = _past_ts(Xtr, Mtr, conn_tr)
    stat_tr = _static_norm(Str, bounds)

    tr_idx = np.where(itr)[0]
    va_idx = np.where(iva)[0]
    rng = np.random.RandomState(seed)

    model = ChargingProfileTFT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.MAX_LR, weight_decay=1e-4)
    n_batches = max(1, int(np.ceil(len(tr_idx) / cfg.BATCH_SIZE)))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.MAX_LR, steps_per_epoch=n_batches,
        epochs=cfg.EPOCHS, pct_start=0.1)

    best, best_sd, bad = np.inf, None, 0
    has_val = len(va_idx) > 0
    for ep in range(cfg.EPOCHS):
        model.train()
        order = tr_idx.copy()
        rng.shuffle(order)
        for bs in range(0, len(order), cfg.BATCH_SIZE):
            bi = order[bs:bs + cfg.BATCH_SIZE]
            masked, combined = _mask_random(past_tr[bi], cfg, rng)
            opt.zero_grad()
            loss = _forward_loss(model, masked, stat_tr[bi], past_tr[bi, :, 2],
                                 past_tr[bi, :, 1], combined, device)
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            opt.step()
            sched.step()

        if not has_val:
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            continue
        model.eval()
        with torch.no_grad():
            masked, combined = _mask_nknown(past_tr[va_idx], cfg)
            vl = float(_forward_loss(model, masked, stat_tr[va_idx],
                                     past_tr[va_idx, :, 2], past_tr[va_idx, :, 1],
                                     combined, device))
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= cfg.PATIENCE:
            break

    if best_sd is not None:
        model.load_state_dict(best_sd)

    # inference with the first n_known power points observed
    model.eval()
    conn_va = Sva[:, 1]
    past_va = _past_ts(Xva, Mva, conn_va)
    stat_va = _static_norm(Sva, bounds)
    masked, _ = _mask_nknown(past_va, cfg)
    with torch.no_grad():
        mt = torch.tensor(masked, dtype=torch.float32, device=device)
        sn = torch.tensor(stat_va, dtype=torch.float32, device=device)
        sc = torch.zeros(len(masked), 1, dtype=torch.long, device=device)
        mp = _safe_m_pad(torch.tensor(past_va[:, :, 2], dtype=torch.float32, device=device))
        q = model(mt, sn, sc, mp).cpu().numpy()
    q50 = np.clip(q[:, :, Q50], 0.0, None) * conn_va[:, None]
    np.savez(sys.argv[2], pred=q50.astype(np.float32))


if __name__ == '__main__':
    main()
