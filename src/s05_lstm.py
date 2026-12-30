"""Step 5 - I trained an LSTM (neural network) on all 50,000 series.

I added it because I wanted to compare the other models with a deep learning one.

The model reads the last 28 days (demand, promotion, discount, stockout hours, holiday and
weekday). Then I gave it what is already known about the next 7 days (promotion, discount,
holiday, weekday), the size of the series and its category. It forecasts all 7 days at once.
I used absolute error in real units as the loss because it matches WAPE.

Output: data/processed/preds/{fold}__lstm.npy (50,000 x 7)
"""
import time

import numpy as np
import torch
import torch.nn as nn

from config import FOLDS, HORIZON, PROCESSED, SEED
from panel import load_panel, origin_index

# I used 28 days because it is 4 full weeks, so the model can see the weekly pattern.
L = 28
PRED = PROCESSED / "preds"
torch.set_num_threads(4)


class Net(nn.Module):
    """I kept the network small because it has to train on a CPU."""

    def __init__(self, n_cat, hidden=64):
        super().__init__()
        # 7 inputs per day: demand, promotion, discount, stockout hours, holiday and 2 for the weekday.
        self.lstm = nn.LSTM(7, hidden, batch_first=True)
        # I turned each category into 8 learned numbers, because the category code itself has no meaning.
        self.emb = nn.Embedding(n_cat, 8)
        self.head = nn.Sequential(nn.Linear(hidden + 5 * HORIZON + 1 + 8, 128), nn.ReLU(),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, HORIZON))

    def forward(self, seq, fut, lvl, cat):
        _, (h, _) = self.lstm(seq)
        # I joined the summary of the past with what I know about the next 7 days.
        z = torch.cat([h[-1], fut.flatten(1), lvl[:, None], self.emb(cat)], 1)
        # I used softplus because it keeps the forecast above zero.
        return nn.functional.softplus(self.head(z))


class Batcher:
    """I built the training batches when they are needed, because all of them together would take too much memory."""

    def __init__(self, P, y):
        self.y = y.astype(np.float32)
        self.promo, self.disc = P["promo"].astype(np.float32), P["discount"].astype(np.float32)
        self.so = (P["so_hours"] / 16).astype(np.float32)
        D = y.shape[1]
        dow = ((P["dates"].astype("datetime64[D]").view("int64") + 3) % 7).astype(np.float32)
        # I wrote the weekday as sine and cosine because then Sunday and Monday are close to each other.
        self.cal = np.stack([np.broadcast_to(P["holiday"], (D,)), np.sin(2 * np.pi * dow / 7),
                             np.cos(2 * np.pi * dow / 7)], 1).astype(np.float32)  # (D,3)
        self.cat = P["third_category_id"].astype(np.int64)

    def get(self, s, o, with_target=True):
        w = o[:, None] + np.arange(-L + 1, 1)[None]           # the last 28 days
        f = o[:, None] + np.arange(1, HORIZON + 1)[None]      # the next 7 days
        ys = self.y[s[:, None], w]
        # I divided by the 28-day average in order to put small and big sellers on the same scale.
        scale = ys.mean(1) + 0.05
        seq = np.stack([ys / scale[:, None], self.promo[s[:, None], w], self.disc[s[:, None], w],
                        self.so[s[:, None], w]], 2)
        seq = np.concatenate([seq, self.cal[w]], 2)
        fut = np.concatenate([np.stack([self.promo[s[:, None], f], self.disc[s[:, None], f]], 2), self.cal[f]], 2)
        out = [torch.from_numpy(seq), torch.from_numpy(fut), torch.from_numpy(np.log(scale)),
               torch.from_numpy(self.cat[s]), torch.from_numpy(scale)]
        if with_target:
            out.append(torch.from_numpy(self.y[s[:, None], f]))
        return out


def train_fold(P, y, O, rng):
    """I trained the model for one fold and kept the best version of it."""
    B = Batcher(P, y)
    S = B.y.shape[0]
    model = Net(int(B.cat.max()) + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    origins = np.arange(L - 1, O - 2 * HORIZON + 1)           # I left out the last week because I use it to decide when to stop
    val_s, val_o = np.arange(S), np.full(S, O - HORIZON)      # I check the error on the last known week
    best, best_state, bad = np.inf, None, 0
    # I cut the learning rate in half when the error stops going down, in order to improve in smaller steps.
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    for epoch in range(25):
        t0 = time.time()
        model.train()
        # I took 600,000 random examples per round because using all of them would take too long.
        n = 600_000
        s_idx, o_idx = rng.integers(0, S, n), rng.choice(origins, n)
        for i in range(0, n, 1024):
            seq, fut, lvl, cat, scale, yt = B.get(s_idx[i:i + 1024], o_idx[i:i + 1024])
            pred = model(seq, fut, lvl, cat) * scale[:, None]
            # This loss is the WAPE of the batch.
            loss = (pred - yt).abs().sum() / yt.abs().sum().clamp(min=1e-3)
            # I limited the size of each update in order to keep the training stable.
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        p, yv = predict(model, B, val_s, val_o, with_target=True)
        v = np.abs(p - yv).sum() / yv.sum()
        sched.step(v)
        print(f"  epoch {epoch}: early-stop WAPE {v:.4f} ({time.time() - t0:.0f}s)", flush=True)
        # I saved the model only when it got better, and I stopped after 4 rounds with no improvement,
        # because training longer would only overfit.
        if v < best - 1e-4:
            best, best_state, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 4:
                break
    model.load_state_dict(best_state)
    # I trained a little more with the last week included, because the most recent days matter the most.
    recent = np.arange(L - 1, O - HORIZON + 1)
    for g in opt.param_groups:
        g["lr"] = 5e-4
    s_idx, o_idx = rng.integers(0, S, 200_000), rng.choice(recent, 200_000)
    for i in range(0, len(s_idx), 1024):
        seq, fut, lvl, cat, scale, yt = B.get(s_idx[i:i + 1024], o_idx[i:i + 1024])
        loss = (model(seq, fut, lvl, cat) * scale[:, None] - yt).abs().sum() / yt.abs().sum().clamp(min=1e-3)
        opt.zero_grad(); loss.backward(); opt.step()
    return model, B


@torch.no_grad()
def predict(model, B, s, o, with_target=False):
    """I predicted in parts of 8192 in order to not run out of memory."""
    model.eval()
    ps, ys = [], []
    for i in range(0, len(s), 8192):
        out = B.get(s[i:i + 8192], o[i:i + 8192], with_target=with_target)
        seq, fut, lvl, cat, scale = out[:5]
        ps.append((model(seq, fut, lvl, cat) * scale[:, None]).numpy())
        if with_target:
            ys.append(out[5].numpy())
    return (np.concatenate(ps), np.concatenate(ys)) if with_target else np.concatenate(ps)


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    P = load_panel()
    S = len(P["store_id"])
    for fold, o_str in FOLDS.items():
        O = origin_index(P, o_str)
        print(f"[{fold}] origin {o_str}", flush=True)
        model, B = train_fold(P, P[f"y_corr_{fold}"], O, rng)
        # I forecast every series from the start day of this fold.
        p = predict(model, B, np.arange(S), np.full(S, O))
        np.save(PRED / f"{fold}__lstm.npy", p.astype(np.float32))


if __name__ == "__main__":
    main()
