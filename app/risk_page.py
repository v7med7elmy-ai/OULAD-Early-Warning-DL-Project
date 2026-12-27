"""Model definitions, checkpoint loading, and Early Warning inference for Streamlit GUI."""
import glob
import os
import sys
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

# Works seamlessly on Kaggle (/kaggle/input) or locally (./data or OULAD_DATA_DIR env var)
DATA_ROOT = os.environ.get(
    "OULAD_DATA_DIR",
    "/kaggle/input" if os.path.exists("/kaggle/input") else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data")),
)


def find(name):
    hits = sorted(glob.glob(os.path.join(DATA_ROOT, "**", name), recursive=True))
    if not hits:
        # Also check repo-level shared/ and results/ folders when running locally
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        hits = sorted(glob.glob(os.path.join(repo_root, "**", name), recursive=True))
    return hits[0] if hits else None


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(40 * 18 + 49, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, xs, xt, mask):
        return self.net(torch.cat([xs.flatten(1), xt], 1)).squeeze(1)


class RNNModel(nn.Module):
    def __init__(self, kind, bi=False):
        super().__init__()
        self.kind, self.bi = kind, bi
        self.rnn = (nn.GRU if kind == "GRU" else nn.LSTM)(
            18, 64, batch_first=True, bidirectional=bi
        )
        self.head = nn.Sequential(
            nn.Linear((128 if bi else 64) + 49, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, xs, xt, mask):
        packed = pack_padded_sequence(
            xs, mask.sum(1).clamp(min=1).cpu(), batch_first=True, enforce_sorted=False
        )
        _, h = self.rnn(packed)
        if self.kind == "LSTM":
            h = h[0]
        last = torch.cat([h[-2], h[-1]], 1) if self.bi else h[-1]
        return self.head(torch.cat([last, xt], 1)).squeeze(1)


class ConvBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv = nn.Conv1d(i, o, 3, padding=1)
        self.act, self.bn, self.drop = nn.ReLU(), nn.BatchNorm1d(o), nn.Dropout(0.3)

    def forward(self, x, m):
        return self.drop(self.bn(self.act(self.conv(x)))) * m


class CNNHybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1, self.block2 = ConvBlock(18, 64), ConvBlock(64, 64)
        self.static = nn.Sequential(nn.Linear(49, 64), nn.ReLU(), nn.Dropout(0.3))
        self.head = nn.Sequential(
            nn.Linear(192, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1)
        )

    def forward(self, xs, xt, mask):
        mask = mask.bool()
        m = mask.unsqueeze(1).float()
        h = self.block2(self.block1(xs.transpose(1, 2) * m, m), m)
        hmax = h.masked_fill(~mask.unsqueeze(1), -1e9).max(2).values
        hmax = torch.where(mask.any(1, keepdim=True), hmax, torch.zeros_like(hmax))
        hmean = (h * m).sum(2) / m.sum(2).clamp(min=1)
        return self.head(torch.cat([hmax, hmean, self.static(xt)], 1)).squeeze(-1)


class MLPLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.static_net = nn.Sequential(
            nn.Linear(49, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 64), nn.ReLU()
        )
        self.lstm = nn.LSTM(18, 64, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1)
        )

    def forward(self, xs, xt, mask):
        s = self.static_net(xt)
        packed = pack_padded_sequence(
            xs, mask.sum(1).clamp(min=1).cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h, _) = self.lstm(packed)
        return self.head(torch.cat([s, h[-1]], 1)).squeeze(-1)


BUILD = {
    "MLP": MLP,
    "GRU": lambda: RNNModel("GRU"),
    "LSTM": lambda: RNNModel("LSTM"),
    "Bi-GRU": lambda: RNNModel("GRU", True),
    "CNNHybrid": CNNHybrid,
    "MLPLSTM": MLPLSTM,
}


@st.cache_data
def results():
    candidates = [
        find("all_weeks_individual.csv") or find("team2_all_weeks_individual.csv"),
        find("team3_all_weeks_individual.csv"),
    ]
    return pd.concat([pd.read_csv(f) for f in candidates if f])


@st.cache_data(show_spinner="Reading student features...")
def records(sid, week):
    train_pt = find("train.pt")
    ds_py = find("dataset.py")
    if not train_pt or not ds_py:
        st.error("Team 1 processed tensors (train.pt / dataset.py) not found.")
        st.stop()
    data_folder = os.path.dirname(train_pt)
    sys.path.insert(0, os.path.dirname(ds_py))
    from dataset import get_dataloaders

    out = []
    for split, loader in zip(
        ["training", "validation", "test"], get_dataloaders(data_folder, max_week=week)
    ):
        for b in loader:
            for i in (b["id_student"] == sid).nonzero().flatten().tolist():
                out.append(
                    (
                        split,
                        b["X_seq"][i].float(),
                        b["X_static"][i].float(),
                        b["mask"][i].bool(),
                    )
                )
    return out


@st.cache_resource
def models(name, week):
    loaded = []
    for seed in [42, 100, 2024, 7, 99]:
        path = find(f"{name}_week{week}_seed{seed}_best.pt")
        if path:
            m = BUILD[name]()
            m.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=False)[
                    "model_state_dict"
                ]
            )
            loaded.append(m.eval())
    return loaded


@torch.no_grad()
def score(group, xs, xt, mask):
    return float(
        torch.stack(
            [torch.sigmoid(m(xs[None], xt[None], mask[None]))[0] for m in group]
        ).mean()
    )


def show(sid):
    st.title("Risk analysis")
    week = st.select_slider("Predict using data up to week", [5, 10, 15, 20], value=20)
    res = results()
    means = (
        res[res.Week == week]
        .groupby("Model")[["F1", "Recall", "Precision", "threshold"]]
        .mean()
    )
    names = means.sort_values("F1", ascending=False).index.tolist()
    name = st.selectbox("Model (the first has the best validation F1)", names)
    found = records(sid, week)
    group = models(name, week)
    if not found or not group:
        st.warning("No model features or saved model for this student and week.")
        return
    i = 0
    if len(found) > 1:
        i = st.selectbox(
            "This student has several records",
            range(len(found)),
            format_func=lambda k: f"Record {k+1}",
        )
    split, xs, xt, mask = found[i]
    p, cut = score(group, xs, xt, mask), means.loc[name, "threshold"]
    (st.error if p >= cut else st.success)("At risk" if p >= cut else "Not at risk")
    st.progress(p, text=f"Risk score {p:.0%} (at risk from {cut:.0%})")
    if split != "test":
        st.caption(
            f"This student is in the {split} data, so the result may look better than on a new student."
        )
    st.subheader("Which weeks changed the score")
    effect = {}
    for w in mask.nonzero().flatten().tolist():
        changed = xs.clone()
        changed[w] = 0
        effect[w + 1] = p - score(group, changed, xt, mask)
    if effect:
        st.bar_chart(pd.Series(effect))
        st.caption(
            "Above zero: that week's data raised the risk score. This is an estimate, not a cause."
        )
    st.subheader("Model quality on validation data")
    st.dataframe(means[["F1", "Recall", "Precision"]].round(3))
