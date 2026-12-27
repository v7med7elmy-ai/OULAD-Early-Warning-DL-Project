"""PyTorch Dataset and DataLoader utilities for OULAD Early Warning."""
import os
import torch
from torch.utils.data import Dataset, DataLoader


class OULADDataset(Dataset):
    """Loads preprocessed OULAD tensors with optional Early Warning week cutoff.

    When ``max_week`` is provided:
      1. All sequential features after ``max_week`` are zeroed and masked out.
      2. Students who had already officially withdrawn before ``7 * max_week``
         are filtered out to prevent target leakage from post-withdrawal zeros.
    """

    def __init__(self, pt_path, max_week=None):
        data = torch.load(pt_path, weights_only=True)
        self.X_seq = data["X_seq"].clone()
        self.X_static = data["X_static"].clone()
        self.mask = data["mask"].clone()
        self.y = data["y"].clone()
        self.id_student = data["id_student"].clone()
        if max_week is not None:
            self.X_seq[:, max_week + 1:, :] = 0.0
            self.mask[:, max_week + 1:] = False
            unreg = data["unreg_day"]
            keep = torch.isnan(unreg) | (unreg >= 7 * max_week)
            self.X_seq, self.X_static = self.X_seq[keep], self.X_static[keep]
            self.mask, self.y = self.mask[keep], self.y[keep]
            self.id_student = self.id_student[keep]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {
            "X_seq": self.X_seq[i],
            "X_static": self.X_static[i],
            "mask": self.mask[i],
            "y": self.y[i],
            "id_student": self.id_student[i],
        }


def get_dataloaders(
    data_dir,
    batch_size=128,
    max_week=None,
    train_file="train.pt",
    val_file="val.pt",
    test_file="test.pt",
):
    train_ds = OULADDataset(os.path.join(data_dir, train_file), max_week)
    val_ds = OULADDataset(os.path.join(data_dir, val_file), max_week)
    test_ds = OULADDataset(os.path.join(data_dir, test_file), max_week)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader
