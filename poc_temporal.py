"""Small dual-rate temporal CNN for single or shared component heads."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class TemporalTower(nn.Sequential):
    def __init__(self, channels, width):
        super().__init__(
            nn.Conv1d(channels, width, 5, padding=2),
            nn.GroupNorm(4, width),
            nn.GELU(),
            nn.Conv1d(width, width, 5, padding=2),
            nn.GELU(),
            nn.AdaptiveMaxPool1d(5),
            nn.Flatten(),
        )


class TemporalClassifier(nn.Module):
    def __init__(self, fast_channels, slow_channels, class_counts, physics_sizes):
        super().__init__()
        self.fast = TemporalTower(fast_channels, 16)
        self.slow = TemporalTower(slow_channels, 8)
        self.encoder = nn.Sequential(nn.Linear(120, 48), nn.GELU(), nn.Dropout(0.10))
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(48 + size, 24), nn.GELU(), nn.Linear(24, classes))
            for classes, size in zip(class_counts, physics_sizes)
        )

    def forward(self, fast, slow, *physics):
        embedding = self.encoder(torch.cat((self.fast(fast), self.slow(slow)), dim=1))
        return [head(torch.cat((embedding, values), dim=1)) for head, values in zip(self.heads, physics)]


def standardize_signal(signal, train):
    reference = signal[train]
    mean = reference.mean(axis=(0, 2), keepdims=True, dtype=np.float64)
    deviation = reference.std(axis=(0, 2), keepdims=True, dtype=np.float64)
    return torch.from_numpy(((signal - mean) / np.maximum(deviation, 1e-6)).astype(np.float32))


def fit_predict(fast, slow, physics, labels, class_counts, train, test, seed, epochs):
    """Fixed training budget. All scaling and class weights use outer train only."""
    torch.manual_seed(seed)
    model = TemporalClassifier(fast.shape[1], slow.shape[1], class_counts, [x.shape[1] for x in physics])
    inputs = [fast, slow, *[torch.as_tensor(x, dtype=torch.float32) for x in physics]]
    targets = torch.as_tensor(labels, dtype=torch.long)
    weights = [np.bincount(labels[train, task], minlength=count) for task, count in enumerate(class_counts)]
    losses = [nn.CrossEntropyLoss(weight=torch.tensor(len(train) / (len(count) * count), dtype=torch.float32))
              for count in weights]
    loader = DataLoader(TensorDataset(*(x[train] for x in inputs), targets[train]),
                        batch_size=96, shuffle=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(epochs):
        model.train()
        for *batch, target in loader:
            optimizer.zero_grad()
            prediction = model(*batch)
            loss = torch.stack([criterion(scores, target[:, i])
                                for i, (criterion, scores) in enumerate(zip(losses, prediction))]).mean()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        pieces = [model(*(x[part] for x in inputs)) for part in np.array_split(test, max(1, (len(test) + 127) // 128))]
    predictions = [torch.cat([part[i] for part in pieces]).argmax(dim=1).numpy() for i in range(len(losses))]
    return predictions, sum(parameter.numel() for parameter in model.parameters())
