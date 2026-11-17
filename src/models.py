import torch
import torch.nn as nn

class ChessMLP(nn.Module):
    """
    Multilayer Perceptron architecture for chess position evaluation.
    Default input dimension: 18 * 8 * 8 = 1152 features.
    Configurable to 12 * 8 * 8 = 768 for 12-channel ablation.
    """
    def __init__(self, in_channels=18, hidden_dim1=256, hidden_dim2=128, dropout_rate=0.2):
        super(ChessMLP, self).__init__()
        input_dim = in_channels * 8 * 8
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim1),
            nn.BatchNorm1d(hidden_dim1),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.BatchNorm1d(hidden_dim2),
            nn.ReLU(),
            nn.Dropout(dropout_rate / 2.0),
            nn.Linear(hidden_dim2, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

class ChessCNN(nn.Module):
    """
    Convolutional Neural Network architecture for chess position evaluation.
    Takes (B, in_channels, 8, 8) tensor.
    Configurable to 12 channels for 12-channel ablation.
    """
    def __init__(self, in_channels=18, conv1_ch=64, conv2_ch=64, proj_ch=32, dense_dim=128, dropout_rate=0.2):
        super(ChessCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, conv1_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(conv1_ch),
            nn.ReLU(),
            nn.Conv2d(conv1_ch, conv2_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(conv2_ch),
            nn.ReLU(),
            nn.Conv2d(conv2_ch, proj_ch, kernel_size=1),
            nn.BatchNorm2d(proj_ch),
            nn.ReLU()
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(proj_ch * 8 * 8, dense_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(dense_dim, 1)
        )

    def forward(self, x):
        feat = self.features(x)
        return self.head(feat).squeeze(-1)

def count_parameters(model: nn.Module) -> int:
    """Returns number of trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
