# ml/models/neural_nets.py
import torch
import torch.nn as nn


class DotaCNN(nn.Module):

    def __init__(self, sequence_length=15, num_features=10):
        super(DotaCNN, self).__init__()

        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels=num_features, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )

        conv_output_size = 64 * (sequence_length // 4)

        self.classifier = nn.Sequential(
            nn.Linear(conv_output_size, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.conv_block(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class DotaHybridNet(nn.Module):

    def __init__(self, seq_len=15, ts_features=10, tab_features=40):
        super(DotaHybridNet, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=ts_features, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )
        cnn_out_size = 64 * (seq_len // 4)
        self.cnn_fc = nn.Sequential(
            nn.Linear(cnn_out_size, 32),
            nn.ReLU()
        )

        self.mlp = nn.Sequential(
            nn.Linear(tab_features, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Linear(32 + 32, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x_ts, x_tab):
        x_ts = x_ts.transpose(1, 2)
        out_ts = self.cnn(x_ts)
        out_ts = out_ts.view(out_ts.size(0), -1)
        out_ts = self.cnn_fc(out_ts)

        out_tab = self.mlp(x_tab)

        combined = torch.cat((out_ts, out_tab), dim=1)
        return self.classifier(combined)