import torch.nn as nn


class NetWork(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_sizes,
        output_size,
        activations=None,
        output_activation=None,
    ):

        super().__init__()

        layers = []
        in_features = input_size

        # Hidden layers
        if activations is None:
            activations = [nn.ReLU] * len(hidden_sizes)

        for hidden_size, act in zip(hidden_sizes, activations):
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(act())
            in_features = hidden_size

        # Output layer
        layers.append(nn.Linear(in_features, output_size))

        # Output activation (optional)
        if output_activation is not None:
            layers.append(output_activation())

        # 使用 nn.Sequential
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)
