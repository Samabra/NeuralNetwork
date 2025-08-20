# The environment is a Conda environment called myenv
# Activate the myenv environment in Conda
# The version of Python used was 3.9.19

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import random
import numpy as np

# Seed set at 4
# Randomises the seed such that the model's results are reproducible
SEED = 4
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

class Network(nn.Module):
    def __init__(self):
        super(Network, self).__init__()
        # Feed-forward network
        # Fully connected with two hidden layers
        # Hidden layer 1: 16 inputs -> 28 units
        self.fc1 = nn.Linear(16, 28)
        # Hidden layer 2: 28 units -> 16 units
        self.fc2 = nn.Linear(28, 16)
        # Output layer: 16 inputs -> 2 logits (classes 0 vs 1)
        self.out = nn.Linear(16, 2)

    def forward(self, input):
        # input is the tensor of shape [batch_size, 16]
        # Apply the first linear layer + ReLU non-linearity
        x = F.relu(self.fc1(input))
        # Apply second linear layer + ReLU
        x = F.relu(self.fc2(x))
        # Final linear layer produces 2 raw scores (logits)
        x = self.out(x)
        return x

net = Network()

# Adam optimiser with a learning rate of 0.01
optimizer = optim.Adam(net.parameters(), lr=0.01)
# Utilise the CrossEntropyLoss. CrossEntropyLoss expects raw logits and integer labels {0, 1}
loss_func = nn.CrossEntropyLoss()

def weights_init(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)

scheduler = None

scale_inputs = True
train_val_split = 0.7
batch_size = 100
epochs = 100
