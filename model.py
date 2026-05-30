import torch
import torch.nn as nn
import torch.nn.functional as F

class ExoplanetCNN(nn.Module):
    def __init__(self):
        super(ExoplanetCNN, self).__init__()
        
        ## Layer 1
        self.conv1 = nn.Conv1d(1,16,7,1,3)
        self.pool1 = nn.MaxPool1d(4,4)

        ## Layer 2
        self.conv2 = nn.Conv1d(16,32,5,1,2)
        self.pool2 = nn.MaxPool1d(4,4)

        ## Layer 3
        self.conv3 = nn.Conv1d(32,64,3,1,1)
        self.pool3 = nn.MaxPool1d(4,4)

        ## FC Layer 1
        self.fc1 = nn.Linear(64*49, 128)
        ## FC Layer2
        self.dropout = nn.Dropout(0.3) # 30% dropout - prevents overfitting
        self.fc2 = nn.Linear(128,1)

    def forward(self,x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))

        x = x.view(-1, 64 * 49)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.sigmoid(self.fc2(x))

        return x