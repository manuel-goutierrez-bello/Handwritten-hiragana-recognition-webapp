########################################################################################################################
########################################################################################################################
#this file defines the model used to classify the hand-written hiraganas
#We use a convolutional neural network (CNN) with the following layers:
# 3 steps of: convolution layer -> batch normalization -> ReLU -> Max Pooling
#then a flatten -> fully connected layer -> ReLU -> dropout -> fully connected layer 2 -> logits
########################################################################################################################
########################################################################################################################

import torch
import torch.nn as nn
import torch.nn.functional as F


class HiraganaCNN(nn.Module):

    def __init__(self, num_classes=46):

        super().__init__()

        ########################################################################################################################
        ########################################################################################################################
        # Convolutional layers: they are used to identify local patterns in several pixels areas
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        ########################################################################################################################
        ########################################################################################################################

        ########################################################################################################################
        ########################################################################################################################
        # Batch normalization layers: used to stabilize the training, every batch contains 64 images
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        ########################################################################################################################
        ########################################################################################################################

        ########################################################################################################################
        ########################################################################################################################
        # Max pooling layer: decreases the number of values by keeping only in the highest value in every group of 4.
        # Used to compense the increase the number of caracteristics taken into account by the convolutional layers
        self.pool = nn.MaxPool2d(2, 2)
        ########################################################################################################################
        ########################################################################################################################

        ########################################################################################################################
        ########################################################################################################################
        # Fully connected layers: gather the information from all the local patterns identified by the convolutions
        self.fc1 = nn.Linear(128 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_classes)
        ########################################################################################################################
        ########################################################################################################################

        ########################################################################################################################
        ########################################################################################################################
        #During the training, 30 % of the values of the vector obtained after the first fully connected layer are set to zero
        #This is used to prevent overfitting by not letting the model give too much importance to certain features
        #It aims to compensate the huge number of neurons of the first fully connected layer (compared to the little size of the training set)
        self.dropout = nn.Dropout(p=0.3)
        ########################################################################################################################
        ########################################################################################################################

    def forward(self, x):
        ########################################################################################################################
        ########################################################################################################################
        #implements the different layers, in the order described at the beginning of the script
        # Extract spatial features
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        # Flatten the feature maps
        x = torch.flatten(x, start_dim=1)

        # Fully connected classifier
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        # Return raw logits: doesn't apply a softmax here (because the validation tests use the CrossEntropyLoss function, which requires logits
        return x
        ########################################################################################################################
        ########################################################################################################################