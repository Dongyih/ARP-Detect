import torch

import torch.nn as nn



class Shrinkage(nn.Module):

    def __init__(self, channel, gap_size):

        super(Shrinkage, self).__init__()

        self.gap = nn.AdaptiveAvgPool1d(gap_size)

        self.fc = nn.Sequential(

            nn.Linear(channel, channel),

            nn.BatchNorm1d(channel),

            nn.ReLU(inplace=True),

            nn.Linear(channel, channel),

            nn.Sigmoid(),

        )



    def forward(self, x):

        x_raw = x

        x_abs = torch.abs(x)

        x_gap = self.gap(x_abs)

        x_gap = torch.flatten(x_gap, 1)

       

        # Calculate threshold

        average = torch.mean(x_gap, dim=1, keepdim=True)

        gate = self.fc(x_gap)

        threshold = torch.mul(average, gate)

        threshold = threshold.unsqueeze(2) # [B, C, 1]



        # Soft Thresholding

        sub = x_abs - threshold

        zeros = sub - sub

        n_sub = torch.max(sub, zeros)

        x_out = torch.mul(torch.sign(x_raw), n_sub)

        return x_out



class BasicBlock(nn.Module):

    expansion = 1



    def __init__(self, in_channels, out_channels, stride=1):

        super().__init__()

        self.shrinkage = Shrinkage(out_channels, gap_size=1)

       

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)

        self.bn1 = nn.BatchNorm1d(out_channels)

        self.relu = nn.ReLU(inplace=True)

       

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)

        self.bn2 = nn.BatchNorm1d(out_channels)



        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != out_channels:

            self.shortcut = nn.Sequential(

                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),

                nn.BatchNorm1d(out_channels)

            )



    def forward(self, x):

        out = self.conv1(x)

        out = self.bn1(out)

        out = self.relu(out)



        out = self.conv2(out)

        out = self.bn2(out)

       

        out = self.shrinkage(out) # Apply shrinkage before addition

       

        out += self.shortcut(x)

        out = self.relu(out)

        return out



class RSNet(nn.Module):

    def __init__(self, block, num_blocks, input_dim, num_classes):

        super().__init__()

        self.in_channels = 64



        self.conv1 = nn.Sequential(

            nn.Conv1d(input_dim, 64, kernel_size=3, padding=1, bias=False),

            nn.BatchNorm1d(64),

            nn.ReLU(inplace=True)

        )



        # Layer generation

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)

        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)

        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)

        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)



        self.avg_pool = nn.AdaptiveAvgPool1d(1)

        self.flatten = nn.Flatten()

        self.fc = nn.Linear(512 * block.expansion, num_classes)



    def _make_layer(self, block, out_channels, num_blocks, stride):

        strides = [stride] + [1] * (num_blocks - 1)

        layers = []

        for stride in strides:

            layers.append(block(self.in_channels, out_channels, stride))

            self.in_channels = out_channels * block.expansion

        return nn.Sequential(*layers)



    def forward(self, x):

        x = self.conv1(x)

        x = self.layer1(x)

        x = self.layer2(x)

        x = self.layer3(x)

        x = self.layer4(x)

        x = self.avg_pool(x)

        x = self.flatten(x)

        y = self.fc(x)

        return x, y



class DRSN34(nn.Module):

    def __init__(self, input_dim, output_dim):

        super().__init__()

        if isinstance(input_dim, (tuple, list)):

            in_ch = int(input_dim[0])

        else:

            in_ch = int(input_dim)



        self.input_dim = in_ch

        self.output_dim = int(output_dim)



        # [关键修改] [3, 4, 6, 3] 对应 ResNet34 的层数配置

        self.RSNet = RSNet(BasicBlock, [3, 4, 6, 3], self.input_dim, self.output_dim)



    def forward(self, x, return_feature=False, labels=None):

        assert x.dim() == 3, f"DRSN34 expects 3D input [B, C, L], got shape {tuple(x.shape)}"

        x, y = self.RSNet(x)

        if return_feature:

            return x, y

        return None, y