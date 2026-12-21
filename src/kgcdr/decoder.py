import torch
import torch.nn as nn
import torch.nn.functional as F


class Mlp(nn.Module):
    def __init__(self, class_num):
        super(Mlp, self).__init__()
        # 根据你的需求定义层（示例）
        self.fc1 = nn.Linear(256 * 2, 128)  # 假设输入是两个256维向量拼接
        self.fc2 = nn.Linear(128, class_num)

    def forward(self, x, y):
        # 合并两个输入向量（根据你的逻辑调整）
        combined = torch.cat([x, y], dim=-1)  # 拼接
        out = F.relu(self.fc1(combined))
        out = self.fc2(out)
        return out
