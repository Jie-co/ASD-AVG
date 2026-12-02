import torch
import torch.nn as nn
import torch.nn.functional as F


class lossAV(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x, labels=None):
        logits = x.contiguous().view(-1, 2)
        probabilities = F.softmax(logits, dim=-1)

        if labels is None:
            return probabilities[:, 1].detach().cpu().numpy()

        labels = labels.contiguous().view(-1).long()

        loss = self.criterion(logits, labels)
        pred_label = logits.argmax(dim=-1)
        correct_num = (pred_label == labels).sum().float()

        return loss, probabilities, pred_label, correct_num