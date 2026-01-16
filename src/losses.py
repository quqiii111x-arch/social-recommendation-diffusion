import torch
import torch.nn.functional as F

def bpr_loss(pos_scores, neg_scores):
    return -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-8).mean()

def mse_loss(pred, target):
    return torch.nn.functional.mse_loss(pred, target)

def mae_loss(pred, target):
    return torch.nn.functional.l1_loss(pred, target)
