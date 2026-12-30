# losses.py
import torch
import torch.nn.functional as F

def classification_loss(logits, labels):
    return F.cross_entropy(logits, labels)

def group_representation_loss(feat_orig, feat_transformed, rho_fn=None, elem_idx=None):
    """
    feat_*: (B, N, D) or (B, D) (pooled)
    rho_fn: optional callable (feat_orig, elem_idx) -> transformed prediction
    """
    if rho_fn is not None and elem_idx is not None:
        pred = rho_fn(feat_orig, elem_idx)
    else:
        pred = feat_orig
    return F.mse_loss(pred, feat_transformed)

# def prediction_consistency_loss(logits1, logits2, mode='kl'):
#     if mode == 'kl':
#         p1 = F.log_softmax(logits1, dim=-1)
#         p2 = F.softmax(logits2, dim=-1)
#         # KL(p2 || p1) approximated by KLDiv with log-probs p1 and targets p2
#         return F.kl_div(p1, p2, reduction='batchmean')
#     else:
#         return F.mse_loss(F.softmax(logits1, dim=-1), F.softmax(logits2, dim=-1))
def prediction_consistency_loss(logits1, logits2, mode='kl'):
    if mode == 'kl':
        # logits1: reference (e.g., original image)
        # logits2: perturbed/augmented version
        with torch.no_grad():
            p_target = F.softmax(logits1, dim=-1)  # stop gradient to logits1
        log_pred = F.log_softmax(logits2, dim=-1)
        return F.kl_div(log_pred, p_target, reduction='batchmean')
    else:
        return F.mse_loss(
            F.softmax(logits1, dim=-1),
            F.softmax(logits2, dim=-1)
        )
