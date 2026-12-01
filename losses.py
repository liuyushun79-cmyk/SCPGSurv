import torch
import torch.nn as nn


class NLLSurvLoss(nn.Module):
    """Negative log-likelihood for discrete-time survival prediction."""

    def __init__(self, alpha=0.0, eps=1e-7, reduction="sum"):
        super().__init__()
        self.alpha = alpha
        self.eps = eps
        self.reduction = reduction

    def __call__(self, h, y, t, c):
        """Accept logits, time-bin labels, and censoring flags; ``t`` is unused."""

        return nll_loss(
            h=h,
            y=y.unsqueeze(dim=1),
            c=c.unsqueeze(dim=1),
            alpha=self.alpha,
            eps=self.eps,
            reduction=self.reduction,
        )


def nll_loss(h, y, c, alpha=0.4, eps=1e-7, reduction="sum"):
    """Compute discrete-time NLL; c=1 denotes censoring and c=0 an event.

    Based on Zadeh and Schmid (2020), adapted from Patch-GCN:
    https://github.com/mahmoodlab/Patch-GCN/blob/master/utils/utils.py
    """

    y = y.type(torch.int64)
    c = c.type(torch.int64)

    hazards = torch.sigmoid(h)

    S = torch.cumprod(1 - hazards, dim=1)

    S_padded = torch.cat([torch.ones_like(c), S], 1)
    # The leading 1 is the survival probability before the first interval.

    s_prev = torch.gather(S_padded, dim=1, index=y).clamp(min=eps)
    h_this = torch.gather(hazards, dim=1, index=y).clamp(min=eps)
    s_this = torch.gather(S_padded, dim=1, index=y + 1).clamp(min=eps)

    uncensored_loss = -(1 - c) * (torch.log(s_prev) + torch.log(h_this))
    censored_loss = -c * torch.log(s_this)

    neg_l = censored_loss + uncensored_loss
    if alpha is not None:
        loss = (1 - alpha) * neg_l + alpha * uncensored_loss

    if reduction == "mean":
        loss = loss.mean()
    elif reduction == "sum":
        loss = loss.sum()
    else:
        raise ValueError("Bad input for reduction: {}".format(reduction))

    return loss
