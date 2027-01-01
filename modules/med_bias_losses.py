"""Med-BiasX constraints for batches of [examples, answer classes] logits."""

import math

import torch
from torch.nn import functional as F


def _working_precision(logits):
    if logits.dtype in (torch.float16, torch.bfloat16):
        return logits.float()
    return logits


def ecc_loss(joint_logits, question_logits, margin=1.0):
    """Equations (3) and (4) at the original unit temperature."""
    joint_energy = -torch.logsumexp(_working_precision(joint_logits), dim=-1)
    question_energy = -torch.logsumexp(_working_precision(question_logits), dim=-1)
    return F.relu(margin + joint_energy - question_energy).square().mean()


def ddc_loss(answer_logits, joint_logits, question_logits):
    """Equations (5) to (7), evaluated per example before averaging."""
    log_a = F.log_softmax(_working_precision(answer_logits), dim=-1)
    p_a = log_a.exp()

    def kl_from_answer(logits):
        # KL(P_a || P_branch). Keep the answer projection differentiable.
        log_branch = F.log_softmax(_working_precision(logits), dim=-1)
        return (p_a * (log_a - log_branch)).sum(dim=-1).clamp_min(0.0)

    x = kl_from_answer(joint_logits)
    y = kl_from_answer(question_logits)
    # At identical distributions Y can be zero. Keep the exponential active
    # for X > Y and reserve headroom for floating-point overflow.
    max_exponent = math.log(torch.finfo(x.dtype).max) - 2.0
    direction = torch.exp((x - y).clamp_max(max_exponent))
    ratio_term = torch.log1p(x / y.clamp_min(1e-8))
    terms = direction + ratio_term
    # Scale before summation to avoid overflowing a batch of large terms.
    return (terms / terms.numel()).sum()
