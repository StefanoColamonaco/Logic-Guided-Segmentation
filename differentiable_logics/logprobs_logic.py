import torch

from differentiable_logics.backends import Backend
from differentiable_logics.logic import Logic


def log1mexp(x):
    x = torch.abs(x)
    eps = torch.finfo(x.dtype).eps
    return torch.where(
        x < 0.6931471805599453094,
        torch.log(torch.clamp(-torch.expm1(-x), min=eps)),
        torch.log1p(torch.clamp(-torch.exp(-x), min=-1 + eps))
    )


class LogprobsLogic(Logic):
    def __init__(self, backend: Backend):
        super().__init__(backend, "Logprobs", "Logprobs")

    def LEQ(self, x, y):
        return self.backend.clamp_min(x - y, 0.)

    def NOT(self, x):
        return log1mexp(x)

    def AND(self, x, y):
        return x + y

    def UNIV_AGG(self, x, dim=None):
        return self.backend.sum(x, dim=dim)

    def OR(self, x, y):
        return self.NOT(self.AND(self.NOT(x), self.NOT(y)))

    def EXIS_AGG(self, x, dim=None):
        return self.NOT(self.UNIV_AGG(self.NOT(x), dim=dim))
