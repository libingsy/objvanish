"""Gumbel-Softmax VOP optimisation."""

from optim.attack import AttackConfig, AttackResult, OBJVanishAttack
from optim.gumbel import VOPLogits, VOPSelection, anneal_tau

__all__ = ["OBJVanishAttack", "AttackConfig", "AttackResult", "VOPLogits", "VOPSelection", "anneal_tau"]
