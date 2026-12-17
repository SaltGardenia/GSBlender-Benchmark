"""Baseline Agents（开发清单 §11）。

| Baseline          | 类                        | 作用                       |
| ----------------- | ------------------------- | -------------------------- |
| Random Agent      | ``RandomAgent``           | 最低能力参考               |
| Rule-based Agent  | ``RuleBasedAgent``        | 固定规则，衡量工具自动化收益 |
| Single-step VLM   | ``SingleStepVLMAgent``    | 单次多模态调用             |
| Multi-step VLM    | ``MultiStepVLMAgent``     | 多轮观察 + 工具调用        |
| Closed-loop Agent | ``ClosedLoopAgent``       | 观察→改→验证→修正          |

所有 Baseline 都通过同一 :class:`AgentToolProxy` 调用工具，遵守相同的
``constraints``（允许清单、只读、预算），时间和工具调用都会记录到轨迹里。
"""

from .contract_source import Contract, ContractToolSource, load_contract
from .random_agent import RandomAgent
from .registry import AGENTS, build_agent, register_agent
from .rule_based import RuleBasedAgent
from .vlm import ClosedLoopAgent, MultiStepVLMAgent, SingleStepVLMAgent, StaticVLMResponder

__all__ = [
    "Contract",
    "ContractToolSource",
    "load_contract",
    "RandomAgent",
    "RuleBasedAgent",
    "SingleStepVLMAgent",
    "MultiStepVLMAgent",
    "ClosedLoopAgent",
    "StaticVLMResponder",
    "AGENTS",
    "register_agent",
    "build_agent",
]
