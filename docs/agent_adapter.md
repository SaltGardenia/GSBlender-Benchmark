# Agent 接入开发文档

## 1. 接口

```python
class BenchmarkAgent(Protocol):
    name: str
    capabilities: AgentCapabilities

    def initialize(self, task: AgentTaskView, tools: list[dict]) -> None: ...
    def run(self, observation: ObservationPayload) -> AgentResponse | dict | str | None: ...
    def finalize(self) -> Any: ...
```

- `task`：`AgentTaskView`，**不含 GT**；
- `tools`：`[{name, description, parameters, category, mutating}, ...]`；
- `observation`：`ObservationPayload`；首次 `kind="task"`，之后 `kind="tool_result"`；
- 返回：`AgentResponse`（推荐）或任意值（会被包装成 `AgentResponse(final=value, done=True)`）。

```python
from gsblender_benchmark.agents.base import AgentResponse, ToolCall

return AgentResponse.act([ToolCall("select_by_region_name", {"names": ["handle"]})])
return AgentResponse.answer({"action": "finish", "selected_gaussians": idx.tolist()})
```

`AgentResponse` 还可带 `tokens_in` / `tokens_out` / `cost`，Runner 会累计到会话统计里。

## 2. 调用工具

推荐通过 `attach_tools(proxy)` 拿到 `AgentToolProxy`：

```python
class MyAgent:
    name = "my-agent"
    capabilities = AgentCapabilities(multimodal=False, max_rounds=12)

    def attach_tools(self, proxy):
        self.tools = proxy

    def run(self, observation):
        result = self.tools.call("describe_asset", {})
        if not result.ok:
            return AgentResponse.answer({"error": result.error})
        ...
```

所有调用都经过 `AgentSession`，因此**权限、只读、预算对所有 Agent 一视同仁**：
不在 `allowed_tools` 里、任务只读、超出 `max_tool_calls` / `max_cost` / 截止时间时返回失败结果
（`error_type` 为 `PermissionDenied` / `BudgetExceeded`），不会抛异常打断 Agent。

## 3. 四种适配器

| 适配器 | 用途 | 用法 |
| --- | --- | --- |
| `PythonAgentAdapter` | 包装任意带 `run`/`step`/`act` 的对象或函数 | `PythonAgentAdapter(my_obj, tool_source=...)` |
| `GSBlenderSDKAgent` | 直接调用 GSBlender Python SDK | `GSBlenderSDKAgent(lambda: SDKClient())` |
| `MCPAgent` | 工具来自 MCP 服务器 | `MCPAgent(llm_fn=..., call_tool=mcp.call_tool)` |
| `VLMAdapter` | 多模态模型 API（单步或多步） | `VLMAdapter(respond=call_model)` |

### 3.1 自定义 Python Agent（最常见）

```python
from gsblender_benchmark.agents.adapters import PythonAgentAdapter

class MyAgent:
    name = "my-agent"
    model = "gpt-4o-2024-11-20"
    framework = "my-framework"

    def initialize(self, task, tools):
        self.task = task
        self.system_prompt = task.instruction

    def run(self, observation):
        ...

adapter = PythonAgentAdapter(MyAgent())
```

### 3.2 GSBlender SDK

SDK 对象的方法名与工具名一致；适配器会把工具代理交给 SDK（若实现了 `set_tool_proxy`），
于是 SDK 内部调用仍然受 Benchmark 的权限与预算约束：

```python
class SDKClient:
    def select_by_region_name(self, names):
        ...
    def set_tool_proxy(self, proxy):
        self._proxy = proxy
```

### 3.3 MCP Agent

```python
from gsblender_benchmark.agents.adapters import MCPAgent

agent = MCPAgent(
    llm_fn=lambda messages, tools: model.chat(messages, tools=tools),
    call_tool=lambda name, args: mcp_session.call_tool(name, args),
    max_rounds=12,
)
```

`llm_fn` 返回 `{"tool_calls": [...], "content": ...}`；工具调用解析支持
`{"tool","arguments"}`、OpenAI 风格 `{"name","arguments": "<json>"}`、`[name, args]` 等写法。
若任务约束比 MCP 更严（例如只读），调用会在 `AgentSession` 层被拒绝——**MCP 不能绕过约束**。

### 3.4 多模态模型

```python
from gsblender_benchmark.agents.adapters import VLMAdapter

def call_model(messages, images):
    ...

SingleStepVLMAgent(call_model, model="...")      # Model Evaluation：一次作答
MultiStepVLMAgent(call_model, max_rounds=8)      # 多轮工具调用
ClosedLoopAgent(call_model, max_rounds=12)       # 修改后强制渲染验证
```

离线复现时用 `StaticVLMResponder(responses)` 提供录好的模型响应，控制流与真实调用完全相同。

## 4. 配置化接入

在 `configs/agents/` 里放 YAML：

```yaml
type: rule-based
expected_material: {}
target_regions: []
```

然后 `--agent configs/agents/rule_based.yaml`。第三方注册新类型：

```python
from gsblender_benchmark.agents.registry import register_agent

@register_agent("my-agent")
def build_my_agent(**options):
    return PythonAgentAdapter(MyAgent(**options))
```

YAML 里写 `type: my-agent` 即可。`gsbench list agents` 会列出已注册类型。

## 5. 两种评测模式

- **Model Evaluation**（`evaluation_mode: model`）：模型直接回答，`capabilities.model_based = True`，
  Runner 默认只给 1 轮，不调用工具；
- **Agent Evaluation**（默认）：通过工具操作，多轮直到 `done`。

两者结果分榜，不会混在同一个排行榜里。

## 6. 工具调用与输出协议

**工具调用记录**（`ToolCallRecord`，落盘到轨迹）：

```
step, tool, arguments, blocked, ok, error_type, error, state_version, latency_s, started_at, finished_at
```

**最终输出**推荐 JSON：

```json
{"action": "finish", "selected_gaussians": [12, 13], "count": 217}
```

评测器会从 `final_output` 中按需提取 `selected_gaussians` / `indices` / `count` / `value` /
`boundary_indices` / `adjacency` 等字段；也支持字符串（会被当作 JSON 解析）。

**多轮终止**：返回 `done=True`；轮次上限为 `capabilities.max_rounds`（并且不超过工具调用预算 + 1）；
超时、预算耗尽、Agent 异常都会被隔离为该任务的失败，不影响其他任务。

## 7. 接入外部编排工具（GSBlender）

GSBlender 有自己的一套工具注册表（`gsblender.agent_interface.python_sdk.TOOL_SPECS`，300+ 个工具），
与 Benchmark 内置的 24 个工具名称、参数、写权限标注都不同。对接方式是在 Agent 上声明一个
**工具源**，Runner、重放与评测都按同一来源构建工具集：

```python
from gsblender.agent_interface.python_sdk import GSBlender, TOOL_SPECS
from gsblender_benchmark.agents.adapters import PythonAgentAdapter
from gsblender_benchmark.agents.gsblender_tools import GSBlenderToolSource

sdk = GSBlender(workdir="runs")
sdk.load_asset("kettle.ply")

source = GSBlenderToolSource(TOOL_SPECS, sdk, parameters={"diagnose_scene": sdk.diagnose_scene})
agent = PythonAgentAdapter(MyGSBlenderAgent(), tool_source=source)
```

工具源只需提供 `build_toolset(names=None) -> dict[str, ToolSpec]`，因此 GSBlender 未安装时
也可以把 `TOOL_SPECS` 导出成 YAML/JSON 快照做离线回放。

### 7.1 名称与参数换算

| 环节 | 规则 | 位置 |
| --- | --- | --- |
| 名称 | `get_scene_info` / `render_rgb` / `set_position` 等常用工具对齐到内置名；其余保留原名 | `NAME_ALIASES` |
| 参数 schema | 缺省从 SDK 函数签名推断（`Optional` 视为非必需）；也可传 `parameters={tool: schema \| 函数}` | `schema_from_signature` |
| 参数命名 | `ArgumentAdapter(rename=..., per_tool=..., defaults=...)` | `ArgumentAdapter` |
| 调用参数校验 | 多余/缺失参数返回 `ToolError`，Agent 可自行改正 | `dispatch_sdk` |

`allowed_tools` 里写 GSBlender 原名或 Benchmark 名都行，工具源会把别名解析成实际可调用的名字；
任务里的 `allowed_tools` 只暴露允许的工具，权限判定仍由 `AgentSession` 完成。

### 7.2 写权限与撤销标注

`ToolSpec` 把「会不会写」和「能否撤销」拆成两级：

| 标注 | 含义 | 只读任务 | 默认值 |
| --- | --- | --- | --- |
| `read_only` | `not mutating and not requires_write` | 允许 | — |
| `mutating` | 会改写资产 / 会话状态 | 拒绝 | 取自 `mutates` |
| `reversible` | 写操作可撤销 | — | 取自 `reversible` / `destructive`，否则按目录 `DESTRUCTIVE_TOOLS` 推断 |
| `destructive` | `mutating and not reversible` | — | — |

GSBlender 目录里漏标 `mutates`、但实现确实会写的工具（`restore_checkpoint` 等）列在
`MUTATES_OVERRIDES`。**被拒绝的调用同样计入 `max_tool_calls`**，因此预算口径与内置工具一致。

### 7.3 阶段与 workflow order

Grand Challenge 的 `workflow_order` 需要知道每次调用属于哪个生产阶段。阶段判定按优先级：

1. **调用里显式声明**：`{"tool": "render_rgb", "arguments": {"stage": "inspect", ...}}`——
   声明只记在 `ToolCallRecord.stage`，不会传给 GSBlender 工具；
2. **任务登记**：任务 `input.stages`，支持三种写法，且不进入 `agent_view()`：
   ```json
   "stages": [
     {"tool": "diagnose_scene", "stage": "diagnose"},
     {"render_rgb": "inspect"},
     {"structure": ["decompose_components", "list_regions"]}
   ]
   ```
3. **工具自报**：`ToolSpec.stage`（`GSBlenderToolSource` 按 `group` 默认表给出）；
4. **内置默认**：`DEFAULT_STAGE_OF_TOOL`。

标准阶段为 `diagnose / inspect / structure / geometry / material / deliver`（`recover` 允许出现但不计分），
`debug`、`analysis`、`render` 等常见写法会自动归一化。仍然判不出阶段的工具名会写进
`workflow_unmapped_tools` 指标——这是「词表没对齐」最直接的信号。

## 8. 记录模型信息

Runner 记录到结果与轨迹的 `agent` 字段：

| 字段 | 来源 |
| --- | --- |
| `name` / `model` / `framework` | Agent 属性 |
| `capabilities` | `AgentCapabilities.to_dict()` |
| `options` | `public_options()`（不要放密钥） |

模型版本与推理参数（温度、top_p 等）建议放进 `public_options()`，报告会原样记录。

## 9. 接入检查清单

- [ ] `name` 唯一，`model` 写明版本；
- [ ] `capabilities.max_rounds` 合理，避免无限循环；
- [ ] 不读取 GT（不要访问 `asset.get("..._gt")`，也拿不到）；
- [ ] 失败时返回工具错误而不是抛出未捕获异常；
- [ ] 需要渲染图像的模型设置 `multimodal=True`；
- [ ] 提供 `public_options()` 记录推理参数；
- [ ] 在 `configs/agents/` 留一份可复现配置；
- [ ] 外部编排工具：声明 `tool_source`，并核对 `mutating` / `reversible`（写 / 可撤销）与阶段登记。
