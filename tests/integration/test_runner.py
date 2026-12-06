"""Runner、Agent 适配与 Baseline 的行为测试：超时、失败隔离、断点续跑、权限一致。"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from gsblender_benchmark.agents.adapters import MCPAgent, PythonAgentAdapter, parse_tool_calls
from gsblender_benchmark.agents.base import AgentCapabilities, AgentResponse, ObservationPayload, ToolCall
from gsblender_benchmark.agents.random_agent import RandomAgent
from gsblender_benchmark.agents.registry import build_agent
from gsblender_benchmark.agents.rule_based import RuleBasedAgent
from gsblender_benchmark.agents.vlm import (
    ClosedLoopAgent,
    MultiStepVLMAgent,
    SingleStepVLMAgent,
    StaticVLMResponder,
)
from gsblender_benchmark.core.assets import AssetLibrary
from gsblender_benchmark.core.production_assets import build_asset
from gsblender_benchmark.core.gaussian import save_asset_npz
from gsblender_benchmark.core.runner import (
    BenchmarkRunner,
    RunConfig,
    TaskTimeoutError,
    collect_environment,
    timeout_guard,
)
from gsblender_benchmark.datasets import Dataset, Splits
from gsblender_benchmark.utils import load_json


def _task_dict(task_id: str = "runner_task_001", **overrides) -> dict:
    base = {
        "task_id": task_id,
        "category": "structured",
        "asset_id": "demo_vase",
        "representation": "3DGS",
        "input": {"instruction": "find the handle"},
        "constraints": {"read_only": True, "target_regions": ["handle"]},
        "evaluation": {"evaluator": "gaussian_selection", "primary_metric": "iou", "pass_threshold": 0.5},
        "ground_truth": {"region_keys": ["handle"]},
    }
    base.update(overrides)
    return base


@pytest.fixture()
def runner_env(tmp_path: Path):
    """构造一个只含 demo 资产与单个任务的数据集，Runner 的输出写进 tmp。"""
    asset = build_asset("prod_drill")
    save_asset_npz(asset, tmp_path / "vase.npz")
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "t1.json").write_text(json.dumps(_task_dict()), encoding="utf-8")
    (tmp_path / "tasks" / "t2.json").write_text(json.dumps(_task_dict("runner_task_002")), encoding="utf-8")
    (tmp_path / "asset_library.json").write_text(
        json.dumps({"assets": [{"asset_id": "demo_vase", "path": "vase.npz", "representation": "3DGS"}]}), encoding="utf-8"
    )
    (tmp_path / "splits.json").write_text(json.dumps({"test": ["demo_vase"], "train": [], "val": []}), encoding="utf-8")
    # 显式清单放在临时目录内，避免回落到仓库自带的 dataset_manifest.json
    (tmp_path / "dataset_manifest.json").write_text(json.dumps({"name": "test", "version": "1.0.0"}), encoding="utf-8")
    return tmp_path


def _runner(tmp_path: Path, agent_factory, **config_kwargs) -> BenchmarkRunner:
    overrides = {
        "mode": "set",
        "output_dir": tmp_path / "runs",
        "run_name": "run1",
        "resume": False,
        "dataset_root": tmp_path,
        "tasks_root": tmp_path / "tasks",
        "splits_path": tmp_path / "splits.json",
        "manifest_path": tmp_path / "dataset_manifest.json",
        "asset_library": tmp_path / "asset_library.json",
    }
    overrides.update(config_kwargs)
    return BenchmarkRunner(agent_factory, RunConfig(**overrides))


def test_timeout_guard_interrupts_slow_code():
    with pytest.raises(TaskTimeoutError), timeout_guard(0.05):
        deadline = time.time() + 5
        while time.time() < deadline:
            time.sleep(0.001)


def test_timeout_guard_noop_for_none():
    with timeout_guard(None):
        assert True


def test_collect_environment_fields():
    env = collect_environment()
    for key in ("python", "os", "benchmark_version", "numpy", "renderer"):
        assert key in env


def test_runner_happy_path(runner_env, tmp_path):
    runner = _runner(runner_env, lambda: RuleBasedAgent())
    outcomes = runner.run()
    assert len(outcomes) == 2
    assert all(o.status in ("ok", "partial") for o in outcomes)
    assert all(o.result is not None for o in outcomes)
    # 结果文件、轨迹、环境快照都已落盘
    results = list((tmp_path / "runs" / "run1" / "results").glob("*.json"))
    assert len(results) == 2
    assert (tmp_path / "runs" / "run1" / "environment.json").is_file()
    assert len(list((tmp_path / "runs" / "run1" / "traces").glob("*.json"))) == 2


def test_rule_based_scores_perfect_selection(runner_env):
    runner = _runner(runner_env, lambda: RuleBasedAgent())
    outcomes = runner.run()
    assert all(o.score == pytest.approx(1.0) for o in outcomes)


def test_random_agent_scores_low(runner_env):
    runner = _runner(runner_env, lambda: RandomAgent(seed=0, max_steps=4))
    outcomes = runner.run()
    assert all(o.score <= 1.0 for o in outcomes)
    assert any(o.score < 1.0 for o in outcomes)


def test_empty_selection_keeps_run_ok(runner_env, tmp_path):
    # 只读任务会先拒掉写操作，这里换一个允许材料编辑的任务
    task = _task_dict()
    task["constraints"] = {"target_regions": ["handle"], "max_tool_calls": 20}
    (runner_env / "tasks" / "t1.json").write_text(json.dumps(task), encoding="utf-8")
    (runner_env / "tasks" / "t2.json").unlink()

    """阈值筛选后拿到空选区再编辑，是合法的探测行为，不应把整次运行标成 partial。"""

    class ProbeAgent(RuleBasedAgent):
        def run(self, observation):
            if not getattr(self, "_probed", False):
                self._probed = True
                return AgentResponse.act(
                    [
                        ToolCall("select_by_threshold", {"attribute": "metallic", "min": 0.9, "max": 1.0}),
                        ToolCall("set_material", {"use_current_selection": True, "albedo": [0.5, 0.5, 0.5]}),
                        ToolCall("describe_asset", {}),
                    ]
                )
            return AgentResponse.answer({"action": "finish"})

    runner = _runner(runner_env, lambda: ProbeAgent())
    outcomes = runner.run()
    assert all(o.status == "ok" for o in outcomes)


def test_agent_crash_is_isolated(runner_env):
    class ExplodingAgent(RuleBasedAgent):
        def run(self, observation):
            raise RuntimeError("boom")

    runner = _runner(runner_env, lambda: ExplodingAgent())
    outcomes = runner.run()
    assert all(o.status in ("failed", "partial") for o in outcomes)
    assert all(o.result is not None for o in outcomes)
    assert "boom" in json.dumps([o.to_dict() for o in outcomes])


def test_timeout_is_isolated(runner_env):
    class SlowAgent(RuleBasedAgent):
        def run(self, observation):
            time.sleep(1.0)
            return AgentResponse.answer({"action": "finish"})

    runner = _runner(runner_env, lambda: SlowAgent(), task_timeout_s=0.05)
    outcomes = runner.run()
    assert all(o.status == "timeout" for o in outcomes)


def test_budget_exceeded_marks_timeout(runner_env):
    class ChattyAgent(RuleBasedAgent):
        def run(self, observation):
            return AgentResponse.act([ToolCall("describe_asset", {})])

        capabilities = AgentCapabilities(max_rounds=50)

    runner = _runner(runner_env, lambda: ChattyAgent(), max_tool_calls=3)
    outcomes = runner.run()
    # 预算用尽后调用被拒（blocked），总次数只比预算多 1 次
    assert outcomes[0].session_stats["tool_calls"] <= 5
    assert outcomes[0].session_stats["blocked_calls"] >= 1
    assert outcomes[0].status in ("timeout", "partial")


def test_resume_skips_completed_tasks(runner_env, tmp_path):
    runner = _runner(runner_env, lambda: RuleBasedAgent())
    first = runner.run()
    assert first[0].duration_s > 0
    mtimes = {p.name: p.stat().st_mtime_ns for p in (tmp_path / "runs" / "run1" / "results").glob("*.json")}
    resumed = _runner(runner_env, lambda: RuleBasedAgent(), resume=True)
    second = resumed.run()
    assert [o.task.task_id for o in first] == [o.task.task_id for o in second]
    mtimes_after = {p.name: p.stat().st_mtime_ns for p in (tmp_path / "runs" / "run1" / "results").glob("*.json")}
    assert mtimes == mtimes_after  # 缓存命中时不应重写结果


def test_resume_invalidated_by_task_change(runner_env, tmp_path):
    _runner(runner_env, lambda: RuleBasedAgent(), resume=False).run()
    changed = _task_dict()
    changed["input"]["instruction"] = "a different instruction"
    (runner_env / "tasks" / "t1.json").write_text(json.dumps(changed), encoding="utf-8")
    resumed = _runner(runner_env, lambda: RuleBasedAgent(), resume=True)
    data = load_json(tmp_path / "runs" / "run1" / "results" / "runner_task_001.json")
    assert data["task_fingerprint"]  # 存在指纹
    outcomes = resumed.run()
    assert len(outcomes) == 2


def test_missing_asset_is_skipped(runner_env, tmp_path):
    (runner_env / "tasks" / "t3.json").write_text(
        json.dumps(_task_dict("runner_task_003", asset_id="missing_asset")), encoding="utf-8"
    )
    lib = load_json(runner_env / "asset_library.json")
    lib["assets"].append({"asset_id": "missing_asset", "path": "nope.npz"})
    (runner_env / "asset_library.json").write_text(json.dumps(lib), encoding="utf-8")
    runner = _runner(runner_env, lambda: RuleBasedAgent(), on_missing_asset="skip")
    outcomes = {o.task.task_id: o for o in runner.run()}
    assert outcomes["runner_task_003"].status == "skipped"


def test_single_mode_runs_one_task(runner_env):
    runner = _runner(runner_env, lambda: RuleBasedAgent())
    runner.config.mode = "single"
    outcomes = runner.run()
    assert len(outcomes) == 1


def test_full_mode_uses_split(runner_env):
    runner = _runner(runner_env, lambda: RuleBasedAgent())
    runner.config.mode = "full"
    runner.config.split = "test"
    assert len(runner.run()) == 2


def test_trace_contains_no_ground_truth(runner_env, tmp_path):
    """轨迹里 Agent 可见的部分（agent / environment / initial_state / events / task）不含 GT。

    评测用任务单独放在 ``scoring_task``，只有 Replay/Evaluator 会读取它。
    """
    runner = _runner(runner_env, lambda: RuleBasedAgent())
    runner.run()
    for path in (tmp_path / "runs" / "run1" / "traces").glob("*.json"):
        data = load_json(path)
        public = {k: v for k, v in data.items() if k != "scoring_task"}
        text = json.dumps(public)
        assert "_gt" not in text or all("_gt" not in k for k in _keys(public))


def _keys(obj, prefix=""):
    out = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            out.append(key)
            out.extend(_keys(value))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_keys(item))
    return out


def test_environment_is_recorded_in_results(runner_env, tmp_path):
    _runner(runner_env, lambda: RuleBasedAgent()).run()
    data = load_json(sorted((tmp_path / "runs" / "run1" / "results").glob("*.json"))[0])
    assert data["environment"]["benchmark_version"]
    assert "python" in data["environment"]


# ---------------------------------------------------------------- adapters


def test_python_agent_adapter_wraps_object(runner_env):
    class Custom:
        name = "custom"

        def run(self, observation):
            return {"action": "finish", "selected_gaussians": []}

    adapter = PythonAgentAdapter(Custom())
    assert adapter.name == "custom"
    runner = _runner(runner_env, lambda: adapter)
    outcomes = runner.run()
    assert outcomes[0].agent["name"] == "custom"


def test_python_agent_adapter_wraps_function():
    adapter = PythonAgentAdapter(lambda obs: {"action": "answer", "count": 3})
    assert adapter.name == "function"
    response = AgentResponse.coerce({"count": 3})
    assert response.done and response.final == {"count": 3}


def test_parse_tool_calls_variants():
    calls = parse_tool_calls([{"tool": "a", "arguments": {"x": 1}}, {"name": "b", "arguments": '{"y": 2}'}, ["c", {"z": 3}]])
    assert [c.tool for c in calls] == ["a", "b", "c"]
    assert calls[1].arguments == {"y": 2}
    assert calls[2].arguments == {"z": 3}


def test_mcp_agent_uses_llm_fn():
    seq = [{"tool_calls": [{"tool": "describe_asset", "arguments": {}}]}, {"content": {"done": True}}]
    it = iter(seq)
    agent = MCPAgent(llm_fn=lambda messages, tools: next(it), name="mcp", call_tool=lambda name, args: {"ok": True})
    agent.initialize({"task_id": "t", "observation": {}, "constraints": {}}, [])
    r1 = agent.run(ObservationPayload(0, "task", {"observation": {}}))
    assert r1.tool_calls and r1.tool_calls[0].tool == "describe_asset"
    r2 = agent.run(ObservationPayload(1, "tool_result", {"ok": True}))
    assert r2.done and r2.final == {"done": True}


def test_vlm_single_step_does_not_call_tools():
    agent = SingleStepVLMAgent(lambda messages, images: {"content": {"action": "answer", "count": 5}})
    assert agent.capabilities.model_based is True
    agent.initialize({"task_id": "t", "observation": {"instruction": "x"}, "constraints": {}}, [])
    response = agent.run(ObservationPayload(0, "task", {"observation": {"instruction": "x"}}))
    assert response.done


def test_multi_step_vlm_emits_tool_calls():
    responder = StaticVLMResponder(
        [{"tool_calls": [{"tool": "describe_asset", "arguments": {}}]}, {"content": {"action": "finish"}}]
    )
    agent = MultiStepVLMAgent(responder)
    assert agent.capabilities.model_based is False
    agent.initialize({"task_id": "t", "observation": {}, "constraints": {}}, [])
    first = agent.run(ObservationPayload(0, "task", {"observation": {}}))
    assert first.tool_calls[0].tool == "describe_asset"
    second = agent.run(ObservationPayload(1, "tool_result", {"ok": True}))
    assert second.done


def test_closed_loop_agent_renders_after_edit():
    responder = StaticVLMResponder(
        [
            {"tool_calls": [{"tool": "select_by_region_name", "arguments": {"names": ["handle"]}}]},
            {"tool_calls": [{"tool": "set_material", "arguments": {"use_current_selection": True, "roughness": 0.2}}]},
            {"content": {"done": True}},
        ]
    )
    agent = ClosedLoopAgent(responder)
    agent.initialize({"task_id": "t", "observation": {}, "constraints": {}}, [])
    agent.run(ObservationPayload(0, "task", {"observation": {}}))
    agent.run(ObservationPayload(1, "tool_result", {"ok": True}))
    response = agent.run(ObservationPayload(2, "tool_result", {"ok": True}))
    assert response.tool_calls[0].tool == "render_view"


def test_registry_builds_known_agents():
    for kind in ("random", "rule-based", "single-step-vlm", "multi-step-vlm", "closed-loop-vlm"):
        agent = build_agent({"type": kind})
        assert agent is not None
    with pytest.raises(KeyError):
        build_agent({"type": "nope"})


def test_random_agent_is_deterministic_with_seed():
    a = RandomAgent(seed=7)
    b = RandomAgent(seed=7)
    a.initialize({"task_id": "t", "observation": {"num_gaussians": 100}, "constraints": {}}, [{"name": name} for name in ("describe_asset", "select_by_threshold", "set_material", "render_view")])
    b.initialize({"task_id": "t", "observation": {"num_gaussians": 100}, "constraints": {}}, [{"name": name} for name in ("describe_asset", "select_by_threshold", "set_material", "render_view")])
    obs = ObservationPayload(0, "task", {})
    r1 = a.run(obs)
    r2 = b.run(obs)
    assert [(c.tool, c.arguments) for c in r1.tool_calls] == [(c.tool, c.arguments) for c in r2.tool_calls]


def test_asset_library_and_dataset_helpers(runner_env):
    dataset = Dataset.load(
        root=runner_env,
        tasks_root=runner_env / "tasks",
        splits_path=runner_env / "splits.json",
        asset_library_path=runner_env / "asset_library.json",
    )
    assert len(dataset.tasks) == 2
    assert dataset.tasks_for_split("test") == dataset.tasks
    assert dataset.splits.validate() == []
    assert isinstance(dataset.library, AssetLibrary)


def test_splits_star_allows_everything():
    splits = Splits(test=["*"])
    assert splits.assets("test") == ["*"]
