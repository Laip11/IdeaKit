"""Milestone 0 smoke tests verifying core schemas, YAML configs, operator combinators, and engines."""

from __future__ import annotations

from pathlib import Path

import pytest

import ideakit
from ideakit import (
    BaseOperator,
    CSResearchProposal,
    IdeaCard,
    IdeaKitConfig,
    IdeaSeed,
    IdeationState,
    LoopEngine,
    PaperRecord,
    PipelineEngine,
    register_method,
    register_operator,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_yaml_configs_load_cleanly() -> None:
    vllm_cfg = IdeaKitConfig.from_yaml(REPO_ROOT / "configs" / "vllm_local.yaml")
    assert vllm_cfg.routing.default_llm.provider == "vllm"
    assert vllm_cfg.routing.default_llm.base_url == "http://127.0.0.1:8000/v1"
    assert vllm_cfg.routing.embedding.model == "BAAI/bge-m3"

    cloud_cfg = IdeaKitConfig.from_yaml(REPO_ROOT / "configs" / "cloud_api.example.yaml")
    assert cloud_cfg.routing.get_llm("critic").model == "deepseek-reasoner"


def test_progressive_three_tier_schemas_and_knowledge() -> None:
    state = IdeationState(topic="KV-cache compression for reasoning models", num_ideas=2)
    state.knowledge.paper_pool.add_papers(
        [PaperRecord(paper_id="W1", title="Test Paper", year=2025, concepts=["KV Cache", "Quantization"])]
    )
    state.knowledge.concept_graph.add_edge("KV Cache", "Quantization", weight=2.0, paper_ids=["W1"])
    assert len(state.knowledge.paper_pool.all_papers()) == 1
    assert "KV Cache" in state.knowledge.concept_graph.concepts


@pytest.mark.asyncio
async def test_operator_pipe_parallel_loop_and_custom_registration() -> None:
    @register_operator("mock_seed_proposer_a")
    class MockProposerA(BaseOperator):
        async def arun(self, state: IdeationState) -> IdeationState:
            state.seeds.append(
                IdeaSeed(seed_id="s_a", title="Idea A", bottleneck="B1", core_insight="I1")
            )
            state.ledger.record_llm_usage(prompt_tokens=100, completion_tokens=50)
            return state

    @register_operator("mock_seed_proposer_b")
    class MockProposerB(BaseOperator):
        async def arun(self, state: IdeationState) -> IdeationState:
            state.seeds.append(
                IdeaSeed(seed_id="s_b", title="Idea B", bottleneck="B2", core_insight="I2")
            )
            state.ledger.record_llm_usage(prompt_tokens=120, completion_tokens=60)
            return state

    @register_operator("mock_card_refiner")
    class MockRefiner(BaseOperator):
        async def arun(self, state: IdeationState) -> IdeationState:
            if not state.cards:
                for s in state.seeds:
                    state.cards.append(
                        IdeaCard(
                            card_id=f"card_{s.seed_id}",
                            seed_id=s.seed_id,
                            title=s.title,
                            research_question="RQ",
                            motivation_and_gap=s.bottleneck,
                            core_method=s.core_insight,
                            experiment_outline="Exp",
                        )
                    )
            for c in state.cards:
                c.scores["round"] = c.scores.get("round", 0.0) + 1.0
            return state

    @register_operator("mock_proposal_finalizer")
    class MockFinalizer(BaseOperator):
        async def arun(self, state: IdeationState) -> IdeationState:
            state.proposals = [
                CSResearchProposal(
                    proposal_id=f"prop_{c.card_id}",
                    card_id=c.card_id,
                    title=c.title,
                    research_question=c.research_question,
                    sota_bottleneck_analysis=c.motivation_and_gap,
                    formal_method_design=c.core_method,
                    mvp_pilot_experiment=c.experiment_outline,
                )
                for c in state.cards
            ]
            return state

    @register_method(
        "mock_composite_method",
        venue="UnitTest",
        official_repo="Laip11/IdeaKit",
        engine_type="PipelineEngine",
    )
    def build_mock_method() -> BaseOperator:
        return PipelineEngine(
            [
                MockProposerA() & MockProposerB(),
                LoopEngine(MockRefiner(), max_iters=2),
                MockFinalizer(),
            ]
        )

    result = await ideakit.agenerate("Speculative decoding", method="mock_composite_method", num_ideas=2)
    assert len(result.seeds) == 2
    assert len(result.cards) == 2
    assert result.cards[0].scores["round"] == 2.0
    assert len(result.proposals) == 2
    assert result.budget_summary["llm_calls"] == 2
    assert result.budget_summary["prompt_tokens"] == 220
