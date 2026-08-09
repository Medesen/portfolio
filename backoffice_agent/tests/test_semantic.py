"""Stage 12's retrieval swap: the semantic stack behind search_policy.

Every ranking and chunking property is held offline with an injected fake
embedder, so the suite needs no model download and no [retrieval] extra.
The one test that loads the real model skips cleanly when the extra is
absent and otherwise proves the production wiring end to end, per the
house rule that offline fakes must reproduce production wiring at least
once. The runner-level test drives the real run_tasks with the fake
client, so the artifacts a semantic arm writes are exactly what a paid
run would write.
"""

from __future__ import annotations

import json
import sqlite3

import pytest
import yaml
from conftest import FakeClient, make_response
from pydantic import ValidationError

from backoffice.config_models import RunConfig
from backoffice.llm.types import ToolCall
from backoffice.run_cmd import resolve_model, run_directory_name
from backoffice.scoring import EpisodeRecord, aggregate, judge_episode, render_report
from backoffice.systems.runner import episode_toolbox, run_tasks
from backoffice.tools import TOOL_SPECS, PhantomFailureToolbox, Toolbox, UnreliableToolbox
from backoffice.tools import semantic as semantic_module
from backoffice.tools.semantic import (
    MAX_CHUNK_TOKENS,
    SEMANTIC_DESCRIPTION,
    PolicyIndex,
    SemanticSearchToolbox,
    chunk_document,
)
from backoffice.tools.toolbox import load_policies

# ---------------------------------------------------------------- fakes


# One fake token per word, plus two framing tokens, mirroring how the
# real counter includes the tokeniser's specials.
def fake_count(text: str) -> int:
    return len(text.split()) + 2


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic three-axis embedding: refunds, damage, escalation.
    Crude on purpose: the tests steer rankings by choosing words, and
    the geometry (unit vectors, dot products) matches the real thing."""
    vectors = []
    for text in texts:
        lowered = text.lower()
        vector = [
            1.0 if "refund" in lowered else 0.0,
            1.0 if "damage" in lowered else 0.0,
            1.0 if "escalat" in lowered else 0.0,
        ]
        norm = sum(component * component for component in vector) ** 0.5 or 1.0
        vectors.append([component / norm for component in vector])
    return vectors


CORPUS = {
    "alpha.md": "Refunds are allowed within thirty days.",
    "beta.md": "Damage to goods qualifies for replacement.",
    "gamma.md": "Escalate anything ambiguous to a supervisor.",
}


def fake_index(policies: dict[str, str]) -> PolicyIndex:
    return PolicyIndex.build(policies, fake_embed, fake_count)


def memory_conn() -> sqlite3.Connection:
    return sqlite3.connect(":memory:")


# ------------------------------------------------------------- chunking


def test_a_short_document_is_one_chunk_with_its_bare_name() -> None:
    index = fake_index({"only.md": "Refunds take five days."})
    (chunk,) = index.search("refund", 3)
    assert chunk.label == "only.md"
    assert chunk.text == "Refunds take five days."


def test_paragraphs_group_until_the_budget_and_never_past_it() -> None:
    paragraphs = [f"Paragraph {i} " + "word " * 100 for i in range(6)]
    chunks = chunk_document("\n\n".join(paragraphs), fake_count)
    assert len(chunks) > 1  # six 102-word paragraphs cannot be one chunk
    for chunk in chunks:
        assert fake_count(chunk) <= MAX_CHUNK_TOKENS
    # Nothing lost and order kept: reassembly gives back every paragraph.
    assert "\n\n".join(chunks) == "\n\n".join(paragraph.strip() for paragraph in paragraphs)


def test_an_oversized_paragraph_splits_on_sentence_boundaries() -> None:
    sentences = [f"Sentence number {i} carries " + "word " * 60 + "ends." for i in range(5)]
    chunks = chunk_document(" ".join(sentences), fake_count)
    assert len(chunks) > 1
    for chunk in chunks:
        assert fake_count(chunk) <= MAX_CHUNK_TOKENS


def test_an_oversized_sentence_splits_on_words_as_the_floor() -> None:
    one_sentence = "word " * 600  # no boundaries at all
    chunks = chunk_document(one_sentence, fake_count)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert fake_count(chunk) <= MAX_CHUNK_TOKENS


def test_multi_chunk_documents_number_their_parts() -> None:
    text = "\n\n".join("Refund paragraph " + "word " * 200 for _ in range(2))
    index = fake_index({"long.md": text})
    labels = {chunk.label for chunk in index.search("refund", 10)}
    assert labels == {"long.md (part 1 of 2)", "long.md (part 2 of 2)"}


# -------------------------------------------------------------- ranking


def test_the_index_ranks_by_similarity_and_repeats_exactly() -> None:
    index = fake_index(CORPUS)
    first = index.search("refund my money", 2)
    assert first[0].document == "alpha.md"
    assert [chunk.label for chunk in first] == [
        chunk.label for chunk in index.search("refund my money", 2)
    ]


def test_equal_scores_break_ties_by_document_then_part() -> None:
    # Neither document mentions any axis word: every score is zero, so
    # only the declared tie-break can order them.
    index = fake_index({"b.md": "Nothing relevant.", "a.md": "Also nothing."})
    labels = [chunk.label for chunk in index.search("refund", 2)]
    assert labels == ["a.md", "b.md"]


def test_the_chunk_and_vector_counts_must_agree() -> None:
    with pytest.raises(ValueError, match="chunks against"):
        PolicyIndex([], [[1.0]], fake_embed)


# -------------------------------------------------------------- toolbox


def test_the_swap_keeps_the_keyword_tools_degenerate_query_refusal() -> None:
    calls = []

    def factory(policies: dict[str, str]) -> PolicyIndex:
        calls.append(policies)
        return fake_index(policies)

    toolbox = SemanticSearchToolbox(memory_conn(), CORPUS, index_factory=factory)
    keyword_error = Toolbox(memory_conn(), CORPUS).execute("search_policy", {"query": "a"})
    semantic_error = toolbox.execute("search_policy", {"query": "a"})
    assert semantic_error == keyword_error  # byte-identical refusal
    assert calls == []  # refused before any index was built


def test_the_swap_returns_passages_and_builds_its_index_once() -> None:
    calls = []

    def factory(policies: dict[str, str]) -> PolicyIndex:
        calls.append(policies)
        return fake_index(policies)

    toolbox = SemanticSearchToolbox(memory_conn(), CORPUS, index_factory=factory)
    first = toolbox.execute("search_policy", {"query": "refund please"})
    second = toolbox.execute("search_policy", {"query": "damage report"})
    assert len(calls) == 1  # lazily built, then cached on the instance
    assert first["documents"][0]["name"] == "alpha.md"
    assert first["matched_documents"] == len(first["documents"])
    assert second["documents"][0]["name"] == "beta.md"
    assert set(first) == {"documents", "matched_documents"}  # the keyword tool's keys


def test_the_model_is_told_the_truth_about_the_swap() -> None:
    """wire_specs swaps exactly one description: the swapped tool's. The
    injection layers deliberately keep the stock specs, because their
    point is that the model must not be told."""
    semantic = SemanticSearchToolbox(memory_conn(), CORPUS, index_factory=fake_index)
    by_name = {spec.name: spec for spec in semantic.wire_specs}
    stock = {spec.name: spec for spec in TOOL_SPECS}
    assert by_name["search_policy"].description == SEMANTIC_DESCRIPTION
    assert by_name["search_policy"].parameters == stock["search_policy"].parameters
    for name, spec in stock.items():
        if name != "search_policy":
            assert by_name[name] == spec
    assert Toolbox(memory_conn(), CORPUS).wire_specs == list(TOOL_SPECS)
    assert PhantomFailureToolbox(memory_conn(), CORPUS).wire_specs == list(TOOL_SPECS)
    unreliable = UnreliableToolbox(memory_conn(), CORPUS, rate=0.5, seed="s")
    assert unreliable.wire_specs == list(TOOL_SPECS)


def test_both_descriptions_share_the_policy_list_and_the_instruction() -> None:
    """The mechanism sentences differ because the mechanism differs; the
    rest must not drift apart, or the two arms' prompts would diverge in
    more than the one declared way."""
    keyword = next(spec for spec in TOOL_SPECS if spec.name == "search_policy").description
    for shared in (
        "Policies cover the refund window, the approval threshold, ",
        "Consult the relevant policy before acting; it defines what you are allowed to do.",
        "at most 3",
    ):
        assert shared in keyword
        assert shared in SEMANTIC_DESCRIPTION


# ------------------------------------------------------ config boundary


def test_semantic_retrieval_needs_the_agent_arm() -> None:
    for system in ("s0", "s1"):
        with pytest.raises(ValidationError, match="needs system=s2"):
            RunConfig(system=system, retrieval="semantic")
    assert RunConfig(system="s2", retrieval="semantic").retrieval == "semantic"


def test_semantic_retrieval_refuses_the_injection_layers() -> None:
    with pytest.raises(ValidationError, match="must run clean"):
        RunConfig(system="s2", retrieval="semantic", failure_rate=0.1)
    with pytest.raises(ValidationError, match="must run clean"):
        RunConfig(system="s2", retrieval="semantic", phantom_failure=True)


def test_the_default_is_keyword_everywhere() -> None:
    assert RunConfig().retrieval == "keyword"
    with pytest.raises(ValidationError):
        RunConfig(system="s2", retrieval="hybrid")  # only the two declared stacks exist


def test_episode_toolbox_serves_the_swap_and_refuses_the_mixtures(tasks: list[dict]) -> None:
    task = tasks[0]
    conn = memory_conn()
    built = episode_toolbox(conn, CORPUS, task, 0.0, 0, retrieval="semantic")
    assert type(built) is SemanticSearchToolbox
    with pytest.raises(ValueError, match="runs clean"):
        episode_toolbox(conn, CORPUS, task, 0.2, 0, retrieval="semantic")
    with pytest.raises(ValueError, match="runs clean"):
        episode_toolbox(conn, CORPUS, task, 0.0, 0, phantom_failure=True, retrieval="semantic")


def test_the_run_directory_carries_the_condition_only_when_it_is_one() -> None:
    stamp = "20260807-120000"
    plain = run_directory_name(RunConfig(system="s2"), "gpt-5-mini", stamp)
    swapped = run_directory_name(RunConfig(system="s2", retrieval="semantic"), "gpt-5-mini", stamp)
    assert "retrieval" not in plain
    assert swapped == "s2-gpt-5-mini-retrieval-semantic-20260807-120000"


def test_the_run_directory_never_carries_a_colon() -> None:
    """The llama label contains one, evidence directories get committed,
    and a committed colon breaks every Windows checkout. Found live by
    the 2026-08-07 local smoke."""
    name = run_directory_name(RunConfig(system="s2"), "llama3.2:3b", "20260807-120000")
    assert name == "s2-llama3.2-3b-20260807-120000"
    assert ":" not in name


def test_the_report_states_the_retrieval_stack(tasks: list[dict]) -> None:
    """Like the injection lines: the committed report must say which
    stack ranked the policies without the reader opening the snapshot."""
    records = [
        EpisodeRecord(verdict=judge_episode(task, {}), declared_depth=task["declared_depth"])
        for task in tasks[:2]
    ]
    report = aggregate(records, n_boot=50)
    assert "policy retrieval: keyword" in render_report(report)
    assert "policy retrieval: semantic (rag_pipeline stack)" in render_report(
        report, retrieval="semantic"
    )


# ------------------------------------------------------- runner, end to end


def test_a_semantic_arm_writes_the_artifacts_a_paid_run_would(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory_calls: list[dict[str, str]] = []

    def recording_factory(policies: dict[str, str]) -> PolicyIndex:
        factory_calls.append(policies)
        return fake_index(policies)

    monkeypatch.setattr(semantic_module, "policy_index", recording_factory)
    cfg = RunConfig(system="s2", model_label="gpt-5-mini", limit=1, n_boot=50, retrieval="semantic")
    search = ToolCall(
        id="call-0",
        name="search_policy",
        arguments={"query": "refund window"},
        raw_arguments=json.dumps({"query": "refund window"}),
    )
    client = FakeClient(responses=[make_response((search,)), make_response(())])
    run_dir = tmp_path / "s2-gpt-5-mini-retrieval-semantic-20260807-120000"
    run_dir.mkdir()
    (run_dir / "run.config.yaml").write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=True))
    run_tasks(cfg, resolve_model("gpt-5-mini"), client, run_dir)

    # The wire carried the swapped description: the model was told the truth.
    wire = {spec.name: spec.description for spec in client.seen[0]["tools"]}
    assert wire["search_policy"] == SEMANTIC_DESCRIPTION

    # The search went through the patched factory (the seam the
    # production policy_index sits behind), exactly once, over the real
    # policy corpus, and returned the keyword tool's result shape.
    assert len(factory_calls) == 1
    assert "refund-window.md" in factory_calls[0]
    first_line = json.loads((run_dir / "calls.jsonl").read_text().splitlines()[0])
    (executed,) = first_line["executed"]
    assert executed["name"] == "search_policy"
    result = json.loads(executed["result"])
    assert result["matched_documents"] == len(result["documents"]) == 3

    # The committed report states the condition.
    assert "policy retrieval: semantic (rag_pipeline stack)" in (run_dir / "report.txt").read_text()


def test_resolve_model_knows_the_ladder_rungs() -> None:
    for label in ("gpt-5", "gpt-5-minimal", "gpt-5-nano", "llama3.2:3b"):
        assert resolve_model(label).label == label
    with pytest.raises(SystemExit, match="no model labelled"):
        resolve_model("gpt-6")


# ------------------------------------------------- the real model, once


def test_the_production_stack_wires_up_and_ranks_sanely() -> None:
    """The one real-model test (house rule: fakes must reproduce
    production wiring at least once). Skips cleanly when the [retrieval]
    extra is not installed; otherwise proves the cache, the corpus
    coverage, determinism, and that an obvious question surfaces the
    obviously relevant policy."""
    pytest.importorskip("sentence_transformers")
    policies = load_policies()
    index = semantic_module.policy_index(policies)
    assert semantic_module.policy_index(policies) is index  # one build per corpus
    assert index.n_documents == len(policies)
    assert index.n_chunks >= index.n_documents
    query = "How long after delivery can a customer still get their money back?"
    results = index.search(query, 3)
    assert [chunk.label for chunk in results] == [chunk.label for chunk in index.search(query, 3)]
    assert any(chunk.document == "refund-window.md" for chunk in results)
