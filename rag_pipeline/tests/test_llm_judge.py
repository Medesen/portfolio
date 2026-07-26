"""
Test the LLM-as-judge score parsing and aggregation.

LLM-as-judge is retired in this project (Llama 3.2 3B lacked the discriminative
power to be useful, see CHANGELOG 1.3.0) and `evaluation.judge_answers` is off by
default. These tests exist anyway because the module is still shipped and still
importable, and because the defect they pin is the kind that produces plausible
numbers rather than an error: a judgment the parser could not read used to become
a neutral 3 out of 5, indistinguishable in the output from a real 3 out of 5.

The LLM is mocked throughout; nothing here needs Ollama.
"""

from pathlib import Path

import pytest

from src.evaluation.llm_judge import LLMJudge
from src.utils.config import Config


class FakeLLMClient:
    """Returns canned responses in order, recording the prompts it was given."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.prompts = []

    def generate(self, prompt, temperature=None, max_tokens=None):
        self.prompts.append(prompt)
        response = self._responses.pop(0) if self._responses else ""
        return {"response": response}


@pytest.fixture
def judge_factory(tmp_path):
    """Build an LLMJudge with a scripted client and no real config file."""

    def make(responses):
        config = Config({"generation": {"model": "test-model"}}, Path(tmp_path))
        return LLMJudge(config, llm_client=FakeLLMClient(responses))

    return make


@pytest.fixture
def judge(judge_factory):
    return judge_factory([])


# ----------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    "response,expected",
    [
        ("Score: 4\nExplanation: mostly accurate", 4.0),
        ("Score 2", 2.0),
        ("I would rate this 5/5 overall", 5.0),
        ("This is 3 out of 5", 3.0),
        ("Rating: 1", 1.0),
        ("Rate: 4", 4.0),
        ("The answer earns a 2 on this criterion", 2.0),
    ],
)
def test_parses_each_supported_format(judge, response, expected):
    score, _ = judge._parse_judgment(response)
    assert score == expected


def test_clamps_scores_outside_the_scale(judge):
    """The prompt asks for 1-5; a model that answers 9 gets pulled onto the scale."""
    assert judge._parse_judgment("Score: 9")[0] == 5.0
    assert judge._parse_judgment("Score: 0")[0] == 1.0


def test_unparseable_response_returns_none_not_a_neutral_score(judge):
    """
    The regression this file exists for.

    A response with no readable score used to return 3.0, the exact middle of
    the scale. That silently dragged every average toward the middle and was
    impossible to tell apart from a genuine 3 in the results.
    """
    score, _ = judge._parse_judgment("I'm sorry, I cannot evaluate this answer.")
    assert score is None


def test_unparseable_response_keeps_the_raw_text_as_explanation(judge):
    """A parse failure has to stay diagnosable, so the response is not discarded."""
    raw = "I'm sorry, I cannot evaluate this answer."
    score, explanation = judge._parse_judgment(raw)
    assert score is None
    assert raw in explanation


def test_criterion_with_unreadable_score_is_reported_as_failed(judge_factory):
    """`judge_answer` must route an unreadable score into failed_criteria."""
    judge = judge_factory(["Score: 4\nExplanation: good", "no score here at all"])
    result = judge.judge_answer(
        question="What does StandardScaler do?",
        answer="It standardises features.",
        context="StandardScaler removes the mean.",
        criteria=["faithfulness", "relevance"],
    )

    assert result["scores"] == {"faithfulness": 4.0}
    assert result["failed_criteria"] == ["relevance"]
    # The average covers only what was actually scored
    assert result["average_score"] == 4.0


def test_average_is_none_when_every_criterion_fails(judge_factory):
    judge = judge_factory(["unreadable", "also unreadable"])
    result = judge.judge_answer(
        question="q", answer="a", context="c", criteria=["faithfulness", "relevance"]
    )

    assert result["scores"] == {}
    assert result["failed_criteria"] == ["faithfulness", "relevance"]
    assert result["average_score"] is None


def test_empty_llm_response_still_fails_cleanly(judge_factory):
    judge = judge_factory([""])
    result = judge.judge_answer(question="q", answer="a", context="c", criteria=["overall"])

    assert result["scores"] == {}
    assert result["failed_criteria"] == ["overall"]


# ------------------------------------------------------------- aggregation


def test_summarize_skips_questions_with_no_average(judge):
    """
    Second regression: `.get("average_score", 0.0)` never applied its default,
    because judge_answer always sets the key and uses None on total failure. The
    None reached sum() and raised TypeError.
    """
    judgments = [
        {"scores": {"overall": 4.0}, "average_score": 4.0},
        {"scores": {}, "average_score": None},
        {"scores": {"overall": 2.0}, "average_score": 2.0},
    ]
    summary = judge.summarize_judgments(judgments)

    assert summary["overall_mean"] == 3.0  # mean of 4.0 and 2.0, not of 4, 0, 2
    assert summary["questions_scored"] == 2
    assert summary["questions_unscored"] == 1


def test_summarize_reports_none_when_nothing_was_scored(judge):
    summary = judge.summarize_judgments([{"scores": {}, "average_score": None}])

    assert summary["overall_mean"] is None
    assert summary["questions_scored"] == 0
    assert summary["questions_unscored"] == 1


def test_summarize_per_criterion_stats_ignore_missing_scores(judge):
    judgments = [
        {"scores": {"faithfulness": 5.0, "relevance": 3.0}, "average_score": 4.0},
        {"scores": {"faithfulness": 1.0}, "average_score": 1.0},
    ]
    summary = judge.summarize_judgments(judgments)

    assert summary["faithfulness_mean"] == 3.0
    assert summary["faithfulness_min"] == 1.0
    assert summary["faithfulness_max"] == 5.0
    # relevance was scored once; its stats reflect that one value
    assert summary["relevance_mean"] == 3.0


def test_summarize_empty_input(judge):
    assert judge.summarize_judgments([]) == {}
