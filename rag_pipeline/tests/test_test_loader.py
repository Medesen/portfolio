"""Tests for the evaluation test-set loader and its validation guards.

The gold doc_id resolution check is the important one here. Before it existed,
17 of the test set's 70 gold document IDs named documents the preprocessing
stage never emitted, so no retriever could ever match them and the achievable
recall was silently capped at a mean of 0.757. These tests pin that check down.
"""

import json

import pytest

from src.evaluation.test_loader import TestLoader, TestQuestion
from src.utils.config import Config, load_config


QUESTION_TEMPLATE = {
    "id": "q001",
    "question": "What does StandardScaler do?",
    "expected_topics": ["preprocessing", "standardization"],
    "relevant_doc_ids": ["modules__preprocessing"],
    "difficulty": "easy",
    "category": "factual",
}


def _write_config(tmp_path, processed_dir="data/processed"):
    """Build a Config rooted at a temporary tree.

    Constructed directly rather than via load_config so these tests exercise the
    loader, not the YAML schema validator (which has its own tests).
    """
    config_dict = {
        "paths": {
            "corpus_root": "data/corpus",
            "processed_dir": processed_dir,
            "state_dir": "data/state",
            "logs_dir": "logs",
            "vector_store_dir": "data/vector_store",
        },
        "evaluation": {"test_set_path": "data/evaluation/test_set.json"},
    }
    return Config(config_dict, tmp_path)


def _write_processed_docs(tmp_path, doc_ids, doc_type="guide"):
    """Create processed-document JSON files named after their doc_id."""
    target = tmp_path / "data" / "processed" / doc_type
    target.mkdir(parents=True, exist_ok=True)
    for doc_id in doc_ids:
        (target / f"{doc_id}.json").write_text(
            json.dumps({"doc_id": doc_id, "content": "x"}), encoding="utf-8"
        )


def _write_test_set(tmp_path, questions):
    target = tmp_path / "data" / "evaluation"
    target.mkdir(parents=True, exist_ok=True)
    path = target / "test_set.json"
    path.write_text(
        json.dumps({"version": "test", "questions": questions}), encoding="utf-8"
    )
    return path


def _question(**overrides):
    data = dict(QUESTION_TEMPLATE)
    data.update(overrides)
    return data


class TestGoldDocIdResolution:
    """The check that gold labels name documents that actually exist."""

    def test_passes_when_every_gold_id_resolves(self, tmp_path):
        config = _write_config(tmp_path)
        _write_processed_docs(tmp_path, ["modules__preprocessing"])
        loader = TestLoader(config)

        questions = [TestQuestion.from_dict(_question())]

        assert loader.validate_test_set(questions) is True

    def test_fails_when_a_gold_id_does_not_exist(self, tmp_path):
        config = _write_config(tmp_path)
        _write_processed_docs(tmp_path, ["modules__preprocessing"])
        loader = TestLoader(config)

        # This is the exact shape of the original defect: the test set names the
        # API page with underscores, preprocessing emits it with dots.
        questions = [
            TestQuestion.from_dict(
                _question(
                    relevant_doc_ids=[
                        "modules__preprocessing",
                        "api__sklearn_preprocessing_StandardScaler",
                    ]
                )
            )
        ]

        assert loader.validate_test_set(questions) is False

    def test_skips_check_when_corpus_not_yet_processed(self, tmp_path):
        """Validation must not fail merely because preprocessing has not run."""
        config = _write_config(tmp_path)
        loader = TestLoader(config)

        questions = [
            TestQuestion.from_dict(_question(relevant_doc_ids=["anything_at_all"]))
        ]

        assert loader.get_corpus_doc_ids() is None
        assert loader.validate_test_set(questions) is True

    def test_get_corpus_doc_ids_reads_filename_stems(self, tmp_path):
        config = _write_config(tmp_path)
        _write_processed_docs(tmp_path, ["doc_a", "doc_b"], doc_type="guide")
        _write_processed_docs(tmp_path, ["doc_c"], doc_type="api")
        loader = TestLoader(config)

        assert loader.get_corpus_doc_ids() == {"doc_a", "doc_b", "doc_c"}


class TestLoadTestSetValidation:
    """load_test_set must refuse a broken answer key by default."""

    def test_raises_on_unresolvable_gold_id(self, tmp_path):
        config = _write_config(tmp_path)
        _write_processed_docs(tmp_path, ["modules__preprocessing"])
        path = _write_test_set(
            tmp_path, [_question(relevant_doc_ids=["does_not_exist"])]
        )
        loader = TestLoader(config)

        with pytest.raises(ValueError, match="failed validation"):
            loader.load_test_set(path=path)

    def test_validate_false_bypasses_the_guard(self, tmp_path):
        config = _write_config(tmp_path)
        _write_processed_docs(tmp_path, ["modules__preprocessing"])
        path = _write_test_set(
            tmp_path, [_question(relevant_doc_ids=["does_not_exist"])]
        )
        loader = TestLoader(config)

        questions = loader.load_test_set(path=path, validate=False)

        assert len(questions) == 1

    def test_loads_a_valid_test_set(self, tmp_path):
        config = _write_config(tmp_path)
        _write_processed_docs(tmp_path, ["modules__preprocessing"])
        path = _write_test_set(tmp_path, [_question()])
        loader = TestLoader(config)

        questions = loader.load_test_set(path=path)

        assert len(questions) == 1
        assert questions[0].id == "q001"


class TestOtherValidations:
    """Pre-existing validation rules, previously untested."""

    def test_empty_test_set_is_invalid(self, tmp_path):
        loader = TestLoader(_write_config(tmp_path))
        assert loader.validate_test_set([]) is False

    def test_duplicate_question_ids_are_invalid(self, tmp_path):
        config = _write_config(tmp_path)
        _write_processed_docs(tmp_path, ["modules__preprocessing"])
        loader = TestLoader(config)

        questions = [
            TestQuestion.from_dict(_question(id="q001")),
            TestQuestion.from_dict(_question(id="q001")),
        ]

        assert loader.validate_test_set(questions) is False

    def test_empty_question_text_is_invalid(self, tmp_path):
        config = _write_config(tmp_path)
        _write_processed_docs(tmp_path, ["modules__preprocessing"])
        loader = TestLoader(config)

        questions = [TestQuestion.from_dict(_question(question="   "))]

        assert loader.validate_test_set(questions) is False


class TestShippedTestSet:
    """Guard the real evaluation answer key, not just synthetic fixtures."""

    def test_shipped_test_set_gold_ids_all_resolve(self):
        """Every gold doc_id in the committed test set must exist in the corpus.

        This is the regression test for the capped-recall defect. If it fails,
        the published evaluation numbers are understated.
        """
        loader = TestLoader(load_config())

        corpus_doc_ids = loader.get_corpus_doc_ids()
        if corpus_doc_ids is None:
            pytest.skip("Processed corpus not available; run preprocessing first")

        questions = loader.load_test_set(validate=False)
        unresolved = {
            doc_id
            for q in questions
            for doc_id in q.relevant_doc_ids
            if doc_id not in corpus_doc_ids
        }

        assert not unresolved, (
            f"Gold doc_ids missing from the corpus: {sorted(unresolved)}. "
            f"These can never be retrieved, so they cap the achievable recall."
        )
