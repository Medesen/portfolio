"""Test set loader and validator for evaluation framework."""

from __future__ import annotations
from typing import List, Dict, Any, Optional
from pathlib import Path
import json

from ..utils.logger import get_logger


class TestQuestion:
    """Data class representing a test question."""

    # Not a pytest test class despite the name; stops pytest trying to collect it.
    __test__ = False


    def __init__(
        self,
        id: str,
        question: str,
        expected_topics: List[str],
        relevant_doc_ids: List[str],
        difficulty: str,
        category: str
    ):
        self.id = id
        self.question = question
        self.expected_topics = expected_topics
        self.relevant_doc_ids = relevant_doc_ids
        self.difficulty = difficulty
        self.category = category
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "question": self.question,
            "expected_topics": self.expected_topics,
            "relevant_doc_ids": self.relevant_doc_ids,
            "difficulty": self.difficulty,
            "category": self.category
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TestQuestion:
        """Create from dictionary."""
        return cls(
            id=data["id"],
            question=data["question"],
            expected_topics=data["expected_topics"],
            relevant_doc_ids=data["relevant_doc_ids"],
            difficulty=data["difficulty"],
            category=data["category"]
        )


class TestLoader:
    """Loads and validates test sets for RAG evaluation."""

    # Not a pytest test class despite the name; stops pytest trying to collect it.
    __test__ = False


    def __init__(self, config, logger_name: str = "test_loader"):
        """
        Initialize test loader.
        
        Args:
            config: Configuration object
            logger_name: Logger name
        """
        self.config = config
        self.logger = get_logger(logger_name)
        
        # Get test set path from config
        test_set_path = config.get("evaluation.test_set_path", "data/evaluation/test_set.json")
        self.test_set_path = config.base_path / test_set_path
        
        self.logger.info(f"Test loader initialized with path: {self.test_set_path}")
    
    def load_test_set(
        self,
        path: Optional[Path] = None,
        validate: bool = True,
    ) -> List[TestQuestion]:
        """
        Load test set from JSON file.

        Args:
            path: Optional path to test set (uses default if None)
            validate: Run validate_test_set and raise if it fails. Defaults to True
                so no evaluation can run against a broken answer key by accident.

        Returns:
            List of TestQuestion objects

        Raises:
            FileNotFoundError: If test set file doesn't exist
            ValueError: If test set is invalid
        """
        path = path or self.test_set_path
        
        if not path.exists():
            raise FileNotFoundError(f"Test set not found: {path}")
        
        self.logger.info(f"Loading test set from: {path}")
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Validate structure
        if "questions" not in data:
            raise ValueError("Test set must contain 'questions' field")
        
        # Parse questions
        questions = []
        for q_data in data["questions"]:
            try:
                question = TestQuestion.from_dict(q_data)
                questions.append(question)
            except KeyError as e:
                self.logger.warning(f"Skipping invalid question {q_data.get('id', 'unknown')}: missing field {e}")
                continue
        
        self.logger.info(f"Loaded {len(questions)} questions from test set")

        # Validate before returning: an unvalidated test set can silently understate
        # every metric computed from it, which is worse than failing loudly here.
        if validate and not self.validate_test_set(questions):
            raise ValueError(
                f"Test set at {path} failed validation (see logged errors above). "
                f"Pass validate=False to load it anyway."
            )

        # Log statistics
        self._log_statistics(questions)

        return questions
    
    def _log_statistics(self, questions: List[TestQuestion]) -> None:
        """Log statistics about the test set."""
        
        # Count by category
        categories = {}
        for q in questions:
            categories[q.category] = categories.get(q.category, 0) + 1
        
        # Count by difficulty
        difficulties = {}
        for q in questions:
            difficulties[q.difficulty] = difficulties.get(q.difficulty, 0) + 1
        
        self.logger.info("Test set statistics:")
        self.logger.info(f"  Total questions: {len(questions)}")
        self.logger.info(f"  By category: {categories}")
        self.logger.info(f"  By difficulty: {difficulties}")
    
    def filter_by_category(
        self,
        questions: List[TestQuestion],
        category: str
    ) -> List[TestQuestion]:
        """
        Filter questions by category.
        
        Args:
            questions: List of questions
            category: Category to filter by
            
        Returns:
            Filtered list of questions
        """
        filtered = [q for q in questions if q.category == category]
        self.logger.info(f"Filtered to {len(filtered)} questions in category '{category}'")
        return filtered
    
    def filter_by_difficulty(
        self,
        questions: List[TestQuestion],
        difficulty: str
    ) -> List[TestQuestion]:
        """
        Filter questions by difficulty.
        
        Args:
            questions: List of questions
            difficulty: Difficulty to filter by
            
        Returns:
            Filtered list of questions
        """
        filtered = [q for q in questions if q.difficulty == difficulty]
        self.logger.info(f"Filtered to {len(filtered)} questions with difficulty '{difficulty}'")
        return filtered
    
    def get_question_by_id(
        self,
        questions: List[TestQuestion],
        question_id: str
    ) -> Optional[TestQuestion]:
        """
        Get a specific question by ID.
        
        Args:
            questions: List of questions
            question_id: Question ID
            
        Returns:
            TestQuestion or None if not found
        """
        for q in questions:
            if q.id == question_id:
                return q
        return None
    
    def get_corpus_doc_ids(self) -> Optional[set]:
        """
        Collect the document IDs the preprocessing stage actually emitted.

        Processed documents are written as ``<processed_dir>/<doc_type>/<doc_id>.json``,
        so the filename stem is the doc_id and no JSON parsing is needed.

        Returns:
            Set of doc_ids, or None if the processed corpus is not available yet
            (i.e. preprocessing has not been run, so nothing can be checked).
        """
        try:
            processed_dir = self.config.get_path("paths.processed_dir")
        except Exception:  # pragma: no cover - config shape varies in unit tests
            return None

        if processed_dir is None or not Path(processed_dir).exists():
            return None

        doc_ids = {p.stem for p in Path(processed_dir).rglob("*.json")}
        return doc_ids or None

    def validate_test_set(self, questions: List[TestQuestion]) -> bool:
        """
        Validate test set for completeness and consistency.

        Args:
            questions: List of questions to validate

        Returns:
            True if valid, False otherwise
        """
        if not questions:
            self.logger.error("Test set is empty")
            return False

        # Check for duplicate IDs
        ids = [q.id for q in questions]
        if len(ids) != len(set(ids)):
            self.logger.error("Test set contains duplicate question IDs")
            return False

        # Check all questions have required fields
        for q in questions:
            if not q.question or not q.question.strip():
                self.logger.error(f"Question {q.id} has empty question text")
                return False

            if not q.expected_topics:
                self.logger.warning(f"Question {q.id} has no expected topics")

            if not q.relevant_doc_ids:
                self.logger.warning(f"Question {q.id} has no relevant doc IDs")

        # Check every gold doc_id resolves to a document that actually exists.
        #
        # This is the check whose absence let a silent defect ship: 17 of 70 gold
        # IDs named documents the pipeline never emitted, because the test set used
        # an `api__sklearn_X_Y` form while preprocessing emits
        # `modules__generated__sklearn.X.Y`, and because three namespaces the
        # questions asked about were being pruned out of the corpus entirely.
        # Unmatchable gold IDs cannot be retrieved by any system, so they cap the
        # achievable recall (mean ceiling was 0.757) while looking like a model
        # failure rather than a labelling one. See CHANGELOG Iteration 6.
        corpus_doc_ids = self.get_corpus_doc_ids()
        if corpus_doc_ids is None:
            self.logger.warning(
                "Processed corpus not found; skipping gold doc_id resolution check. "
                "Run preprocessing before trusting evaluation results."
            )
        else:
            unresolved = {
                doc_id
                for q in questions
                for doc_id in q.relevant_doc_ids
                if doc_id not in corpus_doc_ids
            }
            if unresolved:
                affected = [
                    q.id
                    for q in questions
                    if any(d in unresolved for d in q.relevant_doc_ids)
                ]
                self.logger.error(
                    f"{len(unresolved)} gold doc_id(s) do not exist in the processed "
                    f"corpus and can never be retrieved, which silently caps recall. "
                    f"Affected questions: {', '.join(sorted(affected))}. "
                    f"Unresolved IDs: {', '.join(sorted(unresolved))}"
                )
                return False

        self.logger.info("Test set validation passed")
        return True

