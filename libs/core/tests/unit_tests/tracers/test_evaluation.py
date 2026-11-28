from unittest.mock import MagicMock
from uuid import uuid4

from langsmith import Client
from langsmith.evaluation.evaluator import EvaluationResult

from langchain_core.tracers.evaluation import EvaluatorCallbackHandler


def test_log_evaluation_feedback_forwards_feedback_config() -> None:
    client = MagicMock(spec=Client)
    handler = EvaluatorCallbackHandler(evaluators=[], client=client, max_concurrency=0)
    run = MagicMock()
    run.id = uuid4()
    feedback_config = {"type": "continuous", "min": 0.0, "max": 1.0}
    result = EvaluationResult(key="score", score=0.9, feedback_config=feedback_config)

    handler._log_evaluation_feedback(result, run)

    assert client.create_feedback.call_args.kwargs["feedback_config"] == feedback_config


def test_log_evaluation_feedback_forwards_unset_feedback_config() -> None:
    client = MagicMock(spec=Client)
    handler = EvaluatorCallbackHandler(evaluators=[], client=client, max_concurrency=0)
    run = MagicMock()
    run.id = uuid4()
    result = EvaluationResult(key="score", score=0.9)

    handler._log_evaluation_feedback(result, run)

    assert client.create_feedback.call_args.kwargs["feedback_config"] is None
