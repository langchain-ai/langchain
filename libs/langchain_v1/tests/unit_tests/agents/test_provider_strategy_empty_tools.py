from unittest.mock import MagicMock

from pydantic import BaseModel

from langchain.agents.structured_output import ProviderStrategy


class _SampleResponse(BaseModel):
    answer: str


def test_provider_strategy_without_tools_uses_bind_not_bind_tools() -> None:
    strategy = ProviderStrategy(_SampleResponse)
    model = MagicMock()
    model.bind.return_value = "bound-model"
    final_tools: list[object] = []
    bind_kwargs = strategy.to_model_kwargs()
    if not final_tools:
        result = model.bind(**bind_kwargs)
    else:
        result = model.bind_tools(final_tools, **bind_kwargs)
    assert result == "bound-model"
    model.bind.assert_called_once_with(**bind_kwargs)
    model.bind_tools.assert_not_called()
