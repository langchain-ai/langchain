"""Tests for model profile types and utilities."""

import warnings
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from typing_extensions import override

from langchain_core.language_models import LangSmithParams, ModelDeprecationWarning
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.language_models.model_profile import (
    ModelProfile,
    _warn_if_deprecated_profile,
    _warn_unknown_profile_keys,
    _warned_deprecated_models,
)


class TestModelProfileExtraAllow:
    """Verify extra='allow' on ModelProfile TypedDict."""

    def test_accepts_declared_keys(self) -> None:
        profile: ModelProfile = {"max_input_tokens": 100, "tool_calling": True}
        assert profile["max_input_tokens"] == 100

    def test_extra_keys_accepted_via_typed_dict(self) -> None:
        """ModelProfile TypedDict allows extra keys at construction."""
        profile = ModelProfile(
            max_input_tokens=100,
            unknown_future_field="value",  # type: ignore[typeddict-unknown-key]
        )
        assert profile["unknown_future_field"] == "value"  # type: ignore[typeddict-item]

    def test_extra_keys_survive_pydantic_validation(self) -> None:
        """Extra keys pass through even when parent model forbids extras."""

        class StrictModel(BaseModel):
            model_config = ConfigDict(extra="forbid")
            profile: ModelProfile | None = Field(default=None)

        m = StrictModel(
            profile={
                "max_input_tokens": 100,
                "unknown_future_field": True,
            }
        )
        assert m.profile is not None
        assert m.profile.get("unknown_future_field") is True


class TestWarnUnknownProfileKeys:
    """Tests for _warn_unknown_profile_keys."""

    def test_warns_on_extra_keys(self) -> None:
        profile: dict[str, Any] = {
            "max_input_tokens": 100,
            "future_field": True,
            "another": "val",
        }
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _warn_unknown_profile_keys(profile)  # type: ignore[arg-type]

        assert len(w) == 1
        assert "another" in str(w[0].message)
        assert "future_field" in str(w[0].message)
        assert "upgrading langchain-core" in str(w[0].message)

    def test_silent_on_declared_keys_only(self) -> None:
        profile: ModelProfile = {"max_input_tokens": 100, "tool_calling": True}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _warn_unknown_profile_keys(profile)

        assert len(w) == 0

    def test_silent_on_empty_profile(self) -> None:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _warn_unknown_profile_keys({})

        assert len(w) == 0

    def test_survives_get_type_hints_failure(self) -> None:
        """Falls back to silent skip on TypeError from get_type_hints."""
        profile: dict[str, Any] = {"max_input_tokens": 100, "extra": True}
        with patch(
            "langchain_core.language_models.model_profile.get_type_hints",
            side_effect=TypeError("broken"),
        ):
            _warn_unknown_profile_keys(profile)  # type: ignore[arg-type]


@pytest.fixture
def _reset_deprecated_model_warnings() -> Iterator[None]:
    """Clear the per-process dedup set so each test starts fresh."""
    _warned_deprecated_models.clear()
    yield
    _warned_deprecated_models.clear()


class _NamedFakeChatModel(FakeListChatModel):
    """Fake chat model exposing `model`, like most partner integrations."""

    model: str = "fake-model"


class _BrokenLsParamsChatModel(FakeListChatModel):
    """Fake chat model whose `_get_ls_params` raises."""

    @override
    def _get_ls_params(
        self,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> LangSmithParams:
        msg = "not ready"
        raise RuntimeError(msg)


def _deprecation_warnings(
    records: list[warnings.WarningMessage],
) -> list[warnings.WarningMessage]:
    return [r for r in records if issubclass(r.category, ModelDeprecationWarning)]


@pytest.mark.usefixtures("_reset_deprecated_model_warnings")
class TestWarnIfDeprecatedProfile:
    """Tests for _warn_if_deprecated_profile."""

    def test_warns_for_deprecated_profile(self) -> None:
        profile: ModelProfile = {"name": "GPT-4o", "status": "deprecated"}
        with pytest.warns(ModelDeprecationWarning) as records:
            _warn_if_deprecated_profile(profile, "gpt-4o")

        assert len(records) == 1
        assert str(records[0].message) == (
            "Model 'gpt-4o' is marked as deprecated in its model profile and "
            "may be retired by the provider. Consider migrating to a newer model."
        )

    def test_is_user_warning_not_deprecation_warning(self) -> None:
        assert issubclass(ModelDeprecationWarning, UserWarning)
        assert not issubclass(ModelDeprecationWarning, DeprecationWarning)

    def test_falls_back_to_profile_name(self) -> None:
        profile: ModelProfile = {"name": "GPT-4o", "status": "deprecated"}
        with pytest.warns(ModelDeprecationWarning, match="Model 'GPT-4o'"):
            _warn_if_deprecated_profile(profile)

    def test_warns_without_any_name(self) -> None:
        with pytest.warns(ModelDeprecationWarning, match="^This model is marked"):
            _warn_if_deprecated_profile({"status": "deprecated"})

    @pytest.mark.parametrize(
        "profile",
        [
            {"status": "active"},
            {"status": "beta"},
            {"name": "GPT-5"},
            {},
        ],
    )
    def test_silent_for_non_deprecated_profiles(self, profile: ModelProfile) -> None:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _warn_if_deprecated_profile(profile, "some-model")

        assert _deprecation_warnings(w) == []

    def test_warns_once_per_model_name(self) -> None:
        profile: ModelProfile = {"status": "deprecated"}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            for _ in range(3):
                _warn_if_deprecated_profile(profile, "model-a")
            _warn_if_deprecated_profile(profile, "model-b")

        messages = [str(r.message) for r in _deprecation_warnings(w)]
        assert len(messages) == 2
        assert "'model-a'" in messages[0]
        assert "'model-b'" in messages[1]

    def test_respects_ignore_filter(self) -> None:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            warnings.filterwarnings("ignore", category=ModelDeprecationWarning)
            _warn_if_deprecated_profile({"status": "deprecated"}, "model-a")

        assert _deprecation_warnings(w) == []

    def test_survives_message_building_failure(self) -> None:
        """A bad profile `name` is logged, not raised, and emits no warning."""
        profile: dict[str, Any] = {"status": "deprecated", "name": ["unhashable"]}
        with (
            patch(
                "langchain_core.language_models.model_profile."
                "_deprecated_model_warning_message",
                side_effect=TypeError("broken"),
            ),
            warnings.catch_warnings(record=True) as w,
        ):
            warnings.simplefilter("always")
            _warn_if_deprecated_profile(profile)  # type: ignore[arg-type]

        assert _deprecation_warnings(w) == []

    def test_non_string_profile_name_is_stringified(self) -> None:
        profile: dict[str, Any] = {"status": "deprecated", "name": ["odd", "name"]}
        with pytest.warns(ModelDeprecationWarning, match="odd"):
            _warn_if_deprecated_profile(profile)  # type: ignore[arg-type]

    def test_error_filter_raises_on_every_call(self) -> None:
        """An "error" filter must keep failing, not only on the first call."""
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=ModelDeprecationWarning)
            for _ in range(2):
                with pytest.raises(ModelDeprecationWarning):
                    _warn_if_deprecated_profile({"status": "deprecated"}, "model-a")


@pytest.mark.usefixtures("_reset_deprecated_model_warnings")
class TestChatModelDeprecatedProfileWarning:
    """`BaseChatModel` emits `ModelDeprecationWarning` from its resolved profile."""

    def test_warns_with_ls_model_name(self) -> None:
        with pytest.warns(ModelDeprecationWarning, match="Model 'old-model'"):
            _NamedFakeChatModel(
                responses=["hi"],
                model="old-model",
                profile={"name": "Old Model", "status": "deprecated"},
            )

    def test_warns_for_resolved_profile(self) -> None:
        """The check runs on profiles resolved by `_resolve_model_profile`."""

        class ResolvingModel(_NamedFakeChatModel):
            def _resolve_model_profile(self) -> ModelProfile | None:
                return {"status": "deprecated"}

        with pytest.warns(ModelDeprecationWarning, match="Model 'resolved-model'"):
            ResolvingModel(responses=["hi"], model="resolved-model")

    def test_falls_back_to_profile_name_without_model_attribute(self) -> None:
        with pytest.warns(ModelDeprecationWarning, match="Model 'Old Model'"):
            FakeListChatModel(
                responses=["hi"],
                profile={"name": "Old Model", "status": "deprecated"},
            )

    def test_survives_get_ls_params_failure(self) -> None:
        with pytest.warns(ModelDeprecationWarning, match="Model 'Old Model'"):
            model = _BrokenLsParamsChatModel(
                responses=["hi"],
                profile={"name": "Old Model", "status": "deprecated"},
            )
        assert model.profile is not None

    @pytest.mark.parametrize(
        "profile",
        [None, {"status": "active"}, {"max_input_tokens": 100}],
    )
    def test_silent_for_non_deprecated_models(
        self, profile: ModelProfile | None
    ) -> None:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _NamedFakeChatModel(responses=["hi"], profile=profile)

        assert _deprecation_warnings(w) == []

    def test_warns_once_across_instantiations(self) -> None:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            for _ in range(3):
                _NamedFakeChatModel(
                    responses=["hi"],
                    model="old-model",
                    profile={"status": "deprecated"},
                )

        assert len(_deprecation_warnings(w)) == 1

    def test_ignore_filter_silences_construction(self) -> None:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            warnings.filterwarnings("ignore", category=ModelDeprecationWarning)
            _NamedFakeChatModel(
                responses=["hi"],
                model="old-model",
                profile={"status": "deprecated"},
            )

        assert _deprecation_warnings(w) == []

    def test_skips_model_name_lookup_for_current_models(self) -> None:
        """Models that aren't deprecated never call `_get_ls_params` here."""
        with patch.object(_NamedFakeChatModel, "_get_ls_params") as get_ls_params:
            _NamedFakeChatModel(responses=["hi"], profile={"status": "active"})

        get_ls_params.assert_not_called()

    def test_error_filter_fails_construction(self) -> None:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=ModelDeprecationWarning)
            with pytest.raises(ModelDeprecationWarning):
                _NamedFakeChatModel(
                    responses=["hi"],
                    model="old-model",
                    profile={"status": "deprecated"},
                )


@pytest.mark.parametrize(
    "cache",
    [
        False,
        {"implicit": True},
        {"implicit": False, "explicit": False},
        {"explicit": {"targets": ["tool_results"], "future_option": "kept"}},
        {"future_mechanism": {"enabled": True}},
        {"implicit": {"ttl": ["30m"], "min_tokens": 1024}},
        {
            "explicit": {
                "ttl": ["5m", "1h"],
                "min_tokens": 4096,
                "max_breakpoints": 4,
                "targets": ["tools", "system", "messages"],
            }
        },
    ],
)
def test_cache_policy_survives_model_validation(cache: Any) -> None:
    """Chat models preserve advertised cache policies at runtime."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = FakeListChatModel(responses=["ok"], profile={"cache": cache})
    assert model.profile == {"cache": cache}
    assert not caught


def test_cache_policy_rejects_unsupported_mechanism() -> None:
    """An unsupported cache is represented by top-level False, not True."""
    with pytest.raises(ValidationError):
        TypeAdapter(ModelProfile).validate_python({"cache": True})
