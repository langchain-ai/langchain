import pytest

from langchain_core.utils.env import env_var_is_set, get_from_dict_or_env


def test_get_from_dict_or_env() -> None:
    assert (
        get_from_dict_or_env(
            {
                "a": "foo",
            },
            ["a"],
            "__SOME_KEY_IN_ENV",
        )
        == "foo"
    )

    assert (
        get_from_dict_or_env(
            {
                "a": "foo",
            },
            ["b", "a"],
            "__SOME_KEY_IN_ENV",
        )
        == "foo"
    )

    assert (
        get_from_dict_or_env(
            {
                "a": "foo",
            },
            "a",
            "__SOME_KEY_IN_ENV",
        )
        == "foo"
    )

    assert (
        get_from_dict_or_env(
            {
                "a": "foo",
            },
            "not exists",
            "__SOME_KEY_IN_ENV",
            default="default",
        )
        == "default"
    )

    # Not the most obvious behavior, but
    # this is how it works right now
    with pytest.raises(
        ValueError,
        match="Did not find not exists, "
        "please add an environment variable `__SOME_KEY_IN_ENV` which contains it, "
        "or pass `not exists` as a named parameter",
    ):
        assert (
            get_from_dict_or_env(
                {
                    "a": "foo",
                },
                "not exists",
                "__SOME_KEY_IN_ENV",
            )
            is None
        )


@pytest.mark.parametrize("value", ["", "0", "false", "False", "FALSE", "fAlSe"])
def test_env_var_is_set_false_values(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("LC_TEST_ENV_VAR_FLAG", value)
    assert env_var_is_set("LC_TEST_ENV_VAR_FLAG") is False


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes"])
def test_env_var_is_set_true_values(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("LC_TEST_ENV_VAR_FLAG", value)
    assert env_var_is_set("LC_TEST_ENV_VAR_FLAG") is True


def test_env_var_is_set_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LC_TEST_ENV_VAR_FLAG", raising=False)
    assert env_var_is_set("LC_TEST_ENV_VAR_FLAG") is False
