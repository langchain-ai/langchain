import pytest

from langchain_classic.agents import agent_toolkits
from langchain_classic.agents.agent_toolkits import DEPRECATED_AGENTS

EXPECTED_ALL = [
    "AINetworkToolkit",
    "AmadeusToolkit",
    "AzureCognitiveServicesToolkit",
    "FileManagementToolkit",
    "GmailToolkit",
    "JiraToolkit",
    "JsonToolkit",
    "MultionToolkit",
    "NasaToolkit",
    "NLAToolkit",
    "O365Toolkit",
    "OpenAPIToolkit",
    "PlayWrightBrowserToolkit",
    "PowerBIToolkit",
    "SlackToolkit",
    "SteamToolkit",
    "SQLDatabaseToolkit",
    "SparkSQLToolkit",
    "VectorStoreInfo",
    "VectorStoreRouterToolkit",
    "VectorStoreToolkit",
    "ZapierToolkit",
    "create_json_agent",
    "create_openapi_agent",
    "create_pbi_agent",
    "create_pbi_chat_agent",
    "create_spark_sql_agent",
    "create_sql_agent",
    "create_vectorstore_agent",
    "create_vectorstore_router_agent",
    "create_conversational_retrieval_agent",
    "create_retriever_tool",
]


def test_imports() -> None:
    assert sorted(agent_toolkits.__all__) == sorted(EXPECTED_ALL)


@pytest.mark.parametrize("name", DEPRECATED_AGENTS)
def test_moved_agent_raises_import_error(name: str) -> None:
    old_path = f"langchain_classic.agents.agent_toolkits.{name}"
    new_path = f"langchain_experimental.agents.agent_toolkits.{name}"
    with pytest.raises(ImportError) as exc_info:
        getattr(agent_toolkits, name)
    msg = str(exc_info.value)
    assert f"{name} has been moved to langchain_experimental" in msg
    assert f"`{old_path}` to `{new_path}`" in msg


def test_moved_agent_from_import_raises_import_error() -> None:
    with pytest.raises(ImportError, match="create_csv_agent has been moved"):
        __import__(
            "langchain_classic.agents.agent_toolkits",
            fromlist=["create_csv_agent"],
        )
