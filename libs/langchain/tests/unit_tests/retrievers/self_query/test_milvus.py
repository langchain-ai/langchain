import importlib
import sys
import types
from typing import Any

import pytest
from langchain_core.structured_query import (
    Comparator,
    Comparison,
    Operation,
    Operator,
    StructuredQuery,
    Visitor,
)
from langchain_core.vectorstores import VectorStore
from typing_extensions import override

from langchain_classic.retrievers.self_query.base import _get_builtin_translator
from langchain_classic.retrievers.self_query.milvus import (
    MilvusTranslator,
    process_value,
)

DEFAULT_TRANSLATOR = MilvusTranslator()


@pytest.mark.parametrize(
    ("comparator", "value", "expected"),
    [
        (Comparator.EQ, 2, "( foo == 2 )"),
        (Comparator.EQ, True, "( foo == true )"),
        (Comparator.EQ, False, "( foo == false )"),
        (Comparator.EQ, 1.5, "( foo == 1.5 )"),
        (Comparator.GT, 2, "( foo > 2 )"),
        (Comparator.GTE, 2, "( foo >= 2 )"),
        (Comparator.LT, 2, "( foo < 2 )"),
        (Comparator.LTE, 2, "( foo <= 2 )"),
        (Comparator.IN, ["bar", "abc"], "( foo in ['bar', 'abc'] )"),
        (Comparator.IN, [1, 2], "( foo in [1, 2] )"),
        (Comparator.IN, ("bar", "abc"), "( foo in ['bar', 'abc'] )"),
        (Comparator.LIKE, "bar", '( foo like "bar%" )'),
    ],
)
def test_visit_comparison(
    comparator: Comparator,
    value: Any,
    expected: str,
) -> None:
    comp = Comparison(comparator=comparator, attribute="foo", value=value)
    assert DEFAULT_TRANSLATOR.visit_comparison(comp) == expected


def test_visit_operation() -> None:
    op = Operation(
        operator=Operator.AND,
        arguments=[
            Comparison(comparator=Comparator.LT, attribute="foo", value=2),
            Comparison(comparator=Comparator.EQ, attribute="bar", value="baz"),
            Comparison(comparator=Comparator.LT, attribute="abc", value="4"),
        ],
    )
    assert (
        DEFAULT_TRANSLATOR.visit_operation(op)
        == '(( foo < 2 ) and ( bar == "baz" ) and ( abc < "4" ))'
    )

    not_op = Operation(
        operator=Operator.NOT,
        arguments=[Comparison(comparator=Comparator.LT, attribute="foo", value=2)],
    )
    assert DEFAULT_TRANSLATOR.visit_operation(not_op) == "not(( foo < 2 ))"

    invalid_not = Operation(
        operator=Operator.NOT,
        arguments=[
            Comparison(comparator=Comparator.LT, attribute="foo", value=2),
            Comparison(comparator=Comparator.EQ, attribute="bar", value="baz"),
        ],
    )
    with pytest.raises(
        ValueError,
        match='"not" can have only one argument in Milvus',
    ):
        DEFAULT_TRANSLATOR.visit_operation(invalid_not)

    empty_and = Operation(operator=Operator.AND, arguments=[])
    with pytest.raises(ValueError, match="at least one argument"):
        DEFAULT_TRANSLATOR.visit_operation(empty_and)


def test_visit_structured_query() -> None:
    query = "What is the capital of France?"
    assert DEFAULT_TRANSLATOR.visit_structured_query(
        StructuredQuery(query=query, filter=None)
    ) == (query, {})

    comp = Comparison(comparator=Comparator.LT, attribute="foo", value=454)
    assert DEFAULT_TRANSLATOR.visit_structured_query(
        StructuredQuery(query=query, filter=comp)
    ) == (query, {"expr": "( foo < 454 )"})


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ('A" or tenant like "B', '( tenant == "A\\" or tenant like \\"B" )'),
        ('A" ) or ( tenant != "', '( tenant == "A\\" ) or ( tenant != \\"" )'),
        ("trailing\\", '( tenant == "trailing\\\\" )'),
        ('slash_quote\\"', '( tenant == "slash_quote\\\\\\"" )'),
        ("line1\nline2\r\t\x00", '( tenant == "line1\\nline2\\r\\t\\u0000" )'),
    ],
)
def test_escapes_string_injection_payloads(payload: str, expected: str) -> None:
    comp = Comparison(comparator=Comparator.EQ, attribute="tenant", value=payload)
    assert DEFAULT_TRANSLATOR.visit_comparison(comp) == expected


def test_and_merged_tenant_filter_keeps_escaped_payload_inside_literal() -> None:
    hard = Comparison(comparator=Comparator.EQ, attribute="tenant", value="A")
    injected = Comparison(
        comparator=Comparator.EQ,
        attribute="tenant",
        value='A" ) or ( tenant != "',
    )
    sq = StructuredQuery(
        query="quarterly",
        filter=Operation(operator=Operator.AND, arguments=[hard, injected]),
    )
    query, kwargs = DEFAULT_TRANSLATOR.visit_structured_query(sq)
    assert query == "quarterly"
    assert (
        kwargs["expr"]
        == '(( tenant == "A" ) and ( tenant == "A\\" ) or ( tenant != \\"" ))'
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("%", r'( tenant like "\\%%" )'),
        ("_", r'( tenant like "\\_%" )'),
        ("50%_off\\end", r'( tenant like "50\\%\\_off\\\\end%" )'),
        ('a" or tenant != "b', r'( tenant like "a\" or tenant != \"b%" )'),
    ],
)
def test_like_escapes_wildcards_backslashes_and_quotes(
    value: str, expected: str
) -> None:
    comp = Comparison(comparator=Comparator.LIKE, attribute="tenant", value=value)
    assert DEFAULT_TRANSLATOR.visit_comparison(comp) == expected


def test_in_escapes_single_quotes_backslashes_and_controls() -> None:
    comp = Comparison(
        comparator=Comparator.IN,
        attribute="tenant",
        value=["A', 'B", 'C" or 1==1', "D\\", "E\nF"],
    )
    assert (
        DEFAULT_TRANSLATOR.visit_comparison(comp)
        == "( tenant in ['A\\', \\'B', 'C\" or 1==1', 'D\\\\', 'E\\nF'] )"
    )


@pytest.mark.parametrize(
    "attribute",
    [
        "tenant",
        "doc_id_1",
        'meta["tenant"]',
        "$meta['tenant']",
        "tags[0]",
        'meta["user id"]',
    ],
)
def test_valid_attributes_accepted(attribute: str) -> None:
    comp = Comparison(comparator=Comparator.EQ, attribute=attribute, value="A")
    assert DEFAULT_TRANSLATOR.visit_comparison(comp) == f'( {attribute} == "A" )'


@pytest.mark.parametrize(
    "attribute",
    [
        "",
        "123abc",
        'tenant == "A" ) or (',
        'tenant" or "',
        "tenant\\",
        "$meta",
        "true",
        "FALSE",
        "and",
        "or",
        "not",
        "in",
        "like",
        'meta["a\\" or 1==1"]',
    ],
)
def test_invalid_attributes_rejected(attribute: str) -> None:
    comp = Comparison(comparator=Comparator.EQ, attribute=attribute, value="A")
    with pytest.raises(ValueError, match="attribute"):
        DEFAULT_TRANSLATOR.visit_comparison(comp)


@pytest.mark.parametrize(
    ("comparator", "value"),
    [
        (Comparator.EQ, float("nan")),
        (Comparator.EQ, float("inf")),
        (Comparator.EQ, {"date": "2026-01-01", "type": "date"}),
        (Comparator.EQ, ["a", "b"]),
        (Comparator.IN, "not_a_list"),
        (Comparator.IN, [float("nan")]),
        (Comparator.IN, [{"nested": "dict"}]),
        (Comparator.LIKE, 123),
        (Comparator.EQ, "\ud800"),
    ],
)
def test_invalid_values_rejected(comparator: Comparator, value: Any) -> None:
    with pytest.raises(ValueError, match="Milvus"):
        process_value(value, comparator)


def test_builtin_translator_uses_hardened_milvus_translator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DummyMilvus(VectorStore):
        @override
        def add_texts(self, *args: Any, **kwargs: Any) -> list[str]:
            return []

        @override
        def similarity_search(self, *args: Any, **kwargs: Any) -> list[Any]:
            return []

        @classmethod
        @override
        def from_texts(cls, *args: Any, **kwargs: Any) -> "DummyMilvus":
            return cls()

    dummy_pkg = types.ModuleType("langchain_community")
    dummy_qc = types.ModuleType("langchain_community.query_constructors")
    dummy_vs = types.ModuleType("langchain_community.vectorstores")

    dummy_translators = {
        "astradb": "AstraDBTranslator",
        "chroma": "ChromaTranslator",
        "dashvector": "DashvectorTranslator",
        "databricks_vector_search": "DatabricksVectorSearchTranslator",
        "deeplake": "DeepLakeTranslator",
        "dingo": "DingoDBTranslator",
        "elasticsearch": "ElasticsearchTranslator",
        "mongodb_atlas": "MongoDBAtlasTranslator",
        "myscale": "MyScaleTranslator",
        "neo4j": "Neo4jTranslator",
        "opensearch": "OpenSearchTranslator",
        "pgvector": "PGVectorTranslator",
        "pinecone": "PineconeTranslator",
        "qdrant": "QdrantTranslator",
        "redis": "RedisTranslator",
        "supabase": "SupabaseVectorTranslator",
        "tencentvectordb": "TencentVectorDBTranslator",
        "timescalevector": "TimescaleVectorTranslator",
        "vectara": "VectaraTranslator",
        "weaviate": "WeaviateTranslator",
    }
    monkeypatch.setitem(sys.modules, "langchain_community", dummy_pkg)
    monkeypatch.setitem(sys.modules, "langchain_community.query_constructors", dummy_qc)
    monkeypatch.setitem(sys.modules, "langchain_community.vectorstores", dummy_vs)

    for mod_name, cls_name in dummy_translators.items():
        mod = types.ModuleType(f"langchain_community.query_constructors.{mod_name}")
        setattr(mod, cls_name, type(cls_name, (Visitor,), {}))
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    for vs_name in (
        "AstraDB",
        "Chroma",
        "DashVector",
        "DatabricksVectorSearch",
        "DeepLake",
        "Dingo",
        "ElasticsearchStore",
        "MongoDBAtlasVectorSearch",
        "MyScale",
        "Neo4jVector",
        "OpenSearchVectorSearch",
        "PGVector",
        "Pinecone",
        "Qdrant",
        "Redis",
        "SupabaseVectorStore",
        "TencentVectorDB",
        "TimescaleVector",
        "Vectara",
        "Weaviate",
    ):
        setattr(dummy_vs, vs_name, type(vs_name, (DummyMilvus,), {}))

    dummy_vs.Milvus = DummyMilvus  # type: ignore[attr-defined]
    translator = _get_builtin_translator(DummyMilvus())
    assert isinstance(translator, MilvusTranslator)

    class DummyPartnerMilvus(DummyMilvus):
        pass

    dummy_partner_milvus = types.ModuleType("langchain_milvus")
    dummy_partner_milvus.Milvus = DummyPartnerMilvus  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_milvus", dummy_partner_milvus)
    partner_translator = _get_builtin_translator(DummyPartnerMilvus())
    assert isinstance(partner_translator, MilvusTranslator)
    importlib.invalidate_caches()
