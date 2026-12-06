import pytest
from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.retrievers import BaseRetriever
from pydantic import Field
from typing_extensions import override

from langchain_classic.retrievers.multi_query import (
    LineListOutputParser,
    MultiQueryRetriever,
    _unique_documents,
)


@pytest.mark.parametrize(
    ("documents", "expected"),
    [
        ([], []),
        ([Document(page_content="foo")], [Document(page_content="foo")]),
        ([Document(page_content="foo")] * 2, [Document(page_content="foo")]),
        (
            [Document(page_content="foo", metadata={"bar": "baz"})] * 2,
            [Document(page_content="foo", metadata={"bar": "baz"})],
        ),
        (
            [Document(page_content="foo", metadata={"bar": [1, 2]})] * 2,
            [Document(page_content="foo", metadata={"bar": [1, 2]})],
        ),
        (
            [Document(page_content="foo", metadata={"bar": {1, 2}})] * 2,
            [Document(page_content="foo", metadata={"bar": {1, 2}})],
        ),
        (
            [
                Document(page_content="foo", metadata={"bar": [1, 2]}),
                Document(page_content="foo", metadata={"bar": [2, 1]}),
            ],
            [
                Document(page_content="foo", metadata={"bar": [1, 2]}),
                Document(page_content="foo", metadata={"bar": [2, 1]}),
            ],
        ),
    ],
)
def test__unique_documents(documents: list[Document], expected: list[Document]) -> None:
    assert _unique_documents(documents) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("foo\nbar\nbaz", ["foo", "bar", "baz"]),
        ("foo\nbar\nbaz\n", ["foo", "bar", "baz"]),
        ("foo\n\nbar", ["foo", "bar"]),
    ],
)
def test_line_list_output_parser(text: str, expected: list[str]) -> None:
    parser = LineListOutputParser()
    assert parser.parse(text) == expected


class KwargsRetriever(BaseRetriever):
    received_kwargs: list[dict[str, object]] = Field(default_factory=list)

    @override
    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        **kwargs: object,
    ) -> list[Document]:
        self.received_kwargs.append(kwargs)
        return [Document(page_content=query)]

    @override
    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: AsyncCallbackManagerForRetrieverRun,
        **kwargs: object,
    ) -> list[Document]:
        self.received_kwargs.append(kwargs)
        return [Document(page_content=query)]


def test_multi_query_retriever_forwards_kwargs() -> None:
    child = KwargsRetriever()
    retriever = MultiQueryRetriever.from_llm(
        retriever=child,
        llm=FakeListLLM(responses=["alternate query"]),
    )
    filter_value = {"tenant": "A"}

    retriever.invoke("question", filter=filter_value, verbose=True)

    assert child.received_kwargs == [{"filter": filter_value}]


async def test_multi_query_retriever_forwards_kwargs_async() -> None:
    child = KwargsRetriever()
    retriever = MultiQueryRetriever.from_llm(
        retriever=child,
        llm=FakeListLLM(responses=["alternate query"]),
    )
    filter_value = {"tenant": "A"}

    await retriever.ainvoke("question", filter=filter_value, verbose=True)

    assert child.received_kwargs == [{"filter": filter_value}]
