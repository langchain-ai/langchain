from typing import Any

import pytest
from pydantic import BaseModel, Field

from langchain_core.utils.function_calling import _rm_titles, convert_to_openai_tool

output1 = {
    "type": "object",
    "properties": {
        "people": {
            "description": "List of info about people",
            "type": "array",
            "items": {
                "description": "Information about a person.",
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "title": {"description": "person's age", "type": "integer"},
                },
                "required": ["name"],
            },
        }
    },
    "required": ["people"],
}

schema1 = {
    "type": "object",
    "properties": {
        "people": {
            "title": "People",
            "description": "List of info about people",
            "type": "array",
            "items": {
                "title": "Person",
                "description": "Information about a person.",
                "type": "object",
                "properties": {
                    "name": {"title": "Name", "type": "string"},
                    "title": {
                        "title": "Title",
                        "description": "person's age",
                        "type": "integer",
                    },
                },
                "required": ["name"],
            },
        }
    },
    "required": ["people"],
}

output2 = {
    "type": "object",
    "properties": {
        "title": {
            "description": "List of info about people",
            "type": "array",
            "items": {
                "description": "Information about a person.",
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "age": {"description": "person's age", "type": "integer"},
                },
                "required": ["name"],
            },
        }
    },
    "required": ["title"],
}

schema2 = {
    "type": "object",
    "properties": {
        "title": {
            "title": "Title",
            "description": "List of info about people",
            "type": "array",
            "items": {
                "title": "Person",
                "description": "Information about a person.",
                "type": "object",
                "properties": {
                    "name": {"title": "Name", "type": "string"},
                    "age": {
                        "title": "Age",
                        "description": "person's age",
                        "type": "integer",
                    },
                },
                "required": ["name"],
            },
        }
    },
    "required": ["title"],
}


output3 = {
    "type": "object",
    "properties": {
        "title": {
            "description": "List of info about people",
            "type": "array",
            "items": {
                "description": "Information about a person.",
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "type": {"description": "person's age", "type": "integer"},
                },
                "required": ["title"],
            },
        }
    },
    "required": ["title"],
}

schema3 = {
    "type": "object",
    "properties": {
        "title": {
            "title": "Title",
            "description": "List of info about people",
            "type": "array",
            "items": {
                "title": "Person",
                "description": "Information about a person.",
                "type": "object",
                "properties": {
                    "title": {"title": "Title", "type": "string"},
                    "type": {
                        "title": "Type",
                        "description": "person's age",
                        "type": "integer",
                    },
                },
                "required": ["title"],
            },
        }
    },
    "required": ["title"],
}


output4 = {
    "type": "object",
    "properties": {
        "properties": {
            "description": "Information to extract",
            "type": "object",
            "properties": {
                "title": {
                    "description": "Information about papers mentioned.",
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "author": {"type": "string"},
                    },
                    "required": ["title"],
                }
            },
            "required": ["title"],
        }
    },
    "required": ["properties"],
}

schema4 = {
    "type": "object",
    "properties": {
        "properties": {
            "title": "Info",
            "description": "Information to extract",
            "type": "object",
            "properties": {
                "title": {
                    "title": "Paper",
                    "description": "Information about papers mentioned.",
                    "type": "object",
                    "properties": {
                        "title": {"title": "Title", "type": "string"},
                        "author": {"title": "Author", "type": "string"},
                    },
                    "required": ["title"],
                }
            },
            "required": ["title"],
        }
    },
    "required": ["properties"],
}

schema5 = {
    "description": "A list of data.",
    "items": {
        "description": "foo",
        "properties": {
            "title": {"type": "string", "description": "item title"},
            "due_date": {"type": "string", "description": "item due date"},
        },
        "required": [],
        "type": "object",
    },
    "type": "array",
}

output5 = {
    "description": "A list of data.",
    "items": {
        "description": "foo",
        "properties": {
            "title": {"type": "string", "description": "item title"},
            "due_date": {"type": "string", "description": "item due date"},
        },
        "required": [],
        "type": "object",
    },
    "type": "array",
}


schema6 = {
    "type": "object",
    "properties": {
        "filters": {
            "title": "Filters",
            "type": "object",
            "additionalProperties": True,
            "default": {
                "title": "Annual report",
                "nested": {"title": "Nested title"},
                "year": 2024,
            },
        },
        "pinned": {
            "title": "Pinned",
            "const": {"title": "Constant title", "version": 1},
        },
        "default": {
            "title": "Default",
            "type": "object",
            "default": {"title": "Keep inner default title"},
            "properties": {
                "name": {"title": "Name", "type": "string"},
            },
        },
    },
}

output6 = {
    "type": "object",
    "properties": {
        "filters": {
            "type": "object",
            "additionalProperties": True,
            "default": {
                "title": "Annual report",
                "nested": {"title": "Nested title"},
                "year": 2024,
            },
        },
        "pinned": {
            "const": {"title": "Constant title", "version": 1},
        },
        "default": {
            "type": "object",
            "default": {"title": "Keep inner default title"},
            "properties": {
                "name": {"type": "string"},
            },
        },
    },
}


@pytest.mark.parametrize(
    ("schema", "output"),
    [
        (schema1, output1),
        (schema2, output2),
        (schema3, output3),
        (schema4, output4),
        (schema5, output5),
        (schema6, output6),
    ],
)
def test_rm_titles(schema: dict[str, Any], output: dict[str, Any]) -> None:
    assert _rm_titles(schema) == output


def test_convert_to_openai_tool_preserves_title_in_default_value() -> None:
    class Filter(BaseModel):
        title: str
        year: int

    class Search(BaseModel):
        """Search documents."""

        query: str
        filters: dict[str, Any] = Field(
            default={"title": "Annual report", "year": 2024},
            description="Metadata filter.",
        )
        structured_filter: Filter = Field(
            default=Filter(title="Quarterly report", year=2025),
            description="Structured filter.",
        )

    tool = convert_to_openai_tool(Search)
    props = tool["function"]["parameters"]["properties"]
    assert props["filters"]["default"] == {"title": "Annual report", "year": 2024}
    assert props["structured_filter"]["default"] == {
        "title": "Quarterly report",
        "year": 2025,
    }
    assert "title" not in props["filters"]
    assert "title" not in props["structured_filter"]
