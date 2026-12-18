# langchain-xai

[![PyPI - Version](https://img.shields.io/pypi/v/langchain-xai?label=%20)](https://pypi.org/project/langchain-xai/#history)
[![PyPI - License](https://img.shields.io/pypi/l/langchain-xai)](https://opensource.org/licenses/MIT)
[![PyPI - Downloads](https://img.shields.io/pepy/dt/langchain-xai)](https://pypistats.org/packages/langchain-xai)
[![Twitter](https://img.shields.io/twitter/url/https/twitter.com/langchain_oss.svg?style=social&label=Follow%20%40LangChain)](https://x.com/langchain_oss)

Looking for the JS/TS version? Check out [LangChain.js](https://github.com/langchain-ai/langchainjs).

## Quick Install

```bash
uv add langchain-xai
```

## 🤔 What is this?

This package contains the LangChain integrations for [xAI](https://x.ai/) through their [APIs](https://console.x.ai).

## 🚀 Usage

```python
from langchain_xai import ChatXAI

model = ChatXAI(model="grok-4")
model.invoke("Hello!").text
```

Or with `init_chat_model`:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("xai:grok-4")
```

- `ChatGrok` is an alias of `ChatXAI`. Both names are the same class.
- `init_chat_model` accepts `grok` as an alias of the `xai` provider.
- The API key is read from `XAI_API_KEY`. `GROK_API_KEY` is read when `XAI_API_KEY` is not set.

`ChatXAI` sends requests to xAI's [Responses API](https://docs.x.ai/developers/model-capabilities/text/generate-text) (`/v1/responses`) by default.

> [!WARNING]
> **Deprecated:** the Chat Completions API (`use_responses_api=False`) is deprecated as of `langchain-xai` 1.5.0 and will be removed in 2.0.0. Passing `use_responses_api=False` emits a `LangChainDeprecationWarning`.

## 📖 Documentation

For full documentation, see the [API reference](https://reference.langchain.com/python/integrations/langchain_xai/). For conceptual guides, tutorials, and examples on using these classes, see the [LangChain Docs](https://docs.langchain.com/oss/python/integrations/providers/xai).

## 📕 Releases & Versioning

See our [Releases](https://docs.langchain.com/oss/python/release-policy) and [Versioning](https://docs.langchain.com/oss/python/versioning) policies.

## 💁 Contributing

As an open-source project in a rapidly developing field, we are extremely open to contributions, whether it be in the form of a new feature, improved infrastructure, or better documentation.

For detailed information on how to contribute, see the [Contributing Guide](https://docs.langchain.com/oss/python/contributing/overview).

## Resources

- [LangChain Academy](https://academy.langchain.com/) — comprehensive, free courses on LangChain libraries and products, made by the LangChain team
- [Code of Conduct](https://github.com/langchain-ai/langchain/?tab=coc-ov-file) — community guidelines and standards
