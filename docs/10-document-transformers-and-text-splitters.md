

# 10 — Document Transformers and Text Splitters

> **Integration lifecycle warning (2027):** The official `langchain-community` repository was sunset on May 22, 2026 and archived read-only on June 19, 2026. Treat its integrations as legacy compatibility components, not as the default for new production systems. Prefer dedicated provider/partner packages listed in the [official integration catalog](https://docs.langchain.com/oss/python/integrations/providers/overview). Where no maintained replacement exists, isolate the dependency behind an application-owned adapter, pin its version, assess security and maintenance risk, and test it explicitly. Do not assume every community integration has a direct replacement.



> **Part of:** Complete LangChain Documentation — Basic to Advanced, Expert, and Production
> **Focus:** Document transformation, text splitting, chunking strategies, token-aware splitting, structure-aware splitting, semantic chunking, metadata preservation, and production chunking architecture.
> **Prerequisites:** `01-langchain-fundamentals.md`, `02-langchain-core-architecture.md`, `09-document-loaders-and-ingestion.md`

---

## Table of Contents

1. [Introduction to Document Transformers](#1-introduction-to-document-transformers)
2. [Why Document Transformation Is Necessary](#2-why-document-transformation-is-necessary)
3. [Document Transformer Architecture](#3-document-transformer-architecture)
4. [Document Transformer Interfaces](#4-document-transformer-interfaces)
5. [Text Splitting Fundamentals](#5-text-splitting-fundamentals)
6. [Chunk Size and Chunk Overlap](#6-chunk-size-and-chunk-overlap)
7. [Recursive Character Text Splitter](#7-recursive-character-text-splitter)
8. [Character Text Splitter](#8-character-text-splitter)
9. [Token-Based Text Splitting](#9-token-based-text-splitting)
10. [Markdown-Aware Text Splitting](#10-markdown-aware-text-splitting)
11. [HTML-Aware Text Splitting](#11-html-aware-text-splitting)
12. [Code-Aware Text Splitting](#12-code-aware-text-splitting)
13. [Language-Specific Splitting](#13-language-specific-splitting)
14. [Document Structure and Recursive Splitting](#14-document-structure-and-recursive-splitting)
15. [Semantic Chunking](#15-semantic-chunking)
16. [Sentence-Based Chunking](#16-sentence-based-chunking)
17. [Metadata Preservation and Chunk Identification](#17-metadata-preservation-and-chunk-identification)
18. [Parent-Child and Hierarchical Chunking](#18-parent-child-and-hierarchical-chunking)
19. [Advanced Chunking Strategies](#19-advanced-chunking-strategies)
20. [Chunking for RAG Systems](#20-chunking-for-rag-systems)
21. [Chunking for Different Data Types](#21-chunking-for-different-data-types)
22. [Chunking Quality Evaluation](#22-chunking-quality-evaluation)
23. [Production Chunking Architecture](#23-production-chunking-architecture)
24. [Performance and Cost Optimization](#24-performance-and-cost-optimization)
25. [Common Chunking Mistakes](#25-common-chunking-mistakes)
26. [Practical Project: Production-Ready Chunking Pipeline](#26-practical-project-production-ready-chunking-pipeline)
27. [Interview Questions and Answers](#27-interview-questions-and-answers)
28. [Advanced Exercises](#28-advanced-exercises)
29. [Revision Checklist](#29-revision-checklist)
30. [Quick Reference](#30-quick-reference)
31. [Official References](#31-official-references)

---

# 1. Introduction to Document Transformers

Document transformers process loaded documents and convert them into a representation suitable for downstream applications.

In LangChain, document transformation commonly involves:

- Splitting large documents.
- Cleaning or normalizing text.
- Removing unwanted content.
- Extracting or enriching metadata.
- Transforming document structure.
- Creating smaller documents for retrieval.

A text splitter is one important type of document transformation component.

## 1.1 What is a document transformer?

A document transformer accepts documents and produces transformed documents.

```text
             Original Documents
                     |
                     v
             Document Transformer
                     |
          +----------+----------+
          |          |          |
        Clean      Filter     Split
          |          |          |
          +----------+----------+
                     |
                     v
            Transformed Documents
```

Example:

```python
from langchain_core.documents import Document

document = Document(
    page_content="""
    LangChain is a framework for building LLM applications.
    It provides integrations, prompts, retrievers, and tools.
    """,
    metadata={
        "source": "langchain-introduction.md",
    },
)
```

A transformer might split this document into smaller documents, preserving the source metadata.

## 1.2 Why document transformation matters

Large documents create challenges for downstream language-model applications.

For example:

- A 100-page PDF may exceed the model's context window.
- A long policy document may contain unrelated topics.
- A retrieved document may contain much more information than a question requires.
- A vector database generally works with smaller, independently searchable text units.

Document transformation helps create manageable and meaningful units of information.

## 1.3 Document transformation versus text splitting

| Concept                 | Responsibility                         |
| ----------------------- | -------------------------------------- |
| Document transformation | Broad processing of documents          |
| Text splitting          | Dividing documents into smaller pieces |
| Chunking                | Creating retrieval or processing units |
| Normalization           | Standardizing text                     |
| Filtering               | Removing unwanted documents or content |
| Metadata enrichment     | Adding contextual information          |

**Important:** Every text-splitting operation is a document transformation, but not every document transformation is text splitting.

---

# 2. Why Document Transformation Is Necessary

Consider a company handbook containing 50,000 words.

A user asks:

> What is the company's annual leave policy?

If the entire handbook is passed to an LLM, several problems can occur:

1. The document may exceed the available context window.
2. Relevant information may be surrounded by unrelated content.
3. Retrieval may return overly broad information.
4. The model may struggle to identify the relevant policy.
5. Processing costs may increase.

Instead, divide the handbook into smaller, meaningful chunks.

```text
Company Handbook
       |
       v
+---------------------+
| Introduction        |
+---------------------+
| Employment Policy   |
+---------------------+
| Annual Leave        |
+---------------------+
| Compensation        |
+---------------------+
| Code of Conduct     |
+---------------------+
```

The retrieval system can then identify the annual leave section rather than processing the complete handbook.

## 2.1 Benefits of chunking

| Benefit             | Explanation                                      |
| ------------------- | ------------------------------------------------ |
| Context management  | Smaller units fit model context limits           |
| Retrieval precision | Relevant sections can be retrieved independently |
| Lower prompt size   | Less unrelated text enters the prompt            |
| Better indexing     | Smaller units can be embedded individually       |
| Metadata filtering  | Each chunk can retain its source context         |
| Scalability         | Large collections become easier to process       |

## 2.2 Risks of poor chunking

Poor chunking can:

- Separate a question from its answer.
- Split a definition from its explanation.
- Divide a table into meaningless fragments.
- Remove important headings.
- Produce excessive overlap.
- Create too many nearly identical chunks.
- Increase vector storage and embedding costs.

Chunking is therefore a retrieval-quality decision, not merely a text-length operation.

---

# 3. Document Transformer Architecture

LangChain provides document transformation abstractions in `langchain-core`.

A typical transformation workflow:

```text
             Loaded Documents
                    |
                    v
             Document Filtering
                    |
                    v
              Text Cleanup
                    |
                    v
              Structure Parsing
                    |
                    v
               Text Splitting
                    |
                    v
             Metadata Enrichment
                    |
                    v
              Chunk Validation
                    |
                    v
              Final Documents
```

## 3.1 Typical transformation operations

| Operation           | Example                       |
| ------------------- | ----------------------------- |
| Filtering           | Remove empty documents        |
| Cleanup             | Normalize whitespace          |
| Splitting           | Divide a document into chunks |
| Metadata enrichment | Add document version          |
| Structural parsing  | Identify headings             |
| Redaction           | Remove sensitive content      |
| Deduplication       | Remove duplicate chunks       |
| Validation          | Enforce chunk size limits     |

## 3.2 Transformation pipeline example

```python
from langchain_core.documents import Document


def clean_document(document: Document) -> Document:
    document.page_content = (
        document.page_content
        .replace("\r\n", "\n")
        .strip()
    )

    return document


def filter_empty_documents(documents):
    return [
        document
        for document in documents
        if document.page_content.strip()
    ]


documents = [
    Document(page_content="  LangChain documentation.  "),
    Document(page_content=""),
]

documents = [
    clean_document(document)
    for document in documents
]

documents = filter_empty_documents(documents)
```

This illustrates a custom transformation pipeline. The exact operations depend on the source and downstream requirements.

---

# 4. Document Transformer Interfaces

LangChain Core provides abstractions for document transformations.

A commonly used interface is `BaseDocumentTransformer`.

Conceptually, a transformer accepts a sequence of documents and returns transformed documents.

```python
from langchain_core.documents import BaseDocumentTransformer

class CustomTransformer(BaseDocumentTransformer):

    def transform_documents(self, documents, **kwargs):
        transformed = []

        for document in documents:
            document.page_content = (
                document.page_content.strip()
            )

            transformed.append(document)

        return transformed
```

The example illustrates the interface concept. For a real custom implementation, follow the installed version's exact abstract method signatures and type annotations.

## 4.1 Using a transformer

```python
from langchain_core.documents import Document


class UppercaseTransformer:

    def transform_documents(self, documents, **kwargs):
        return [
            Document(
                page_content=document.page_content.upper(),
                metadata=dict(document.metadata),
            )
            for document in documents
        ]


documents = [
    Document(
        page_content="LangChain document processing",
        metadata={"source": "guide.md"},
    )
]

transformer = UppercaseTransformer()

result = transformer.transform_documents(documents)

print(result[0].page_content)
```

For production code, implement the appropriate LangChain base class when interoperability with framework components is required.

## 4.2 Transformer versus Runnable

A document transformer is a document-processing abstraction.

A Runnable is a broader execution abstraction used to compose and invoke operations.

| Document transformer               | Runnable                                    |
| ---------------------------------- | ------------------------------------------- |
| Focuses on document transformation | General execution model                     |
| Operates on document collections   | Operates on arbitrary input/output types    |
| Useful for document processing     | Useful for workflow composition             |
| May be wrapped in a Runnable       | Can compose multiple transformer operations |

---

# 5. Text Splitting Fundamentals

Text splitting divides a large document into smaller units called chunks.

A chunk is a piece of text that can be processed independently.

Example:

Original document:

```text
LangChain helps developers build applications powered by language models.
It provides model integrations, prompt templates, retrievers, tools, and agents.
It also supports workflow composition and application observability.
```

Possible chunks:

```text
Chunk 1:
LangChain helps developers build applications powered by language models.

Chunk 2:
It provides model integrations, prompt templates, retrievers, tools, and agents.

Chunk 3:
It also supports workflow composition and application observability.
```

## 5.1 What is a chunk?

A chunk is a smaller document created from an original document.

In LangChain, chunks are generally represented as `Document` objects.

```python
from langchain_core.documents import Document

chunk = Document(
    page_content="LangChain supports model integrations.",
    metadata={
        "source": "guide.md",
        "chunk_index": 0,
    },
)
```

## 5.2 Chunking objectives

A good chunking strategy should:

1. Preserve meaningful context.
2. Avoid splitting related information unnecessarily.
3. Keep chunk sizes within practical limits.
4. Preserve source metadata.
5. Support accurate retrieval.
6. Minimize irrelevant overlap.
7. Work with the chosen embedding model.

## 5.3 Chunking is not summarization

| Chunking                             | Summarization                     |
| ------------------------------------ | --------------------------------- |
| Divides content                      | Condenses content                 |
| Generally preserves original wording | Produces a shorter representation |
| Creates multiple text units          | Creates a summary                 |
| Supports fine-grained retrieval      | Supports compressed understanding |

A text splitter does not inherently summarize or rewrite the content.

---

# 6. Chunk Size and Chunk Overlap

Two important text-splitting parameters are:

- `chunk_size`
- `chunk_overlap`

## 6.1 Chunk size

Chunk size controls the maximum size of a chunk according to the splitter's configured measurement unit.

Depending on the splitter, that unit may be:

- Characters.
- Tokens.
- Another configured length function.

Example:

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)
```

Here, `500` is a character-based size by default for this splitter, not 500 tokens.

## 6.2 Chunk overlap

Overlap preserves some content from the previous chunk in the next chunk.

Without overlap:

```text
Chunk 1:
LangChain provides document loaders and text splitters.

Chunk 2:
Retrievers use document chunks to find relevant content.
```

With overlap:

```text
Chunk 1:
LangChain provides document loaders and text splitters.

Chunk 2:
Document loaders and text splitters.
Retrievers use document chunks to find relevant content.
```

The repeated phrase helps preserve continuity across the boundary.

## 6.3 Visual explanation

<text color="secondary" size="xs" weight="medium">NO OVERLAP</text>
<box border radius="lg" padding={3} gap={2}>
  <box background="rgba(59,130,246,0.13)" radius="md" padding={3}>
    **Chunk 1**

    A B C D E F
  
  
    **Chunk 2**

    G H I J K L
  

<text color="secondary" size="xs" weight="medium">WITH OVERLAP</text>
<box border radius="lg" padding={3} gap={2}>
  <box background="rgba(59,130,246,0.13)" radius="md" padding={3}>
    **Chunk 1**

    A B C D E F
  
  
    **Chunk 2**

    E F G H I J
  

<caption>Elements E and F are repeated to preserve boundary context.</caption>
</box>

## 6.4 Choosing chunk size

There is no universally optimal chunk size.

| Chunk size | Potential characteristics                             |
| ---------- | ----------------------------------------------------- |
| Very small | Precise retrieval, but limited context                |
| Small      | Useful for short facts and granular content           |
| Medium     | Balanced context and retrieval granularity            |
| Large      | More context, but potentially less precise retrieval  |
| Very large | May contain unrelated topics and increase prompt cost |

Example starting points, not universal rules:

| Content type             |          Starting experiment |
| ------------------------ | ---------------------------: |
| Short FAQs               |              100–300 tokens |
| General documentation    |              300–700 tokens |
| Technical explanations   |              400–900 tokens |
| Long-form articles       |            500–1,000 tokens |
| Legal or policy sections |          Structure-dependent |
| Code                     | Function or class boundaries |

These ranges are experimental starting points. Evaluate them against your embedding model, retrieval strategy, and question distribution.

## 6.5 Choosing chunk overlap

Overlap should be large enough to preserve relevant boundary context without producing excessive duplication.

Example:

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
)
```

A common starting experiment is an overlap around 10–20% of chunk size, but the best value depends on document structure and retrieval behavior.

## 6.6 Overlap trade-offs

| Too little overlap                  | Too much overlap         |
| ----------------------------------- | ------------------------ |
| Context may be lost                 | Repeated information     |
| Boundary facts may be separated     | More embedding cost      |
| Answers may require multiple chunks | More storage             |
| Incomplete retrieval context        | Redundant search results |

---

# 7. Recursive Character Text Splitter

`RecursiveCharacterTextSplitter` is a widely used general-purpose splitter.

It attempts to preserve larger semantic units by recursively trying different separators.

Import:

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter
```

Install:

```bash
pip install -U langchain-text-splitters
```

## 7.1 How it works

The default separator preference is generally:

```python
["\n\n", "\n", " ", ""]
```

The splitter tries to divide text using larger structural boundaries first.

```text
Original Text
      |
      v
Try Paragraph Boundary
      |
      +---- Fits? ----> Keep
      |
      v
Try Line Boundary
      |
      +---- Fits? ----> Keep
      |
      v
Try Word Boundary
      |
      +---- Fits? ----> Keep
      |
      v
Character-Level Fallback
```

This approach is useful for general prose because it attempts to avoid unnecessary mid-sentence and mid-paragraph splits.

## 7.2 Basic example

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
LangChain is a framework for building LLM applications.

It provides model integrations, prompts, retrievers, and tools.

Developers can compose these components into reusable workflows.
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
)

chunks = splitter.split_text(text)

for index, chunk in enumerate(chunks):
    print(f"\nChunk {index + 1}")
    print(chunk)
```

## 7.3 Splitting Documents

Use `split_documents()` when you already have LangChain `Document` objects.

```python
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

documents = [
    Document(
        page_content="LangChain documentation " * 100,
        metadata={
            "source": "langchain-guide.md",
            "category": "documentation",
        },
    )
]

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)

chunks = splitter.split_documents(documents)

for chunk in chunks:
    print(chunk.page_content)
    print(chunk.metadata)
```

`split_documents()` preserves the source metadata and adds chunk-related information where supported by the splitter implementation.

## 7.4 Custom separators

You can configure separators based on the content.

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=[
        "\n## ",
        "\n### ",
        "\n\n",
        "\n",
        ". ",
        " ",
        "",
    ],
)
```

The ordering matters because the splitter prefers earlier separators when selecting boundaries.

Be careful with heading separators: splitting on a heading can remove the heading marker from the resulting chunk depending on separator-retention configuration.

## 7.5 When to use RecursiveCharacterTextSplitter

Use it when:

- Working with general prose.
- Processing Markdown or text files without strict structural requirements.
- You need a reliable default starting point.
- You want to preserve paragraphs and lines where possible.

It is not a substitute for a specialized parser when the source has complex tables, code syntax, or strict document hierarchy.

---

# 8. Character Text Splitter

`CharacterTextSplitter` splits text using a selected separator.

Import:

```python
from langchain_text_splitters import CharacterTextSplitter
```

Example:

```python
from langchain_text_splitters import CharacterTextSplitter

text = """
LangChain is a framework.

It supports model integrations.

It supports retrievers and tools.
"""

splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=100,
    chunk_overlap=10,
)

chunks = splitter.split_text(text)

for chunk in chunks:
    print(chunk)
```

## 8.1 How it differs from recursive splitting

| CharacterTextSplitter                                    | RecursiveCharacterTextSplitter        |
| -------------------------------------------------------- | ------------------------------------- |
| Uses a configured separator                              | Tries multiple separators recursively |
| Simpler boundary strategy                                | More flexible fallback strategy       |
| Useful for predictable delimiters                        | Useful for mixed prose                |
| May create oversized segments when separators are sparse | Attempts smaller boundaries           |

A single separator may not produce the desired chunk sizes if the source has very long sections without that separator.

## 8.2 When to use it

Use it when:

- The source has consistent delimiters.
- You know the appropriate split boundary.
- You want simple, predictable behavior.

For general documents, recursive splitting is often a better starting point.

---

# 9. Token-Based Text Splitting

Character counts and token counts are different.

Language models process tokens, not characters.

A token may represent:

- A complete word.
- Part of a word.
- Punctuation.
- Whitespace.
- A special token.

Therefore, a 1,000-character chunk does not necessarily contain 1,000 tokens.

## 9.1 Why token-aware splitting matters

Suppose a model has a context budget of 8,000 tokens.

The prompt may contain:

```text
System instructions
+ User question
+ Conversation history
+ Retrieved documents
+ Output budget
```

The document chunks must fit into the remaining context budget.

Token-aware splitting helps control chunk size according to the model's tokenization.

## 9.2 TokenTextSplitter

Import:

```python
from langchain_text_splitters import TokenTextSplitter
```

Install a tokenizer dependency when required:

```bash
pip install -U tiktoken
```

Example:

```python
from langchain_text_splitters import TokenTextSplitter

splitter = TokenTextSplitter(
    encoding_name="cl100k_base",
    chunk_size=300,
    chunk_overlap=30,
)

chunks = splitter.split_text(
    "LangChain is a framework for building LLM applications. " * 100
)

for chunk in chunks:
    print(chunk)
```

The selected encoding must match the tokenizer assumptions of the target model as closely as possible.

## 9.3 Token-aware recursive splitting

You can also use token-based length measurement with recursive splitting.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    model_name="gpt-4o",
    chunk_size=500,
    chunk_overlap=50,
)
```

This uses a tokenizer-based length function while retaining recursive separator behavior.

Check that the tokenizer mapping is supported for your selected model.

## 9.4 Character versus token splitting

| Character-based                | Token-based                              |
| ------------------------------ | ---------------------------------------- |
| Measures characters            | Measures tokenizer units                 |
| Simple and lightweight         | Better aligned with model context limits |
| Token count varies             | More predictable token budget            |
| Good for general preprocessing | Useful for LLM-specific constraints      |

## 9.5 Important distinction

`chunk_size` has meaning only in relation to the configured length function.

Do not assume a value such as `500` always means 500 tokens.

---

# 10. Markdown-Aware Text Splitting

Markdown documents contain useful structure:

- Headings.
- Subheadings.
- Paragraphs.
- Lists.
- Code blocks.
- Tables.
- Links.

A Markdown-aware strategy attempts to preserve this structure.

## 10.1 MarkdownHeaderTextSplitter

Import:

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter
```

Example:

```python
from langchain_text_splitters import MarkdownHeaderTextSplitter

markdown_document = """
# LangChain

## Models

LangChain supports model integrations.

### Chat Models

Chat models operate on messages.

## Retrievers

Retrievers return relevant documents.
"""

headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]

splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=False,
)

documents = splitter.split_text(markdown_document)

for document in documents:
    print(document.page_content)
    print(document.metadata)
```

The resulting documents can carry heading information in metadata.

Example metadata:

```python
{
    "Header 1": "LangChain",
    "Header 2": "Models",
}
```

Exact output depends on the source headings and splitter configuration.

## 10.2 Why heading metadata matters

Suppose a chunk contains:

```text
Chat models operate on messages.
```

Without context, the chunk may be ambiguous.

With heading metadata:

```python
{
    "Header 1": "LangChain",
    "Header 2": "Models",
    "Header 3": "Chat Models",
}
```

The retrieval system has additional context about where the content belongs.

## 10.3 Combining Markdown splitting with recursive splitting

Header splitting preserves section boundaries, but some sections may still be too large.

A common workflow is:

```text
Markdown Document
       |
       v
Split by Headers
       |
       v
Section Documents
       |
       v
Recursive Character Splitter
       |
       v
Final Chunks
```

Example:

```python
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]

header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=False,
)

section_documents = header_splitter.split_text(
    markdown_document
)

chunk_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
)

final_chunks = chunk_splitter.split_documents(
    section_documents
)
```

This combines structural splitting with size control.

## 10.4 Markdown limitations

Markdown-aware splitting does not automatically guarantee:

- Perfect table preservation.
- Correct code block interpretation.
- Semantic understanding of every section.
- Preservation of every nested structure.

Inspect the resulting chunks before indexing important documentation.

---

# 11. HTML-Aware Text Splitting

HTML contains structural elements such as:

- `h1`, `h2`, `h3`.
- `p`.
- `article`.
- `section`.
- `table`.
- `li`.

A structure-aware strategy can use these boundaries.

## 11.1 HTMLHeaderTextSplitter

Import:

```python
from langchain_text_splitters import HTMLHeaderTextSplitter
```

Example:

```python
from langchain_text_splitters import HTMLHeaderTextSplitter

html = """
<html>
<body>
    <h1>LangChain</h1>

    <h2>Models</h2>
    <p>LangChain supports model integrations.</p>

    <h2>Retrievers</h2>
    <p>Retrievers return relevant documents.</p>
</body>
</html>
"""

headers_to_split_on = [
    ("h1", "Header 1"),
    ("h2", "Header 2"),
]

splitter = HTMLHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
)

documents = splitter.split_text(html)

for document in documents:
    print(document.page_content)
    print(document.metadata)
```

## 11.2 HTML splitting strategy

```text
HTML Document
      |
      v
Parse HTML Structure
      |
      v
Identify Header Boundaries
      |
      v
Create Section Documents
      |
      v
Attach Header Metadata
      |
      v
Apply Size-Based Splitting
```

## 11.3 HTML versus Markdown splitting

| Markdown splitter                  | HTML splitter                     |
| ---------------------------------- | --------------------------------- |
| Works with Markdown syntax         | Works with HTML structure         |
| Uses Markdown heading markers      | Uses HTML heading elements        |
| Useful for technical documentation | Useful for web pages              |
| Heading metadata can be preserved  | Heading metadata can be preserved |

For complex web pages, first extract the relevant content and remove navigation, advertisements, scripts, and unrelated page elements. Then split the cleaned content.

---

# 12. Code-Aware Text Splitting

Source code should not be treated like ordinary prose.

Code has structural boundaries:

- Classes.
- Functions.
- Methods.
- Imports.
- Modules.
- Blocks.
- Language-specific syntax.

A split in the middle of a function may produce a chunk that is difficult to understand or retrieve.

## 12.1 Language-aware separators

LangChain provides language-specific separator configurations through `RecursiveCharacterTextSplitter`.

Example:

```python
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    Language,
)

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=1000,
    chunk_overlap=100,
)

code = """
class UserService:

    def create_user(self, user):
        return user

    def delete_user(self, user_id):
        return True
"""

chunks = splitter.split_text(code)

for chunk in chunks:
    print(chunk)
```

The splitter tries language-relevant boundaries before falling back to smaller separators.

## 12.2 Supported language configurations

Common language configurations include:

- Python.
- JavaScript.
- TypeScript.
- Java.
- C and C++.
- Go.
- Rust.
- Ruby.
- PHP.
- C#.
- HTML.
- Markdown.
- Solidity.
- Other languages supported by the installed package version.

Check the `Language` enum in your installed version for the exact supported set.

## 12.3 Code chunking considerations

For code retrieval, preserve:

- File path.
- Repository.
- Branch or commit.
- Language.
- Class name.
- Function name.
- Symbol type.
- Line range.
- Module relationships.

Example:

```python
from langchain_core.documents import Document

code_document = Document(
    page_content="""
def authenticate_user(username, password):
    ...
""",
    metadata={
        "source": "backend/auth.py",
        "language": "python",
        "symbol": "authenticate_user",
        "symbol_type": "function",
    },
)
```

## 12.4 AST-based splitting

For more accurate code retrieval, use a language parser to identify syntax boundaries.

Abstract Syntax Trees can identify:

- Functions.
- Classes.
- Methods.
- Imports.
- Nested structures.

Example architecture:

```text
Source Code
     |
     v
Language Parser
     |
     v
Abstract Syntax Tree
     |
     v
Extract Functions / Classes
     |
     v
Create Code Documents
     |
     v
Attach Symbol Metadata
     |
     v
Index
```

Recursive character splitting is a useful baseline, but AST-based splitting is preferable when symbol-level retrieval and code relationships are important.

---

# 13. Language-Specific Splitting

Natural languages differ in their sentence and word boundaries.

For example:

- English commonly uses spaces between words.
- Chinese and Japanese do not use spaces in the same way.
- Thai has different word-boundary behavior.
- Other scripts may use distinct punctuation conventions.

## 13.1 Default separators

A common recursive separator sequence is:

```python
[
    "\n\n",
    "\n",
    " ",
    "",
]
```

This works reasonably well for many English-language documents but may not preserve word boundaries in every language.

## 13.2 Custom multilingual separators

Example:

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=[
        "\n\n",
        "\n",
        "。",
        "！",
        "？",
        "；",
        "，",
        " ",
        "",
    ],
)
```

This is an illustrative custom separator list for certain Chinese and multilingual text. Adapt it to the languages and punctuation conventions present in your dataset.

## 13.3 Language-aware chunking considerations

- Preserve sentence boundaries.
- Avoid splitting multi-character words.
- Handle Unicode normalization.
- Use suitable tokenizers.
- Test with real documents.
- Evaluate retrieval in every supported language.

---

# 14. Document Structure and Recursive Splitting

The most effective chunking systems often combine multiple splitting stages.

## 14.1 Structural hierarchy

A document can be represented as:

```text
Document
   |
   +-- Chapter
         |
         +-- Section
               |
               +-- Subsection
                     |
                     +-- Paragraph
                           |
                           +-- Sentence
```

A good chunking strategy should preserve as much of this hierarchy as practical.

## 14.2 Structure-first splitting

A useful approach:

1. Identify document sections.
2. Split at major headings.
3. Split oversized sections into paragraphs.
4. Split oversized paragraphs into sentences.
5. Apply a final size constraint.
6. Preserve the original source hierarchy in metadata.

Example:

```text
Original Document
       |
       v
Chapter Splitting
       |
       v
Section Splitting
       |
       v
Paragraph Splitting
       |
       v
Sentence Splitting
       |
       v
Final Size Validation
```

## 14.3 Why structure-first splitting is useful

Consider a technical document:

```markdown
# Authentication

## JWT

JWT is used for stateless authentication.

## Refresh Tokens

Refresh tokens support session renewal.
```

A generic fixed-length splitter may combine unrelated sections or separate a heading from its explanation.

A structure-aware splitter can preserve the relationship between headings and content.

---

# 15. Semantic Chunking

Semantic chunking attempts to divide text according to changes in meaning rather than only fixed character or token counts.

## 15.1 Core idea

Consider these sentences:

```text
Sentence 1: LangChain supports chat model integrations.
Sentence 2: Chat models process messages and return responses.
Sentence 3: Vector databases store embeddings for similarity search.
Sentence 4: Retrievers use search strategies to return relevant documents.
```

The first two sentences concern chat models.

The last two concern retrieval and vector search.

A semantic chunker attempts to identify meaningful transitions between groups.

## 15.2 Semantic chunking workflow

```text
Original Text
     |
     v
Sentence Segmentation
     |
     v
Generate Sentence Embeddings
     |
     v
Calculate Adjacent Similarity
     |
     v
Detect Semantic Changes
     |
     v
Create Semantic Chunks
```

## 15.3 Similarity-based boundaries

A simplified similarity measure is cosine similarity:

\[
\operatorname(A,B)
==================

\frac{A \cdot B}
{\|A\|\|B\|}
\]

Where:

- \(A\) is the embedding of one text unit.
- \(B\) is the embedding of the next text unit.

A lower similarity may indicate a possible topic transition.

However, semantic similarity alone is not sufficient to determine whether two sentences belong in the same chunk.

## 15.4 SemanticChunker

LangChain integrations have provided semantic chunking implementations through the experimental text-splitter package.

An example commonly used with the experimental package is:

```bash
pip install -U langchain-experimental langchain-openai
```

```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

splitter = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="percentile",
)

documents = splitter.create_documents([
    """
    LangChain supports chat model integrations.
    Chat models process messages and return responses.

    Vector databases store embeddings for similarity search.
    Retrievers use search strategies to return relevant documents.
    """
])
```

Verify the current package and API status before adopting this experimental integration in production.

## 15.5 Breakpoint strategies

Semantic chunking implementations may support different threshold strategies, such as:

- Percentile.
- Standard deviation.
- Interquartile range.
- Gradient-based thresholding.

These strategies determine how large a semantic change must be before a new chunk is created.

Exact options and defaults depend on the installed implementation.

## 15.6 Advantages

- Can preserve topic boundaries.
- Can improve coherence.
- May reduce arbitrary sentence splitting.
- Useful for long-form content with changing subjects.

## 15.7 Limitations

- Requires embedding computation.
- Increases ingestion cost.
- Can be slower than simple splitting.
- Depends on embedding model quality.
- Threshold selection affects output.
- May create inconsistent chunk sizes.

## 15.8 When to use semantic chunking

Consider it when:

- Documents contain frequent topic changes.
- Meaningful boundaries matter more than strict fixed size.
- Evaluation shows fixed-size chunking is insufficient.
- Additional ingestion cost is justified.

Do not assume semantic chunking always outperforms recursive splitting. Compare both using a representative retrieval evaluation dataset.

---

# 16. Sentence-Based Chunking

Sentence-based chunking uses sentence boundaries rather than arbitrary character positions.

A typical workflow:

```text
Text
 |
 v
Sentence Segmentation
 |
 v
Group Sentences
 |
 v
Enforce Size Limit
 |
 v
Create Chunks
```

## 16.1 Example implementation

```python
import re

from langchain_core.documents import Document


def split_sentences(text: str):
    return [
        sentence.strip()
        for sentence in re.split(
            r"(?<=[.!?])\s+",
            text.strip(),
        )
        if sentence.strip()
    ]


def sentence_chunk(
    text: str,
    max_characters: int = 500,
):
    sentences = split_sentences(text)

    chunks = []
    current = ""

    for sentence in sentences:
        candidate = (
            f"{current} {sentence}".strip()
        )

        if len(candidate) > max_characters and current:
            chunks.append(current)
            current = sentence
        else:
            current = candidate

    if current:
        chunks.append(current)

    return chunks
```

This is a basic English-oriented sentence segmentation example. A production implementation should use a robust sentence tokenizer for the languages and document types in use.

## 16.2 Advantages

- Preserves sentence boundaries.
- Produces more readable chunks.
- Avoids many mid-sentence splits.

## 16.3 Limitations

- Sentence length varies.
- Abbreviations can confuse simple regex rules.
- Some languages need specialized segmentation.
- Long sentences may exceed size limits.

---

# 17. Metadata Preservation and Chunk Identification

Metadata preservation is essential because chunks are derived from larger source documents.

Without it, retrieval results may become difficult to trace.

## 17.1 Metadata inheritance

Original document:

```python
from langchain_core.documents import Document

document = Document(
    page_content="LangChain document content " * 100,
    metadata={
        "source": "guide.md",
        "document_id": "guide-001",
        "department": "engineering",
        "version": 2,
    },
)
```

After splitting, chunks should retain the source metadata.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=30,
    add_start_index=True,
)

chunks = splitter.split_documents([document])

for index, chunk in enumerate(chunks):
    chunk.metadata["chunk_index"] = index
```

## 17.2 Useful chunk metadata

| Field                | Purpose                          |
| -------------------- | -------------------------------- |
| `source`           | Original source path or URL      |
| `document_id`      | Stable document identifier       |
| `chunk_id`         | Stable chunk identifier          |
| `chunk_index`      | Chunk order                      |
| `start_index`      | Starting position when available |
| `section`          | Section name                     |
| `page`             | Source page number               |
| `version`          | Document version                 |
| `tenant_id`        | Tenant isolation                 |
| `content_hash`     | Content identity                 |
| `pipeline_version` | Processing version               |

## 17.3 Stable chunk IDs

A simple deterministic ID strategy:

```python
import hashlib


def create_chunk_id(
    document_id: str,
    chunk_index: int,
    content: str,
) -> str:
    payload = (
        f"{document_id}:"
        f"{chunk_index}:"
        f"{content}"
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()
```

A more robust production ID should account for document versioning and the chunking strategy version.

For example:

```text
tenant_id
+ document_id
+ document_version
+ splitter_version
+ chunk_index
```

This allows the system to distinguish chunks generated from different versions of a source document.

## 17.4 Start index

`add_start_index=True` can attach a `start_index` metadata field to chunks where the splitter can determine their source position.

Example:

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    add_start_index=True,
)
```

Do not assume this index is a page number or token offset. It is a character-position-oriented source location for the applicable splitter behavior.

---

# 18. Parent-Child and Hierarchical Chunking

A single chunk size may not work well for every retrieval scenario.

Parent-child chunking uses smaller child chunks for retrieval and larger parent documents for context.

## 18.1 Parent-child concept

```text
             Original Document
                     |
          +----------+----------+
          |                     |
       Parent 1              Parent 2
          |                     |
     +----+----+            +---+----+
     |    |    |            |   |    |
    C1   C2   C3           C4  C5   C6
```

- Parent chunks contain broader context.
- Child chunks contain more focused content.
- Retrieval can search smaller children.
- The application can return the associated parent for a broader answer context.

## 18.2 Why parent-child chunking is useful

Suppose a long policy document contains:

- Policy overview.
- Eligibility.
- Exceptions.
- Procedures.
- Approval requirements.

A small child chunk may contain the exact exception rule.

However, the answer may require the parent section to understand the surrounding eligibility conditions.

Parent-child retrieval can combine precise matching with broader context.

## 18.3 ParentDocumentRetriever

LangChain provides `ParentDocumentRetriever` in its retriever integrations.

A simplified example:

```python
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_core.stores import InMemoryStore
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vectorstore = FAISS.from_documents(
    [],
    embeddings,
)

parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=200,
)

child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50,
)

store = InMemoryStore()

retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)
```

This illustrates the parent/child configuration. The exact import path depends on the LangChain version and package split. In current modular installations, legacy retriever functionality may be exposed through `langchain-classic`.

Add documents using:

```python
retriever.add_documents(documents)
```

Retrieve using:

```python
results = retriever.invoke(
    "What are the refund conditions?"
)
```

A production implementation should use persistent storage, stable IDs, access-control filters, and a clear update/deletion strategy.

## 18.4 Hierarchical retrieval

A hierarchical strategy can use multiple levels:

```text
Document
   |
   v
Chapter-Level Documents
   |
   v
Section-Level Documents
   |
   v
Paragraph-Level Documents
   |
   v
Sentence-Level Units
```

The system may retrieve at one level and expand context at another.

## 18.5 Parent-child trade-offs

| Advantage                      | Trade-off            |
| ------------------------------ | -------------------- |
| Precise child retrieval        | More records         |
| Broader parent context         | Additional storage   |
| Better context reconstruction  | More retrieval logic |
| Flexible retrieval granularity | More complex updates |
| Useful for long documents      | More complex testing |

---

# 19. Advanced Chunking Strategies

## 19.1 Fixed-size chunking

Divides text into equal-sized units.

Advantages:

- Simple.
- Predictable.
- Fast.

Disadvantages:

- Ignores semantic boundaries.
- Can split related concepts.

## 19.2 Recursive chunking

Uses preferred separators recursively.

Advantages:

- Preserves natural text boundaries when possible.
- Useful general-purpose strategy.

Disadvantages:

- Does not understand meaning.
- May still split structured content poorly.

## 19.3 Structure-aware chunking

Uses document structure such as:

- Headings.
- Sections.
- HTML elements.
- Code symbols.
- Tables.

Advantages:

- Preserves hierarchy.
- Better contextual metadata.

Disadvantages:

- Requires source-specific parsing.
- Depends on source quality.

## 19.4 Semantic chunking

Uses semantic changes to select boundaries.

Advantages:

- Can preserve topic coherence.
- Avoids some arbitrary boundaries.

Disadvantages:

- More expensive.
- More complex.
- Requires evaluation.

## 19.5 Sliding-window chunking

Uses a fixed window that advances by a smaller step.

Example:

```text
Window 1: A B C D E F
Window 2:       D E F G H I
Window 3:             G H I J K L
```

This is a useful conceptual model for overlapping chunks.

## 19.6 Sentence-window retrieval

Sentence-window retrieval stores or retrieves a focused sentence while preserving a larger surrounding context window.

For example:

```text
Retrieved sentence:
The refund period is 30 days.

Context window:
Customers can request a refund within 30 days.
Products must be returned in their original condition.
Some digital purchases are excluded.
```

The focused sentence can be matched precisely, while the surrounding context can be supplied to the model.

## 19.7 Late chunking

Late chunking is an embedding-oriented strategy in which a model first processes a longer text context and token-level representations are then pooled into chunk-level embeddings.

Conceptually:

```text
Long Document
      |
      v
Long-Context Encoder
      |
      v
Token-Level Representations
      |
      v
Chunk Boundary Selection
      |
      v
Pool Token Representations
      |
      v
Chunk Embeddings
```

This differs from independently embedding each chunk because token representations can incorporate broader document context.

Late chunking requires a compatible embedding model and implementation. It is not a standard capability of every LangChain text splitter.

## 19.8 Contextual chunking

Contextual chunking enriches each chunk with relevant document-level or section-level context.

Example:

```text
Original chunk:
The system supports automatic renewal.

Contextualized representation:
Section: Subscription Management.
Document: Product Billing Guide.
The system supports automatic renewal.
```

This can improve retrieval when isolated chunks lack enough context.

Be careful not to duplicate excessive text or introduce generated context that changes the original meaning.

## 19.9 Strategy comparison

| Strategy       | Boundary selection            | Complexity  |
| -------------- | ----------------------------- | ----------- |
| Fixed-size     | Length                        | Low         |
| Recursive      | Separators                    | Low         |
| Sentence-based | Sentence boundaries           | Low–medium |
| Markdown-aware | Headings                      | Medium      |
| HTML-aware     | DOM structure                 | Medium      |
| Code-aware     | Language separators or syntax | Medium      |
| Semantic       | Embedding similarity          | High        |
| Parent-child   | Hierarchical structure        | High        |
| Late chunking  | Encoder context and pooling   | High        |

---

# 20. Chunking for RAG Systems

Chunking is a critical design decision in Retrieval-Augmented Generation.

## 20.1 RAG workflow

```text
              Source Documents
                     |
                     v
               Document Loaders
                     |
                     v
              Document Transformers
                     |
                     v
                Text Splitting
                     |
                     v
              Document Chunks
                     |
                     v
                 Embeddings
                     |
                     v
               Vector Database
                     |
                     v
                  Retriever
                     |
                     v
                Relevant Chunks
                     |
                     v
                 LLM Context
                     |
                     v
                  Answer
```

## 20.2 Why chunking affects retrieval

Embedding models map text into vector representations.

If a chunk contains several unrelated topics, its embedding may represent multiple concepts.

This can make it harder to retrieve the most relevant content for a specific query.

Smaller, coherent chunks can improve retrieval precision, but chunks that are too small may lack enough context to represent their meaning.

## 20.3 Chunking and retrieval precision

Consider a document containing:

```text
Authentication
- Access tokens
- Refresh tokens
- Password hashing

Database
- Indexing
- Transactions
- Replication
```

A single large chunk combines unrelated concepts.

A section-aware strategy can create independent chunks for authentication and database topics.

## 20.4 Chunking and recall

Recall can suffer when relevant information is separated across multiple chunks.

For example:

```text
Chunk 1:
The employee is eligible for leave after completing probation.

Chunk 2:
The annual leave entitlement is 20 days.
```

A question about annual leave eligibility may require both chunks.

Potential solutions include:

- Moderate overlap.
- Parent-child retrieval.
- Metadata-aware filtering.
- Larger contextual chunks.
- Query-time context expansion.

## 20.5 Retrieval quality is not just chunk size

Other important factors include:

- Embedding model.
- Query formulation.
- Metadata filters.
- Vector similarity metric.
- Hybrid retrieval.
- Reranking.
- Top-k selection.
- Context assembly.
- Evaluation dataset quality.

Chunking should be evaluated as part of the complete retrieval system.

---

# 21. Chunking for Different Data Types

Different content types require different splitting strategies.

| Data type              | Recommended starting strategy                |
| ---------------------- | -------------------------------------------- |
| General prose          | Recursive character splitting                |
| Markdown documentation | Header splitting + recursive splitting       |
| HTML documentation     | HTML header splitting + size-based splitting |
| Source code            | Language-aware or AST-based splitting        |
| CSV                    | Row or logical-record documents              |
| JSON                   | Record-aware transformation                  |
| Tables                 | Preserve rows, columns, and headers          |
| Legal policies         | Section and clause boundaries                |
| Research papers        | Heading, paragraph, and section hierarchy    |
| Chat transcripts       | Conversation or turn boundaries              |
| Logs                   | Timestamp and event boundaries               |
| API documentation      | Endpoint and operation boundaries            |

## 21.1 Tables

A table should preserve:

- Column headers.
- Row relationships.
- Units.
- Footnotes.
- Table title.
- Source page.

A chunk containing values without column names may become meaningless.

## 21.2 Legal and policy documents

Preserve:

- Clause numbers.
- Section titles.
- Definitions.
- Exceptions.
- Cross-references.
- Effective dates.

Do not split a legal exception from the clause it modifies without preserving the relationship.

## 21.3 Chat transcripts

Conversation data should preserve:

- Speaker.
- Message order.
- Conversation ID.
- Timestamp.
- Relevant turn boundaries.

Arbitrarily splitting across speaker turns can make dialogue difficult to interpret.

## 21.4 Logs

Log chunking should preserve:

- Timestamp.
- Severity.
- Service.
- Trace ID.
- Event boundary.

Grouping by time window or request trace may be more useful than splitting by character count.

---

# 22. Chunking Quality Evaluation

A chunking strategy should be evaluated using real retrieval tasks.

## 22.1 Why evaluation matters

A chunking strategy that produces visually clean text may still retrieve poor results.

Evaluate:

- Whether relevant information appears in retrieved chunks.
- Whether the chunk contains enough context.
- Whether unrelated information dominates.
- Whether the source can be traced.
- Whether answer generation improves.

## 22.2 Chunk quality dimensions

| Dimension            | Question                                      |
| -------------------- | --------------------------------------------- |
| Coherence            | Does the chunk represent one meaningful unit? |
| Completeness         | Does it contain enough information?           |
| Context preservation | Are necessary relationships retained?         |
| Granularity          | Is it neither too broad nor too narrow?       |
| Traceability         | Can it be mapped to the source?               |
| Retrieval relevance  | Does it match likely queries?                 |
| Duplication          | Is repeated content excessive?                |

## 22.3 Retrieval evaluation metrics

Common metrics include:

### Precision@k

The proportion of retrieved results among the top \(k\) that are relevant.

\[
Precision@k =
\frac{\text{Relevant retrieved results}}
{k}
\]

### Recall@k

The proportion of all relevant results that appear in the top \(k\).

\[
Recall@k =
\frac{\text{Relevant retrieved results}}
{\text{Total relevant results}}
\]

### Mean Reciprocal Rank

Measures the position of the first relevant result across queries.

\[
MRR =
\frac{1}{|Q|}
\sum_{i=1}^{|Q|}
\frac{1}{rank_i}
\]

### Normalized Discounted Cumulative Gain

Measures ranking quality while accounting for graded relevance.

These metrics evaluate retrieval behavior, not chunk quality in isolation. Use them alongside human inspection and answer-quality evaluation.

## 22.4 Chunking experiment

Compare multiple configurations.

| Experiment | Strategy                   |       Chunk size |  Overlap |
| ---------- | -------------------------- | ---------------: | -------: |
| A          | Recursive                  |   300 characters |       30 |
| B          | Recursive                  |   500 characters |       50 |
| C          | Recursive                  | 1,000 characters |      100 |
| D          | Markdown-aware + recursive |   800 characters |       80 |
| E          | Semantic                   |  Threshold-based | Variable |

These are experimental configurations, not recommended universal defaults.

Measure:

- Retrieval precision.
- Retrieval recall.
- MRR or NDCG.
- Answer correctness.
- Context token count.
- Indexing time.
- Embedding cost.
- Storage size.

## 22.5 Chunking evaluation workflow

```text
Representative Documents
          |
          v
Generate Multiple Chunk Sets
          |
          v
Build Separate Test Indexes
          |
          v
Run Fixed Query Dataset
          |
          v
Measure Retrieval Metrics
          |
          v
Evaluate Generated Answers
          |
          v
Compare Quality and Cost
          |
          v
Select Configuration
```

Do not select chunk size based only on intuition.

---

# 23. Production Chunking Architecture

## 23.1 Production workflow

```text
                Document Sources
                       |
                       v
                Document Loaders
                       |
                       v
              Raw Document Registry
                       |
                       v
              Document Normalization
                       |
                       v
              Structure Identification
                       |
                       v
                 Chunking Engine
                       |
          +------------+------------+
          |            |            |
       Recursive    Structure     Semantic
       Splitter      Splitter      Splitter
          |            |            |
          +------------+------------+
                       |
                       v
               Chunk Validation
                       |
                       v
              Metadata Enrichment
                       |
                       v
              Stable Chunk Identity
                       |
                       v
              Deduplication / Diff
                       |
                       v
               Embedding Pipeline
                       |
                       v
                Vector Database
```

## 23.2 Chunking service responsibilities

A production chunking service should:

- Select a strategy based on document type.
- Apply configured size limits.
- Preserve source metadata.
- Generate stable chunk identifiers.
- Validate chunk content.
- Record processing versions.
- Support deterministic reprocessing.
- Track source-to-chunk relationships.
- Handle updates and deletions.

## 23.3 Strategy selection

Example configuration:

```python
CHUNKING_CONFIG = {
    "markdown": {
        "strategy": "markdown_recursive",
        "chunk_size": 800,
        "chunk_overlap": 100,
    },
    "pdf": {
        "strategy": "recursive",
        "chunk_size": 700,
        "chunk_overlap": 100,
    },
    "code": {
        "strategy": "language_aware",
        "chunk_size": 1000,
        "chunk_overlap": 100,
    },
    "csv": {
        "strategy": "record_based",
    },
}
```

A configuration registry makes the chunking policy explicit and easier to version.

## 23.4 Versioning chunking configurations

Chunk output depends on:

- Source content.
- Extraction implementation.
- Normalization logic.
- Splitter implementation.
- Chunk size.
- Overlap.
- Separators.
- Tokenizer.
- Metadata policy.

Record a pipeline version:

```python
chunk.metadata["chunking_version"] = "v2"
```

When the strategy changes, the application can identify which chunks require reprocessing.

## 23.5 Re-indexing after chunking changes

Changing the chunking algorithm may alter every chunk ID.

A safe migration process:

1. Build a new chunk collection.
2. Validate chunk counts and metadata.
3. Generate embeddings.
4. Evaluate retrieval quality.
5. Switch the active index or collection.
6. Retain the old version for rollback.
7. Remove old records after validation.

This is safer than modifying an active index without a migration plan.

---

# 24. Performance and Cost Optimization

## 24.1 Factors affecting cost

Chunking affects:

- Number of embeddings.
- Embedding API requests.
- Vector storage.
- Indexing time.
- Retrieval latency.
- LLM prompt tokens.

Smaller chunks generally create more records, although actual cost depends on the complete pipeline.

## 24.2 Embedding cost

Suppose a document collection produces \(N\) chunks.

The embedding workload depends on:

- Total tokens across chunks.
- Model pricing.
- Batch efficiency.
- Duplicate content.
- Reprocessing frequency.

Overlapping chunks repeat tokens, which can increase embedding workload.

## 24.3 Optimization techniques

| Technique              | Benefit                                   |
| ---------------------- | ----------------------------------------- |
| Content hashing        | Skip unchanged chunks                     |
| Deduplication          | Avoid repeated embeddings                 |
| Batch embedding        | Improve throughput                        |
| Incremental processing | Reduce re-indexing                        |
| Lazy transformation    | Control memory use                        |
| Strategy routing       | Avoid expensive methods where unnecessary |
| Cached results         | Reuse deterministic processing            |
| Versioned pipelines    | Reprocess only affected content           |

## 24.4 Avoid premature semantic chunking

Semantic chunking can add embedding computation during ingestion.

Use it when its retrieval-quality improvement justifies the added processing cost.

A simpler recursive splitter may be sufficient for many technical documents.

---

# 25. Common Chunking Mistakes

| Mistake                                    | Consequence                       | Better approach                |
| ------------------------------------------ | --------------------------------- | ------------------------------ |
| Treating character size as token size      | Unexpected context overflow       | Use token-aware measurement    |
| Using extremely small chunks               | Loss of context                   | Evaluate larger chunks         |
| Using extremely large chunks               | Lower retrieval precision         | Split by structure             |
| Excessive overlap                          | Duplicate retrieval results       | Tune overlap                   |
| Ignoring headings                          | Ambiguous chunks                  | Preserve structural metadata   |
| Splitting code as prose                    | Broken symbols and functions      | Use language-aware parsing     |
| Splitting tables arbitrarily               | Lost row-column relationships     | Use table-aware processing     |
| Ignoring source metadata                   | Poor traceability                 | Preserve document identity     |
| Using semantic chunking without evaluation | Extra cost without proven benefit | Benchmark against a baseline   |
| Reusing unstable chunk IDs                 | Incorrect updates                 | Use deterministic IDs          |
| Changing chunking without re-indexing      | Mixed chunk versions              | Version and migrate indexes    |
| Evaluating only chunk length               | Misleading quality assumptions    | Evaluate retrieval and answers |

---

# 26. Practical Project: Production-Ready Chunking Pipeline

## 26.1 Project objective

Build a reusable chunking service that accepts LangChain documents and produces validated, metadata-rich chunks.

Requirements:

- Recursive splitting.
- Markdown-aware splitting.
- Source metadata preservation.
- Chunk index generation.
- Stable chunk IDs.
- Chunk validation.
- Processing statistics.

## 26.2 Project structure

```text
chunking-engine/
│
├── src/
│   ├── splitters/
│   │   ├── recursive.py
│   │   ├── markdown.py
│   │   └── strategy.py
│   │
│   ├── processing/
│   │   ├── metadata.py
│   │   ├── chunk_ids.py
│   │   └── validation.py
│   │
│   └── pipeline.py
│
├── tests/
│   └── test_chunking.py
│
└── requirements.txt
```

## 26.3 Install dependencies

```bash
pip install -U langchain-core langchain-text-splitters
```

## 26.4 Recursive splitter

`src/splitters/recursive.py`

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_recursive_splitter(
    chunk_size=800,
    chunk_overlap=100,
):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size"
        )

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
```

## 26.5 Markdown splitter

`src/splitters/markdown.py`

```python
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


def split_markdown(
    text,
    chunk_size=800,
    chunk_overlap=100,
):
    headers = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers,
        strip_headers=False,
    )

    section_documents = header_splitter.split_text(text)

    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )

    return recursive_splitter.split_documents(
        section_documents
    )
```

## 26.6 Stable chunk IDs

`src/processing/chunk_ids.py`

```python
import hashlib


def generate_chunk_id(
    document_id,
    document_version,
    chunk_index,
    content,
    pipeline_version,
):
    payload = "|".join([
        str(document_id),
        str(document_version),
        str(chunk_index),
        str(pipeline_version),
        content,
    ])

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()
```

## 26.7 Metadata enrichment

`src/processing/metadata.py`

```python
from src.processing.chunk_ids import generate_chunk_id


def enrich_chunk_metadata(
    chunks,
    document_id,
    document_version,
    pipeline_version="v1",
):
    for index, chunk in enumerate(chunks):
        chunk.metadata.update({
            "document_id": document_id,
            "document_version": document_version,
            "chunk_index": index,
            "pipeline_version": pipeline_version,
        })

        chunk.metadata["chunk_id"] = generate_chunk_id(
            document_id=document_id,
            document_version=document_version,
            chunk_index=index,
            content=chunk.page_content,
            pipeline_version=pipeline_version,
        )

    return chunks
```

## 26.8 Chunk validation

`src/processing/validation.py`

```python
from langchain_core.documents import Document


def validate_chunks(chunks):
    valid = []

    for chunk in chunks:
        if not isinstance(chunk, Document):
            raise TypeError("Expected Document")

        if not chunk.page_content.strip():
            continue

        if "document_id" not in chunk.metadata:
            raise ValueError("Missing document_id")

        if "chunk_id" not in chunk.metadata:
            raise ValueError("Missing chunk_id")

        valid.append(chunk)

    return valid
```

## 26.9 Pipeline

`src/pipeline.py`

```python
from src.splitters.recursive import create_recursive_splitter
from src.processing.metadata import enrich_chunk_metadata
from src.processing.validation import validate_chunks


def chunk_documents(
    documents,
    chunk_size=800,
    chunk_overlap=100,
    pipeline_version="v1",
):
    splitter = create_recursive_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = splitter.split_documents(documents)

    enriched_chunks = []

    for document_index, document in enumerate(documents):
        document_chunks = [
            chunk
            for chunk in chunks
            if chunk.metadata.get("source")
            == document.metadata.get("source")
        ]

        document_id = document.metadata.get(
            "document_id",
            f"document-{document_index}",
        )

        enriched_chunks.extend(
            enrich_chunk_metadata(
                document_chunks,
                document_id=document_id,
                document_version=document.metadata.get(
                    "version",
                    "1",
                ),
                pipeline_version=pipeline_version,
            )
        )

    return validate_chunks(enriched_chunks)
```

**Implementation note:** The simple source-based association above is suitable only when source values uniquely identify each input document. If multiple documents share the same source, this approach can associate chunks incorrectly or duplicate them. For production, split each input document independently and enrich its own output before combining the results.

A safer implementation:

```python
from src.splitters.recursive import create_recursive_splitter
from src.processing.metadata import enrich_chunk_metadata
from src.processing.validation import validate_chunks


def chunk_documents(
    documents,
    chunk_size=800,
    chunk_overlap=100,
    pipeline_version="v1",
):
    splitter = create_recursive_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    all_chunks = []

    for index, document in enumerate(documents):
        document_chunks = splitter.split_documents(
            [document]
        )

        document_id = document.metadata.get(
            "document_id",
            f"document-{index}",
        )

        document_chunks = enrich_chunk_metadata(
            document_chunks,
            document_id=document_id,
            document_version=document.metadata.get(
                "version",
                "1",
            ),
            pipeline_version=pipeline_version,
        )

        all_chunks.extend(document_chunks)

    return validate_chunks(all_chunks)
```

## 26.10 Usage

```python
from langchain_core.documents import Document

from src.pipeline import chunk_documents


documents = [
    Document(
        page_content=(
            "LangChain provides integrations, retrievers, "
            "tools, and document processing capabilities. "
        ) * 50,
        metadata={
            "source": "langchain-guide.md",
            "document_id": "guide-001",
            "version": 1,
            "category": "technical",
        },
    )
]

chunks = chunk_documents(
    documents,
    chunk_size=500,
    chunk_overlap=50,
)

print("Total chunks:", len(chunks))

for chunk in chunks[:3]:
    print(chunk.metadata)
    print(chunk.page_content[:200])
```

## 26.11 Production extensions

- [ ] Add token-aware splitting.
- [ ] Add code-aware splitting.
- [ ] Add HTML-aware splitting.
- [ ] Add table-aware extraction.
- [ ] Add semantic chunking experiments.
- [ ] Add parent-child relationships.
- [ ] Add deterministic processing tests.
- [ ] Add chunk quality metrics.
- [ ] Add pipeline version migration.
- [ ] Add incremental re-chunking.
- [ ] Add chunk-level deduplication.
- [ ] Add source deletion propagation.

---

# 27. Interview Questions and Answers

## Q1. What is document transformation in LangChain?

Document transformation is the process of modifying loaded documents for downstream use. It includes splitting, cleaning, filtering, metadata enrichment, and other processing operations.

## Q2. What is text chunking?

Text chunking divides large documents into smaller units so they can be independently embedded, indexed, retrieved, or processed.

## Q3. Why is chunking important in RAG?

Chunking controls retrieval granularity and context size. Good chunks improve the probability of retrieving focused and useful information.

## Q4. What is `RecursiveCharacterTextSplitter`?

It is a general-purpose splitter that attempts preferred separators recursively, commonly trying paragraph, line, word, and character boundaries.

## Q5. What is the difference between `split_text()` and `split_documents()`?

`split_text()` accepts text and returns text chunks. `split_documents()` accepts LangChain documents and returns split `Document` objects while preserving metadata.

## Q6. What is chunk overlap?

Overlap is the repeated content shared between adjacent chunks. It helps preserve context across chunk boundaries.

## Q7. What happens when chunk size is too small?

Chunks may lose context, become difficult to interpret, and increase the number of embeddings and vector records.

## Q8. What happens when chunk size is too large?

Chunks may contain unrelated topics, reduce retrieval precision, and consume more context tokens.

## Q9. What is token-based splitting?

Token-based splitting measures chunk size using tokenizer units rather than characters, making it more suitable for controlling LLM context budgets.

## Q10. What is Markdown-aware splitting?

It divides Markdown content using heading structure and can preserve heading information as metadata.

## Q11. How is code chunking different from ordinary text chunking?

Code has syntax and structural boundaries. Function-, class-, or AST-based splitting can preserve executable units more effectively than arbitrary prose splitting.

## Q12. What is semantic chunking?

Semantic chunking attempts to create boundaries based on changes in meaning, often using embeddings and similarity thresholds.

## Q13. What is parent-child chunking?

It retrieves smaller child chunks but can return larger parent documents to provide more context.

## Q14. What is the difference between character-based and token-based splitting?

Character-based splitting measures string length. Token-based splitting measures units produced by a tokenizer.

## Q15. Why should metadata be preserved after splitting?

It allows chunks to be traced to their original documents and supports filtering, authorization, versioning, and debugging.

## Q16. What is late chunking?

Late chunking generates contextual token representations for a larger text before pooling them into chunk-level embeddings.

## Q17. How do you evaluate a chunking strategy?

Use representative queries and compare retrieval metrics, answer quality, context usage, processing time, and storage cost.

## Q18. Is semantic chunking always better than recursive splitting?

No. It adds computation and complexity. It should be adopted only when evaluation demonstrates meaningful improvements.

## Q19. How would you chunk a large technical documentation repository?

Preserve file paths and headings, split by sections, recursively split oversized sections, and retain source, version, and section metadata.

## Q20. How would you handle chunking strategy changes in production?

Version the strategy, create a new chunk collection, reprocess affected documents, evaluate the new index, switch traffic safely, and retain rollback capability.

## Q21. What is the relationship between chunking and embedding?

Chunking creates the text units that are passed to embedding models. The embedding model converts those units into vector representations.

## Q22. How do you avoid duplicate chunks?

Use deterministic chunk identifiers, normalized content hashes, stable document versions, and idempotent indexing.

---

# 28. Advanced Exercises

## Beginner

- [ ] Split a string using `CharacterTextSplitter`.
- [ ] Split a document using `RecursiveCharacterTextSplitter`.
- [ ] Compare chunk sizes.
- [ ] Experiment with different overlap values.
- [ ] Inspect metadata after splitting.

## Intermediate

- [ ] Build a Markdown header splitter.
- [ ] Combine Markdown splitting with recursive splitting.
- [ ] Implement token-aware splitting.
- [ ] Implement sentence-based chunking.
- [ ] Create custom separators.
- [ ] Split Python code using language-aware configuration.

## Advanced

- [ ] Implement semantic chunking.
- [ ] Build a parent-child retrieval structure.
- [ ] Create deterministic chunk IDs.
- [ ] Build a document-specific chunking configuration.
- [ ] Implement chunk-level deduplication.
- [ ] Compare three chunking configurations using a fixed query dataset.

## Expert

- [ ] Design a multi-format chunking engine.
- [ ] Implement AST-based code chunking.
- [ ] Build table-aware chunking.
- [ ] Experiment with late chunking.
- [ ] Design versioned chunk migrations.
- [ ] Implement incremental re-chunking.
- [ ] Measure retrieval quality and embedding cost.
- [ ] Build a production chunk quality dashboard.

---

# 29. Revision Checklist

## Fundamentals

- [ ] Understand document transformers.
- [ ] Understand text splitting.
- [ ] Understand chunking.
- [ ] Understand why chunking matters in RAG.
- [ ] Understand the relationship between loaders and splitters.

## Core splitters

- [ ] CharacterTextSplitter.
- [ ] RecursiveCharacterTextSplitter.
- [ ] TokenTextSplitter.
- [ ] MarkdownHeaderTextSplitter.
- [ ] HTMLHeaderTextSplitter.
- [ ] Language-aware splitting.

## Advanced strategies

- [ ] Sentence-based chunking.
- [ ] Semantic chunking.
- [ ] Structure-aware chunking.
- [ ] Parent-child chunking.
- [ ] Hierarchical chunking.
- [ ] Sliding-window chunking.
- [ ] Sentence-window retrieval.
- [ ] Late chunking.
- [ ] Contextual chunking.

## Production engineering

- [ ] Chunk metadata.
- [ ] Stable chunk IDs.
- [ ] Chunking configuration versioning.
- [ ] Incremental re-chunking.
- [ ] Deduplication.
- [ ] Quality evaluation.
- [ ] Performance optimization.
- [ ] Cost optimization.
- [ ] Safe index migration.

---

# 30. Quick Reference

## Common imports

```python
from langchain_core.documents import Document

from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
    MarkdownHeaderTextSplitter,
    HTMLHeaderTextSplitter,
    Language,
)
```

## Recursive splitting

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
)

chunks = splitter.split_documents(documents)
```

## Character splitting

```python
splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=800,
    chunk_overlap=100,
)
```

## Token splitting

```python
splitter = TokenTextSplitter(
    encoding_name="cl100k_base",
    chunk_size=500,
    chunk_overlap=50,
)
```

## Markdown splitting

```python
splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "Header 1"),
        ("##", "Header 2"),
    ],
)
```

## Code splitting

```python
splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=1000,
    chunk_overlap=100,
)
```

## Important methods

| Method | Purpose
