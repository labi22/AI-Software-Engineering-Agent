"""Tests for repository discovery, filtering, and AST/line-aware code chunking."""

from pathlib import Path
import pytest

from ai_software_engineering_agent.ingestion import (
    IngestionError,
    RemoteRepositoryError,
    RepositoryAccessError,
    chunk_document,
    discover_files,
    parse_file,
    validate_github_repository_url,
    validate_repository_path,
)
from ai_software_engineering_agent.models import FileDocument
from ai_software_engineering_agent.tree_sitter_parsers import tree_sitter_available


def test_validate_repository_path_rejects_nonexistent_directory(tmp_path: Path):
    non_existent = tmp_path / "non_existent_dir"
    with pytest.raises(RepositoryAccessError, match="does not exist"):
        validate_repository_path(non_existent)


def test_validate_repository_path_enforces_allowed_roots(tmp_path: Path):
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    forbidden_dir = tmp_path / "forbidden"
    forbidden_dir.mkdir()

    # Allowed dir succeeds
    valid = validate_repository_path(allowed_dir, allowed_roots=[allowed_dir])
    assert valid == allowed_dir.resolve()

    # Forbidden dir fails
    with pytest.raises(RepositoryAccessError, match="not within ALLOWED_REPOSITORY_ROOTS"):
        validate_repository_path(forbidden_dir, allowed_roots=[allowed_dir])


def test_discover_files_ignores_excluded_dirs_and_binaries(tmp_path: Path):
    repo = tmp_path / "test_repo"
    repo.mkdir()

    # Create allowed files
    (repo / "main.py").write_text("print('hello')", encoding="utf-8")
    (repo / "README.md").write_text("# Test Repo", encoding="utf-8")
    sub = repo / "pkg"
    sub.mkdir()
    (sub / "logic.py").write_text("def run(): pass", encoding="utf-8")

    # Create excluded directories and files
    git_dir = repo / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("git config", encoding="utf-8")

    pycache_dir = repo / "__pycache__"
    pycache_dir.mkdir()
    (pycache_dir / "main.cpython-311.pyc").write_bytes(b"\x00\x01\x02")

    (repo / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (repo / "analysis.ipynb").write_text('{"cells": []}', encoding="utf-8")

    discovered = discover_files(repo)
    file_names = [p.name for p in discovered]

    assert "main.py" in file_names
    assert "README.md" in file_names
    assert "logic.py" in file_names
    assert "config" not in file_names
    assert "main.cpython-311.pyc" not in file_names
    assert "image.png" not in file_names
    assert "analysis.ipynb" not in file_names


@pytest.mark.parametrize(
    ("raw_url", "canonical_url"),
    [
        (
            "https://github.com/labi22/Fixed-Income-Analytics-Bond-Valuation-Platform",
            "https://github.com/labi22/Fixed-Income-Analytics-Bond-Valuation-Platform.git",
        ),
        ("https://github.com/labi22/example.git", "https://github.com/labi22/example.git"),
    ],
)
def test_validate_github_repository_url_accepts_canonical_public_urls(raw_url: str, canonical_url: str):
    assert validate_github_repository_url(raw_url) == canonical_url


@pytest.mark.parametrize(
    "url",
    [
        "git@github.com:labi22/example.git",
        "http://github.com/labi22/example",
        "https://github.com/labi22/example/issues",
        "https://github.com/labi22/example?ref=main",
        "https://user:secret@github.com/labi22/example",
        "https://gitlab.com/labi22/example",
    ],
)
def test_validate_github_repository_url_rejects_unsafe_or_unsupported_urls(url: str):
    with pytest.raises(RemoteRepositoryError):
        validate_github_repository_url(url)


def test_discover_files_enforces_remote_ingestion_limits(tmp_path: Path):
    repo = tmp_path / "limited"
    repo.mkdir()
    (repo / "one.py").write_text("one = 1", encoding="utf-8")
    (repo / "two.py").write_text("two = 2", encoding="utf-8")

    with pytest.raises(IngestionError, match="file limit"):
        discover_files(repo, max_files=1)
    with pytest.raises(IngestionError, match="size limit"):
        discover_files(repo, max_total_bytes=1)


def test_parse_file_extracts_metadata(tmp_path: Path):
    file_path = tmp_path / "calc.py"
    file_path.write_text("x = 10\ny = 20\nprint(x + y)\n", encoding="utf-8")

    doc = parse_file(file_path, tmp_path)
    assert doc is not None
    assert doc.language == "python"
    assert doc.line_count == 3
    assert doc.relative_path == "calc.py"
    assert doc.size_bytes > 0


def test_chunk_document_python_ast_extracts_functions_and_classes():
    code = (
        "import math\n"
        "\n"
        "class YieldCalculator:\n"
        "    \"\"\"Calculates bond yield.\"\"\"\n"
        "    def __init__(self, face_value: float):\n"
        "        self.face_value = face_value\n"
        "\n"
        "    def calculate_ytm(self, price: float, rate: float) -> float:\n"
        "        return (rate * self.face_value) / price\n"
        "\n"
        "def discount_factor(rate: float, t: float) -> float:\n"
        "    return math.exp(-rate * t)\n"
    )
    doc = FileDocument(
        file_path=Path("models/yield.py"),
        relative_path="models/yield.py",
        language="python",
        content=code,
        line_count=len(code.splitlines()),
        size_bytes=len(code.encode("utf-8")),
    )

    chunks = chunk_document(doc, repo_id="bond-lab")
    assert len(chunks) >= 3

    symbols = [c.symbol_name for c in chunks if c.symbol_name]
    assert "YieldCalculator" in symbols or any("YieldCalculator" in (s or "") for s in symbols)
    assert any("calculate_ytm" in (s or "") for s in symbols)
    assert any("discount_factor" in (s or "") for s in symbols)

    for c in chunks:
        assert c.repo_id == "bond-lab"
        assert c.file_path == "models/yield.py"
        assert c.start_line <= c.end_line
        assert len(c.content) > 0


def test_chunk_document_splits_oversized_class_methods():
    method_body = "\n".join(f"        value_{index} = {index}" for index in range(45))
    code = f"class LargeCalculator:\n    def calculate(self):\n{method_body}\n        return value_0\n"
    doc = FileDocument(
        file_path=Path("large.py"),
        relative_path="large.py",
        language="python",
        content=code,
        line_count=len(code.splitlines()),
        size_bytes=len(code.encode("utf-8")),
    )

    chunks = chunk_document(doc, repo_id="test-repo", max_lines=10, overlap=2)
    method_chunks = [chunk for chunk in chunks if chunk.symbol_name == "LargeCalculator.calculate"]

    assert len(method_chunks) > 1
    assert all(chunk.end_line - chunk.start_line + 1 <= 10 for chunk in method_chunks)


def test_chunk_document_sliding_window_for_markdown():
    text = "\n".join([f"Line {i}: Documentation content about topic {i}" for i in range(1, 101)])
    doc = FileDocument(
        file_path=Path("docs/guide.md"),
        relative_path="docs/guide.md",
        language="markdown",
        content=text,
        line_count=100,
        size_bytes=len(text.encode("utf-8")),
    )

    chunks = chunk_document(doc, repo_id="test-repo", max_lines=40, overlap=10)
    assert len(chunks) >= 3
    assert chunks[0].start_line == 1
    assert chunks[0].end_line == 40
    assert chunks[1].start_line == 31  # 40 - 10 + 1


@pytest.mark.parametrize(
    ("language", "source", "expected_symbols"),
    [
        (
            "javascript",
            "class Bond {\n  price() { return 100; }\n}\nfunction yieldToMaturity() { return 0.05; }\n",
            {"Bond", "Bond.price", "yieldToMaturity"},
        ),
        (
            "typescript",
            "interface Priced { value(): number; }\nclass Bond implements Priced {\n  value(): number { return 100; }\n}\n",
            {"Priced", "Bond", "Bond.value"},
        ),
        (
            "java",
            "public class Bond {\n  public double price() { return 100.0; }\n}\n",
            {"Bond", "Bond.price"},
        ),
        (
            "go",
            "package bond\n\ntype Curve struct {}\nfunc Price() float64 { return 100 }\n",
            {"Curve", "Price"},
        ),
        (
            "csharp",
            "public class Bond {\n  public decimal Price() { return 100m; }\n}\n",
            {"Bond", "Bond.Price"},
        ),
    ],
)
def test_chunk_document_extracts_tree_sitter_symbols(
    language: str, source: str, expected_symbols: set[str],
):
    if not tree_sitter_available(language):
        pytest.skip(f"Tree-sitter grammar for {language} is not installed")
    doc = FileDocument(
        file_path=Path(f"example.{language}"), relative_path=f"example.{language}",
        language=language, content=source, line_count=len(source.splitlines()),
        size_bytes=len(source.encode("utf-8")),
    )

    chunks = chunk_document(doc, repo_id="polyglot")
    symbols = {chunk.symbol_name for chunk in chunks if chunk.symbol_name}

    assert expected_symbols <= symbols


def test_chunk_document_falls_back_to_line_windows_for_invalid_tree_sitter_source():
    source = "public class Broken { public void run( { }"
    doc = FileDocument(
        file_path=Path("Broken.java"), relative_path="Broken.java", language="java",
        content=source, line_count=1, size_bytes=len(source),
    )

    chunks = chunk_document(doc, repo_id="polyglot")

    assert len(chunks) == 1
    assert chunks[0].symbol_name is None
    assert chunks[0].content == source
