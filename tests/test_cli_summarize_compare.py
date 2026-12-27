from unittest.mock import patch

import pytest

from bridgekit.cli import main


def test_summarize_passes_options(capsys):
    argv = ["bridgekit", "summarize", "analysis", "--audience", "board", "--provider", "openai", "--max-tokens", "512"]
    with patch("sys.argv", argv), patch("bridgekit.cli.summarize", return_value="summary") as summarize:
        main()

    summarize.assert_called_once_with(
        text="analysis", audience="board", provider="openai", model=None, max_tokens=512
    )
    assert capsys.readouterr().out == "summary\n"


def test_compare_passes_options(capsys):
    argv = [
        "bridgekit", "compare", "analysis", "--tool", "plan", "--providers", "openai", "ollama",
        "--model-a", "gpt-4o", "--model-b", "llama3.2", "--max-tokens", "256",
    ]
    with patch("sys.argv", argv), patch("bridgekit.cli.compare", return_value="comparison") as compare:
        main()

    compare.assert_called_once_with(
        text="analysis", tool="plan", providers=["openai", "ollama"],
        model_a="gpt-4o", model_b="llama3.2", max_tokens=256,
    )
    assert capsys.readouterr().out == "comparison\n"


def test_compare_defaults():
    with patch("sys.argv", ["bridgekit", "compare", "analysis"]), patch("bridgekit.cli.compare") as compare:
        main()

    compare.assert_called_once_with(
        text="analysis", tool="evaluate", providers=None, model_a=None, model_b=None, max_tokens=1024
    )


@pytest.mark.parametrize("args", [
    ["summarize"],
    ["compare"],
    ["compare", "analysis", "--providers", "openai"],
    ["compare", "analysis", "--tool", "unknown"],
    ["summarize", "analysis", "--max-tokens", "0"],
])
def test_invalid_arguments_exit(args):
    with patch("sys.argv", ["bridgekit", *args]), pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
