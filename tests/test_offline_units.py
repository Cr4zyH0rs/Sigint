"""Fast offline runs of the stress tests that need no radio, network, model or decoder
(ring buffer, slicer, SQLite log, WSJT-X UDP parser, Ollama client against a local mock,
Whisper wrapper with a mocked model). Each must report zero failures."""
import pytest

import run_all


@pytest.mark.parametrize("name", ["ringbuffer", "slicer", "sqlite", "wsjtx_udp", "ollama_client",
                                  "whisper_wrapper"])
def test_offline_stress(name):
    out = run_all.TESTS[name](10, 0)
    assert run_all.failures(name, out) == [], out
