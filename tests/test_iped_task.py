"""The IPED plugin against a server that is busy, slow to log in to, or down."""

import importlib.util
import io
import json
import pathlib
import urllib.error
from unittest.mock import MagicMock

import pytest

PATH = pathlib.Path(__file__).parents[1] / "integrations/iped/VoiceGuardTask.py"


def _item(path):
    item = MagicMock()
    item.isDir.return_value = False
    item.getLength.return_value = 5
    item.getMediaType.return_value = None
    item.getExt.return_value = "wav"
    item.getTempFile.return_value.getAbsolutePath.return_value = str(path)
    return item


def _case():
    """IPED's store that all workers share."""
    store, case = {}, MagicMock()
    case.getCaseObject.side_effect = store.get
    case.putCaseObject.side_effect = store.__setitem__
    return case


@pytest.fixture
def plugin(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("VoiceGuardTask", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.caseData, module.WAIT_S = _case(), 0
    (tmp_path / "x.wav").write_bytes(b"sound")
    module.calls = []

    def serve(*answers):
        answers = list(answers)

        def urlopen(request, timeout):
            module.calls.append(request.full_url.rsplit("/", 1)[1])
            answer = answers.pop(0)
            if isinstance(answer, int):
                raise urllib.error.HTTPError(request.full_url, answer, "", {}, None)
            return io.BytesIO(json.dumps(answer).encode())

        monkeypatch.setattr(module.urllib.request, "urlopen", urlopen)

    def check():
        task = module.VoiceGuardTask()
        task.init(None)
        item = _item(tmp_path / "x.wav")
        task.process(item)
        categories = [c.args[0] for c in item.addCategory.call_args_list]
        return categories, dict(c.args for c in item.setExtraAttribute.call_args_list)

    module.serve, module.check = serve, check
    return module


LOGIN, FAKE = {"access_token": "t"}, {"label": "fake", "confidence": 0.9, "model": "m"}


def test_waits_for_a_busy_server(plugin):
    plugin.serve(429, LOGIN, 429, 429, FAKE)
    assert plugin.check()[0] == ["Deepfake Audio (VoiceGuard)"]


def test_workers_share_one_login(plugin):
    plugin.serve(LOGIN, FAKE, FAKE)
    plugin.check()
    plugin.check()
    assert plugin.calls == ["token", "detect", "detect"]


def test_logs_in_again_when_the_login_expired(plugin):
    plugin.serve(LOGIN, 401, {"access_token": "new"}, FAKE)
    assert plugin.check()[1]["voiceguard:deepfake"] == "fake"


def test_a_file_that_was_not_checked_says_so(plugin):
    plugin.serve(LOGIN, 500)
    categories, extra = plugin.check()
    assert categories == ["Not Checked (VoiceGuard)"]
    assert "voiceguard:deepfake" not in extra
