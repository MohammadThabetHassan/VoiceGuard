"""A detector whose config.json asks for levelled pieces and two lines."""

import json
import math

import pytest
import torch

from voiceguard.api import main as api
from voiceguard.forensics.pdf_report import generate_report
from voiceguard.models import registry as reg
from voiceguard.models.registry import _piece_scoring

CFG = {"piece_s": 4, "hop_s": 2, "line_unsure": 1.0, "line_fake": 3.0}


class Stub(torch.nn.Module):
    """Answers with the scores it is given, one per piece, and remembers what it heard."""

    def __init__(self, scores, rules=None):
        super().__init__()
        self.scores, self.heard, self.vg_scoring = list(scores), [], rules

    def forward(self, x):
        self.heard += list(x)
        fake = torch.tensor([self.scores.pop(0) for _ in range(len(x))])
        return torch.stack([torch.zeros_like(fake), fake], 1)


def _prob(score):
    return 1 / (1 + math.exp(-score))


def test_config_without_pieces_keeps_the_old_scoring():
    assert _piece_scoring({"model_name": "x"}) is None


@pytest.mark.parametrize("broken", ["line_fake", "line_unsure", "hop_s"])
def test_config_with_pieces_but_missing_rules_does_not_load(broken):
    with pytest.raises(KeyError):
        _piece_scoring({k: v for k, v in CFG.items() if k != broken})


def test_lines_the_wrong_way_round_do_not_load():
    with pytest.raises(ValueError, match="line_unsure"):
        _piece_scoring({**CFG, "line_unsure": 4.0})


@pytest.mark.parametrize(
    ("score", "label"), [(3.5, "fake"), (2.0, "uncertain"), (0.5, "real"), (-4.0, "real")]
)
def test_two_lines(score, label):
    got, confidence = api._verdict(_prob(score), Stub([], CFG))
    assert got == label
    assert confidence == 0.5 if label == "uncertain" else 0.5 <= confidence <= 1


def test_one_line_model_never_says_uncertain():
    assert api._verdict(0.51, Stub([])) == ("fake", 0.51)
    assert api._verdict(0.49, Stub([]))[0] == "real"


def test_pieces_cover_the_whole_recording_at_one_level():
    wav = 0.01 * torch.randn(1, int(9.3 * 16000)) + 0.2  # quiet, and off centre
    model = Stub([1.0, 2.0, 3.0, 6.0], CFG)
    prob = api._ssl_fake_prob(model, wav, "xls_r_aasist")
    assert prob == pytest.approx(_prob(3.0), abs=1e-6)  # the mean of the four pieces
    assert [len(p) for p in model.heard] == [64000] * 4  # 0, 2, 4 s and the last 4 s
    for p in model.heard:
        assert float(p.mean()) == pytest.approx(0, abs=1e-4)
        assert float(p.std()) == pytest.approx(1, abs=1e-2)
    tail = wav[0, -64000:]
    assert torch.allclose(model.heard[-1], (tail - tail.mean()) / tail.std(), atol=1e-3)


def test_explanation_points_at_the_ai_part():
    wav = torch.randn(1, 20 * 16000)  # pieces start at 0, 2, 4 ... 16 s
    e = api._explain_pieces(Stub([-5, -5, -5, 9, 9, -5, -5, -5, -5], CFG), wav)
    assert (e.method, len(e.attribution_frames)) == ("pieces", 2000)
    assert [(s.start_s, s.end_s) for s in e.top_segments] == [(8.0, 10.0)]
    assert max(e.attribution_frames[:600]) == 0  # the real part before it


def test_explanation_of_a_real_recording_is_empty():
    e = api._explain_pieces(Stub([-2.0, 0.5, -1.0], CFG), torch.randn(1, 8 * 16000))
    assert e.top_segments == []
    assert set(e.attribution_frames) == {0.0}


def test_short_recording_is_explained_to_its_end():
    e = api._explain_pieces(Stub([6.0], CFG), torch.randn(1, 20000))
    assert (len(e.attribution_frames), e.top_segments[0].end_s) == (125, 1.25)


def test_short_recording_is_padded_once():
    model = Stub([2.0], CFG)
    api._ssl_fake_prob(model, torch.randn(1, 20000), "xls_r_aasist")
    assert len(model.heard) == 1
    assert len(model.heard[0]) == 64000


def test_report_gives_no_verdict_when_unsure(tmp_path):
    out = tmp_path / "r.pdf"
    generate_report(
        audio_hash="a" * 64,
        detection_result={"label": "uncertain", "confidence": 0.5, "model": "xls_r_aasist"},
        chain_of_custody={"chain_hash": "b" * 64, "events": []},
        analyst_name="T",
        output_path=out,
    )
    assert out.stat().st_size > 1000


def _detect(monkeypatch, first, second):
    first.vg_second = second
    monkeypatch.setattr(api, "_require_detector", lambda key: first)
    return api._detect_ssl_tensor(torch.randn(1, 48000), "xls_r_aasist")[:2]


def test_fake_needs_both_detectors(monkeypatch):
    label, confidence = _detect(monkeypatch, Stub([3.5], CFG), Stub([2.0]))
    assert label == "fake"
    assert confidence == pytest.approx(_prob(3.5), abs=1e-4)
    assert _detect(monkeypatch, Stub([3.5], CFG), Stub([-2.0])) == ("uncertain", 0.5)


@pytest.mark.parametrize(("score", "label"), [(-3.0, "real"), (2.0, "uncertain")])
def test_second_detector_is_only_asked_before_an_accusation(monkeypatch, score, label):
    second = Stub([9.0])
    assert _detect(monkeypatch, Stub([score], CFG), second)[0] == label
    assert second.heard == []


class Tiny(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name, self.w = name, torch.nn.Parameter(torch.zeros(1))


def _checkpoint(folder, config):
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": {"w": torch.ones(1)}}, folder / "m.pt")
    (folder / "config.json").write_text(config)
    return folder / "m.pt"


@pytest.fixture
def load(monkeypatch):
    monkeypatch.setattr("voiceguard.models.ssl_classifier.SSLAASIST", Tiny)
    return reg._load_ssl_aasist("default")


def test_loader_brings_the_second_detector_with_its_own_settings(tmp_path, load):
    _checkpoint(tmp_path / "old", '{"model_name": "old"}')
    model = load(_checkpoint(tmp_path, '{"model_name": "new", "second_opinion": "old/m.pt"}'))
    assert (model.name, model.vg_second.name) == ("new", "old")
    assert model.vg_second.vg_scoring is None


@pytest.mark.parametrize(
    "config", ['{"second_opinion": "missing/m.pt"}', '{"second_opinion": "m.pt"}', "{not json"]
)
def test_loader_stops_when_the_settings_cannot_be_followed(tmp_path, load, config):
    path = _checkpoint(tmp_path, config)
    with pytest.raises((OSError, ValueError)):
        load(path)


SMALL = {
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "intermediate_size": 64,
    "feature_projection_input_dim": 160,
}


def test_loader_builds_the_w2v_bert_detector(tmp_path):
    from voiceguard.models.w2v_bert import W2VBertDetector

    made = W2VBertDetector(SMALL).eval()
    torch.save({"model_state": made.half().state_dict()}, tmp_path / "m.pt")
    config = {"arch": "w2v-bert", "backbone": SMALL, **CFG}
    (tmp_path / "config.json").write_text(json.dumps(config))
    model = reg._load_ssl_aasist("default")(tmp_path / "m.pt")
    assert isinstance(model, W2VBertDetector)
    assert model.vg_scoring["line_fake"] == 3.0
    assert 0 <= api._ssl_fake_prob(model, torch.randn(1, 100000), "xls_r_aasist") <= 1


def test_w2v_bert_input_matches_the_original_extractor():
    from transformers import SeamlessM4TFeatureExtractor

    from voiceguard.models.w2v_bert import MelInput

    x = torch.randn(1, 64000)
    ref = SeamlessM4TFeatureExtractor(
        feature_size=80, num_mel_bins=80, sampling_rate=16000, stride=2, padding_value=1
    )(x[0].numpy(), sampling_rate=16000, return_tensors="pt")["input_features"]
    got, keep = MelInput()(x)
    assert keep.all()
    assert torch.allclose(got, ref, atol=1e-2)


def test_padding_behind_a_short_piece_is_not_heard():
    from voiceguard.models.w2v_bert import MelInput

    x = torch.cat([torch.randn(1, 32000), torch.full((1, 32000), 0.3)], 1)
    _, keep = MelInput()(x)
    assert 95 <= int(keep.sum()) <= 101


def test_new_detector_is_the_default_and_v9c_the_fallback(monkeypatch):
    monkeypatch.setitem(api.registry._cache, "xls_r_aasist", Stub([]))
    monkeypatch.setitem(api.registry._cache, "w2v_bert", None)
    assert api._best_detector() == "xls_r_aasist"
    monkeypatch.setitem(api.registry._cache, "w2v_bert", Stub([5.0], CFG))
    assert api._best_detector() == "w2v_bert"
    speech = 0.1 * torch.randn(48000).numpy()
    label, _, model = api._detect_ssl_array(speech, 16000)
    assert (label, model) == ("fake", "w2v_bert")
