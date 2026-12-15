"""The siglip_multi encoder plugin requests a multilingual checkpoint, offline (issue #8)."""
import sys
import types

import pytest

from vidsearch.encoders.siglip_multi import SigLIPMultilingualEncoder
from vidsearch.registry import ENCODERS, get


class _FakeModel:
    def __init__(self):
        self.device = None

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self


class _FakeOpenClip(types.ModuleType):
    def __init__(self):
        super().__init__("open_clip")
        self.calls = []

    def create_model_and_transforms(self, model, pretrained=None, cache_dir=None):
        self.calls.append((model, pretrained))
        return _FakeModel(), None, object()

    def get_tokenizer(self, model):
        return lambda texts: texts


class _FakeTorch(types.ModuleType):
    def __init__(self):
        super().__init__("torch")
        self.cuda = types.SimpleNamespace(is_available=lambda: False)


@pytest.fixture
def fake_open_clip(monkeypatch):
    oc = _FakeOpenClip()
    monkeypatch.setitem(sys.modules, "open_clip", oc)
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch())
    return oc


def test_siglip_multi_is_registered():
    assert "siglip_multi" in ENCODERS


def test_siglip_multi_defaults_match_open_clip_table(fake_open_clip):
    """Exact names from open_clip's pretrained table: Google's multilingual SigLIP i18n."""
    enc = SigLIPMultilingualEncoder()
    assert fake_open_clip.calls == [("ViT-B-16-SigLIP-i18n-256", "webli")]
    assert enc.device == "cpu"


def test_registry_construction_uses_defaults(fake_open_clip):
    get(ENCODERS, "siglip_multi")
    assert fake_open_clip.calls == [("ViT-B-16-SigLIP-i18n-256", "webli")]


def test_nllb_family_reachable_via_overrides(fake_open_clip):
    """LAION's NLLB-CLIP (200+ languages) through the same plugin, per the module docstring."""
    SigLIPMultilingualEncoder(model="nllb-clip-base-siglip", pretrained="mrl")
    assert fake_open_clip.calls == [("nllb-clip-base-siglip", "mrl")]


def test_bangla_query_reaches_the_tokenizer(fake_open_clip):
    """A Bangla query string flows into the tokenizer untouched (no transliteration layer)."""
    tok = SigLIPMultilingualEncoder().tokenizer
    assert tok(["গাড়িটি কোথায়?"]) == ["গাড়িটি কোথায়?"]
