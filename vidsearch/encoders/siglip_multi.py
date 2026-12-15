"""Multilingual queries: Bangla, Hindi and other non-English languages against the same frames (issue #8).

The default `siglip` encoder's text tower is English-only, so a Bangla query lands near
random frames. Two multilingual families ship in open_clip and both work through the same
open_clip API this plugin already uses, so they are reachable from one registration:

- **Google's SigLIP i18n checkpoint** (default): `ViT-B-16-SigLIP-i18n-256` / `webli` - the
  same SigLIP ViT-B/16 architecture as the default encoder, with the text tower trained
  across dozens of languages.
- **LAION's NLLB-CLIP**: `nllb-clip-base-siglip` / `mrl` (or `v1`) - the text tower is built
  on Meta's NLLB embeddings and covers 200+ languages, at the cost of a different
  image-text training balance.

Pick the family with the existing flags:

    vidsearch index clips/ --encoder siglip_multi
    vidsearch index clips/ --encoder siglip_multi --model nllb-clip-base-siglip --pretrained mrl
    vidsearch search "গাড়িটি কোথায়?" --db idx

For speech/transcript content in another language, #53's translation path complements this:
`siglip_multi` matches a Bangla query to what the *frames* show, translation matches it to
what was *said*.
"""
from ..registry import register_encoder
from .siglip import SigLIPEncoder


@register_encoder("siglip_multi")
class SigLIPMultilingualEncoder(SigLIPEncoder):
    """Multilingual SigLIP (i18n-256): query in Bangla, Hindi and more, same frame index."""

    def __init__(self, model: str = "ViT-B-16-SigLIP-i18n-256", pretrained: str = "webli", device: str = None,
                 cache_dir: str = None):
        super().__init__(model=model, pretrained=pretrained, device=device, cache_dir=cache_dir)
