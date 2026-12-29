# HifzGuide

Published models, Quran data and build tools for the HifzGuide iOS app, which follows a Quran recitation and marks mistakes as you recite.

Website: <https://hifzguide.sspods.com>

## Releases

Built files are published as [GitHub Releases](https://github.com/sysofwan/HifzGuide/releases):

| File | What it is |
|---|---|
| `models.zip` | The speech model for iOS (CoreML, 6-bit) |
| `quran.db` | Quran text, phonemes, word mappings and page layout ([schema](quran-database.md)) |
| `fonts.zip` | 604 mushaf page fonts and the decorative fonts |
| `mel_filters.bin`, `window.bin` | The model's audio front end |
| `manifest.json` | Version and SHA-256 checksums |

## Models

| Model | Where | Licence |
|---|---|---|
| Six-part conversion of Muaalem | Releases v1.0.0 to v1.0.4 | See the [Muaalem model](https://huggingface.co/obadx/muaalem-model-v3_2) |
| h448, a small model distilled from Muaalem | Release v1.0.5; weights on [Hugging Face](https://huggingface.co/sysofwan/hifzguide-muaalem-mini) | AGPL-3.0; see the model card and its notice |
| Round 3, an updated h448 | [Release v1.0.7](https://github.com/sysofwan/HifzGuide/releases/tag/v1.0.7) | NPL-1.3; see `models_LICENSE.txt` in that release |
| C95, round 2 and round 3 weights | [hifzguide-quranlab-comparison](https://github.com/sysofwan/hifzguide-quranlab-comparison/releases) | NPL-1.3 |

There is no v1.0.6.

## Tools

- [`tools/`](tools/README.md) builds `quran.db` and converts the Muaalem model to CoreML.
- [`data/`](data) holds the source data for `quran.db`.
- [quran-database.md](quran-database.md) describes the database.
- [ml-model-transformation.md](ml-model-transformation.md) explains how the model was made to run on the Apple Neural Engine.

## Acknowledgements

- **[Muaalem](https://huggingface.co/obadx/muaalem-model-v3_2)** by [obadx](https://huggingface.co/obadx): the Arabic phoneme recognition model, fine-tuned from Meta's [Wav2Vec2-BERT](https://huggingface.co/facebook/w2v-bert-2.0).
- **[Tadabur](https://huggingface.co/datasets/FaisaI/tadabur)** (CC BY-NC 4.0; Alherran, 2026, arXiv:2604.18932): training audio for the h448 models.
- **[Quranic Universal Library](https://qul.tarteel.ai/)** by [Tarteel AI](https://tarteel.ai/): page fonts, glyph mappings, mushaf layout and Quran text.

## Licence

The code is licensed under the [GNU Affero General Public License v3.0](LICENSE). Models and data keep the licences named above and in their releases.
