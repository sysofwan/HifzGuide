# Tools

## Quran database

```bash
pip install quran-transcript==0.5.2
python generate_quran_db.py      # reads ../data, writes quran.db
```

- `generate_quran_db.py` builds `quran.db`. Without `quran-transcript`, the phoneme tables are left empty.
  A fresh build differs from the released files in the phonemes of 9 ayahs that end in `ةً`, because it corrects their pausal form.
- `generate_phonemes.py` writes each ayah's phonemes to `../data/ayah_phonemes.json`.
- `hafs_phonetizer.py` is the shared phonetizer. It corrects the pausal form of a final `ةً`, which `quran-transcript` 0.5.2 gets wrong.
- `test_hafs_phonetizer.py` tests it: `python -m pytest test_hafs_phonetizer.py`.

## CoreML conversion (macOS)

```bash
pip install -r requirements.txt
```

- `convert_to_coreml.py` converts the Muaalem model to CoreML with a fixed input of `(1, 250, 160)`.
- `palettize_chunks.py` compresses the six model parts to 6 bits.
- `verify_coreml.py` compares the PyTorch and CoreML outputs.
- `compile_models.sh` compiles the parts and writes `models.zip`. It needs Xcode.

[ml-model-transformation.md](../ml-model-transformation.md) describes the full sequence, including splitting the model into parts.
