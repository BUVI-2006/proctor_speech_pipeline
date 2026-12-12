# Vendored EfficientAT subset

Source: https://github.com/fschmid56/EfficientAT (main branch, retrieved 2026-11-26)
License: MIT (see `LICENSE`)

Only the files required for `dymn10_as` inference and its log-mel preprocessing are
vendored:

- `models/preprocess.py`
- `models/dymn/model.py`
- `models/dymn/dy_block.py`
- `models/dymn/utils.py`
- `models/mn/block_types.py`
- `models/mn/utils.py`

Empty `__init__.py` files were added so the checkout can be imported as the `models`
package when `third_party/EfficientAT` is placed at the front of `sys.path`.
No model code logic was modified. Pretrained weights are downloaded at runtime from
the official GitHub release by upstream `load_state_dict_from_url`.
