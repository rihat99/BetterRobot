# lie/ traps

Each module opens with its conventions; the layouts other repositories read are in
`docs/contracts/coupling-standard.md` (quaternions `[qx, qy, qz, qw]`, scalar last; tangents linear first).

- A small-angle branch needs a safe input in the full formula too: `torch.where` back-propagates through both
  branches, and an infinite derivative times a zero weight is nan.
  ```python
  # Right (so3.exp_raw): the full branch sees theta² = 1 inside the Taylor region.
  theta = torch.where(use_taylor, torch.ones_like(theta2), theta2).sqrt()
  # Wrong: the gradient of exp at w = 0 is nan.
  theta = theta2.sqrt()
  ```
  The cutoffs depend on the dtype: `so3.exp`'s on `theta²` (`_taylor_theta2`), `so3.log`'s on `tan²(theta / 2)`,
  free of the quaternion's norm and set where the series' dropped term in the second derivative meets the closed
  form's rounding (`_LOG_SERIES_FP32`, `_LOG_SERIES_FP64`); the Jacobian coefficients of `tangents.py` switch at
  `theta² = 0.5` in float32 and 0.04 in float64 (`_series_theta2`), because their closed forms cancel below
  `theta = 0.2`, in float32 up to about 0.7; the four-term SE3 coupling series bound the float32 cutoff. fp64
  `gradcheck` and `gradgradcheck` at and near identity guard the public exp, log and right Jacobians
  (`tests/lie/test_torch_backend_gradcheck.py`).
- Keep `theta²` as `(..., 1)` (`keepdim=True`): under `torch.func.jacfwd` the 0-dim `theta²` of an unbatched float32
  input gets a float64 tangent, which turns the result float64 or makes a matmul raise.
- Every public function checks its tensor inputs with `checks.py` (the library's one validator) and, when an
  in-library caller needs it, calls an unchecked `<name>_raw` twin. `kinematics`, `dynamics`, `spatial`, `model`
  and `io` call the `_raw` twins on inputs their own boundary checked. A new public function goes in the module's
  `__all__` and in `tests/lie/test_boundary.py`.
- `lie` and `spatial` are held at 100 % line and branch coverage by `tests/lie` and `tests/spatial` (the release
  tier's coverage step): a new branch comes with the test that reaches it.
