# gaussx-linalg

Structured linear algebra for JAX: lineax operators with structure (Kronecker, block, low-rank, sparse), the primitives that dispatch on it (`solve`, `logdet`, `cholesky`, `diag`, `trace`, `sqrt`, `inv`), solver and log-determinant strategies, preconditioners, sparse Cholesky and builders of structured matrices. It imports `gaussx-sketch` and not `gaussx-infer`.

Part of [gaussx](https://github.com/jejjohnson/gaussx); the documentation is at <https://jejjohnson.github.io/gaussx>.
