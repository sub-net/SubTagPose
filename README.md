# SubTagPose

Pure-Rust `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]` by default) fiducial tag detector (`tag36h11`), deterministic planar pose solver (`PnP-ProCay78`), multi-tag Huber `SE(3)` / `SE(2)` alignment library, and `TGP1` binary wire codec.

## Crates

- `crates/sub-tagpose-core`: `#![no_std]` + `alloc` detector, `PnP-ProCay78` solver, Lie-group kinetic particle flow hook, Huber IRLS alignment, Split Covariance Intersection Filter (`SplitCifState`), and `TGP1` codec.
- `crates/sub-tagpose-cli`: `sub-tagpose` binary (`detect`, `pose`, `align`, `verify`, `bench`, `bench --json`). Real-image pose export needs `--fx --fy --cx --cy`.
- `crates/sub-tagpose-ffi`: panic-safe C99 FFI (`libsub_tagpose.so.0`, `include/sub_tagpose.h`, `sub-tagpose.pc`).
- `crates/sub-tagpose-wasm`: WebAssembly (`wasm-bindgen`) bindings for `wasm32-unknown-unknown`.

## Build and Test

```bash
cargo test --locked --workspace --all-features
cargo check --locked --no-default-features -p sub-tagpose-core
cargo check --locked --no-default-features -p sub-tagpose-core --target x86_64-unknown-none
cargo check --locked -p sub-tagpose-wasm --target wasm32-unknown-unknown
```

## License

Source-available under `MITNC-1.1` (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`). See `LICENSE` and `THIRD_PARTY_NOTICES.md`.
