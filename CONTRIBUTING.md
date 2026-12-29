# Contributing

Thank you for your interest in the Neurochemical Personality Simulation.

This project is maintained by Super Sfera LLC and licensed under CC BY-NC-ND 4.0.

## Issues

Bug reports, questions and ideas are welcome through [GitHub Issues](https://github.com/supersfera-online/neurochemical-personality-sim/issues). Please use the issue templates when you open one, and include enough detail for the report to be reproduced.

## Code changes

Code changes are made only by the maintainer. Pull requests may be reviewed, but they are not guaranteed to be merged. If you plan a larger change, please open an issue first to discuss it.

## Build notes

- Language and libraries: Rust with `tch` (LibTorch bindings).
- GPU target: AMD ROCm. Please do not add CUDA-only code.
- Build with `cargo build --release`.
- Check lints with `cargo clippy`, and make sure the number of warnings does not increase.
