# Accessibility

## Commitment

We aim to keep the documentation and outputs of the Neurochemical Personality Simulation usable for everyone, including people with dyslexia, low vision and color vision deficiency. We aim to write documentation in plain language and publish it as Markdown that works with screen readers.

## Supported environments

- The project is a research simulation written in Rust using `tch` (LibTorch bindings). It runs from the command line on Linux with an AMD GPU and ROCm.
- The simulation writes its output as text logs.
- Optional plots can be created with a Python script that uses matplotlib.

## Accessibility features

- The simulation runs as a command-line program and writes plain text logs, which work well with screen readers and terminal tools.
- Plots use a colorblind-safe palette (Okabe-Ito) plus distinct shapes, line styles and outlines, so information never depends on color alone.
- If any figure lacks a text description, open an issue and one will be added.

## Reporting barriers

If you encounter an accessibility barrier, please open a [GitHub Issue](https://github.com/supersfera-online/neurochemical-personality-sim/issues). Add the label or the word "accessibility" to the issue title.

Please describe:

- The barrier and what you were trying to do.
- Your environment, such as your operating system and the terminal, browser or other application you used.
- Any assistive technology you used, if applicable.

This project is maintained by Super Sfera LLC. We will review accessibility reports on a best effort basis and cannot guarantee a specific response time.

Copyright (c) 2026 Super Sfera LLC.
