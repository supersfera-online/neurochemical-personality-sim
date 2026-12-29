# Accessibility

## Commitment

We aim to keep the documentation and outputs of the Neurochemical Personality Simulation usable for everyone, including people with dyslexia, low vision and color vision deficiency. We aim to write documentation in plain language and publish it as Markdown that works with screen readers.

## Supported environments

- The project is a research simulation written in Rust using `tch` (LibTorch bindings). It runs from the command line on Linux with an AMD GPU and ROCm.
- The simulation writes its output as text logs.
- Optional plots can be created with a Python script that uses matplotlib.

## Known limitations

- The simulation has no graphical user interface. Using it requires working in the command line.
- Plots use color, for example red and orange for danger zones. They may be hard to read for people with color vision deficiency.
- Some figures may not have text alternatives for people who cannot see them.
- The documentation contains technical vocabulary, which may be difficult for some readers.

## Reporting barriers

If you encounter an accessibility barrier, please open a [GitHub Issue](https://github.com/supersfera-online/neurochemical-personality-sim/issues). Add the label or the word "accessibility" to the issue title.

Please describe:

- The barrier and what you were trying to do.
- Your environment, such as your operating system and the terminal, browser or other application you used.
- Any assistive technology you used, if applicable.

This project is maintained by Super Sfera LLC. We will review accessibility reports on a best effort basis and cannot guarantee a specific response time.

Copyright (c) 2026 Super Sfera LLC.
