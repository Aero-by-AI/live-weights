**English** · [中文](../i18n/zh/docs/THANKS.md) · [हिन्दी](../i18n/hi/docs/THANKS.md) · [Español](../i18n/es/docs/THANKS.md) · [العربية](../i18n/ar/docs/THANKS.md) · [Hrvatski](../i18n/hr/docs/THANKS.md) · [Български](../i18n/bg/docs/THANKS.md) · [Italiano](../i18n/it/docs/THANKS.md) · [Deutsch](../i18n/de/docs/THANKS.md)

# Thanks to

live-weights is made by [Josué Iñaki Pico (Aero-by-AI)](https://github.com/Aero-by-AI). It stands on work by other people, and this page is for them.

## Research

- **Andy Arditi, Oscar Obeso, Aaquib Syed, Daniel Paleka, Nina Panickssery, Wes Gurnee and Neel Nanda,** for [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717). Removing a direction from the weights is the edit that Pulse and Outlier scan are built around.
- **Pratyusha Sharma, Jordan T. Ash and Dipendra Misra,** for [LASER](https://arxiv.org/abs/2312.13558), the idea behind the tool that reduces the rank of a matrix.

## Projects

- **[Gufo](https://github.com/gufo-org/gufo),** the engine that runs the model while we edit it.
- **[llama.cpp and ggml](https://github.com/ggml-org/llama.cpp),** for the GGUF format, the quantizer and `llama-server`, the other engine the editor works with.
- **[Calmer](https://huggingface.co/Xananthium/Calmer-Qwen3.8-Flash-Next), by Xananthium,** for the edit that makes a model think less. It is the first preset.
- **[weights-lab](https://github.com/oumi-ai/weights-lab), by Oumi,** for the loop of proposer, judge and held-out questions used in Validation.
- **[Heretic](https://github.com/p-e-w/heretic), by Philipp Emanuel Weidmann,** for the tool we run on a loaded model to look for regions such as emotions. That experiment is not in this repository yet.
- **The Qwen team,** for the open models everything here was tested on.

## People

- **Everyone who reads the results and pushes back.** Stronger controls, KL and other phrasings of the same question are tests that came from comments.

The editing methods in our numpy library have [their own credits](https://github.com/Aero-by-AI/weight-edits#credits).

Did we use your work and forget you? Open an [issue](https://github.com/Aero-by-AI/live-weights/issues) and we will fix it.
