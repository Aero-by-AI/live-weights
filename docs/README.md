**English** · [中文](../i18n/zh/docs/README.md) · [हिन्दी](../i18n/hi/docs/README.md) · [Español](../i18n/es/docs/README.md) · [العربية](../i18n/ar/docs/README.md) · [Hrvatski](../i18n/hr/docs/README.md) · [Български](../i18n/bg/docs/README.md) · [Italiano](../i18n/it/docs/README.md) · [Deutsch](../i18n/de/docs/README.md)

# Documentation

Start here if you want to use, script or change live-weights. For what the project is, see the [main README](../README.md).

| Guide | Read it to |
|---|---|
| [Getting started](getting-started.md) | Install it, open the panel, make a first edit and undo it |
| [The tabs](tabs.md) | Know what each tab does, step by step, and what it leaves switched on |
| [How it works](internals.md) | Understand how a running model is found, edited and put back |
| [HTTP API, command line and MCP](api.md) | Drive it from a script or connect an agent |
| [Troubleshooting](troubleshooting.md) | Look up an error message |
| [Changing the code](development.md) | Add a tab, run the tests |
| [What each file does](files.md) | Find your way around the repository |

About one tool:

- [Partial load](partial-load.md)
- [The 16 rules of the minimal edit](minimal-edit-rules.md)
- [Layer breakpoints for Gufo](../engine/gufo-debugger/README.md) and [their protocol](../engine/gufo-debugger/PROTOCOL.md)
- [Attention capture, heads off and state push for Gufo](../engine/gufo-capture/README.md)
- [Moving layers and recording expert use](../engine/gufo-residency/README.md)
- [Layer spy](../engine/layer-spy/README.md)
- [Example: swapping an answer](../examples/answer-swap/README.md)
- [Example: the model picks an edit to its own weights](../examples/self-edit/README.md)

## Words used here

| Word | Meaning |
|---|---|
| Tensor | One named block of weights, such as `blk.20.ffn_down_shexp.weight`. `blk.20` is layer 20 |
| Row, column, block | Position inside a tensor. In expert tensors, each block is one expert |
| Expert | One of the small networks of a layer in a mixture-of-experts model. A router picks a few for each word |
| Direction | A list of numbers, one per dimension of the model's state. Removing it means the layer stops writing along it |
| Strength | How far an edit goes along a direction. 0 is no change, 1 is ablation, 2 is reflection |
| Ablation | Removing a direction from what a layer writes. At strength 2 the direction is inverted instead: reflection |
| Amplification | The opposite: the layer writes more along the direction |
| Random control | The same edit with a random direction or random numbers. An effect that the control also has is not an effect |
| Restore | Copy the original bytes back from the GGUF file |
