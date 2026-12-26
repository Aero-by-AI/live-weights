# Layer spy

Reads the state of each layer of a running model from outside, on a stock [Gufo](https://github.com/gufo-org/gufo) 0.42 with Qwen4-35B-A3B. No patch and no restart: it only reads memory. The **Pulse** tab uses it through `layer_reader.py`, and the two **Trace** tabs through `trace/leitor.py`.

1. Once per load of the model, `gdb` attaches for about a second and prints three addresses: where the engine writes the state at the end of a layer, and where the router leaves the chosen experts and their weights.
2. `layer_spy` watches those addresses through `/proc/PID/mem` while a request runs and copies the state of each layer as it goes by.
3. A layer counts only when two readings agree. If another program used the model in between, the reading is thrown away and repeated.

It is built on first use with `cc -O2`. It needs root, and the engine must still have its symbols.

## What we tested

- **Tests without a model:** `tests.py pulse` runs the whole search over a made-up model where the right layers are known, plus the drawing, the saved cases and the routes.
- **On the real Qwen4-35B-A3B:** this copy walked two short answers through the 40 layers, read only. On the same sentences, the direction it found matched the one from our own panel in every layer (cosine 1.0000), and so did the score of the word where the two answers split.
- **Not run on this copy:** the part of the Pulse that writes to the weights of the real model. The search is the same code we use in our own panel, where it runs on the real model; the text was translated and the paths changed.
