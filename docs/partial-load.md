**English** · [中文](../i18n/zh/docs/partial-load.md) · [हिन्दी](../i18n/hi/docs/partial-load.md) · [Español](../i18n/es/docs/partial-load.md) · [العربية](../i18n/ar/docs/partial-load.md) · [Hrvatski](../i18n/hr/docs/partial-load.md) · [Български](../i18n/bg/docs/partial-load.md) · [Italiano](../i18n/it/docs/partial-load.md) · [Deutsch](../i18n/de/docs/partial-load.md)

# Partial load

How to use the **Partial load** tab. Back to the [README](../README.md).

The tab has three blocks. The first two need a patched engine for their main functions; the third, **Skeleton**, does not. A skeleton is a sparse GGUF.

> [!NOTE]
> The patch exists only for Gufo 0.37.0 with Qwen3.8-Flash-Next, the model this tab was built on. We have not used the tab with Qwen4 yet.

What has been run on a real engine, on one machine: the VRAM and RAM block (eight layers moved out freed 12.8 GiB of VRAM, with the same text in every measurement), recording and analysing expert use (two conversations at once included), and creating a skeleton, which came out identical to the one from an earlier standalone run where pulling every layer gave the full model's answers. Pulling and emptying through the tab have so far run only in the tests, against a fake engine.

**VRAM and RAM.** Set **Layers in VRAM** and click **Apply**: the last layers move to RAM, or back, while the model stays loaded. **Measure** generates 200 tokens with a fixed question and adds a row to a table with VRAM, free RAM, speed, and whether the text is the same as in the first row for that model. Measure works with any engine the panel can reach; moving layers needs Gufo 0.37.0 built with the patch in [`engine/gufo-residency`](../engine/gufo-residency) and started with `GUFO_RESIDENCY_DIR`. The tab finds that folder from the running process, so there is nothing to configure. `GUFO_RESIDENCY_MOVABLE` sets how many of the last layers can move. The panel does not see the weights of movable layers: the tab says how many, and the other tabs cannot read or edit them while the control is on.

If you want a **Turn on** / **Turn off** button for the memory control, create `partial_load/motor.json` with your own commands to restart the engine with and without it:

```json
{
  "ligar": ["systemctl", "restart", "my-engine-residency"],
  "desligar": ["systemctl", "restart", "my-engine"],
  "aviso": "The model reloads and stops answering for a while."
}
```

`ligar` is on, `desligar` is off and `aviso` is the text shown before you confirm. Each command is a list of arguments, runs as root without a shell, and must return once the restart is under way. The file is optional.

**Expert use.** This shows whether a few experts do most of the work in what you ask the model. Recording needs the same patched engine.

1. Click **Record**, use the model as you normally do, then **Stop**. To record only, start the engine with `GUFO_RESIDENCY_MOVABLE=0`.
2. Give the recording a name and click **Save**. It goes to `partial_load/rastros/` and is analyzed right away. **Analyze** runs it again with other cache sizes, and works without the patched engine.
3. Read the numbers by their tag:
   - **measured**: how much of the work the most used experts of each layer do, how many different experts each layer used, and the same by request. "Chosen beforehand" picks the experts on the first half of the requests and checks them on the second.
   - **estimated**: a simulation that keeps only N experts per layer in memory and reads the rest from disk. It gives misses per token, VRAM freed and read time per token. Nothing is actually moved. For the read time, fill in **Disk read per expert** or click **Measure the disk**.

**Skeleton (sparse GGUF).** A copy of the GGUF with the large quantized tensors left empty: same apparent size, very little disk. The engine loads it quickly, and every empty tensor counts as zero until you pull its weights in.

1. With the whole model running, open **Create a skeleton** and click **Find the ones the engine converts**. Some engines convert certain tensors while loading, so the raw bytes are never on the GPU and filling them in later would have no effect. Those go into the **Stay real** list and are copied in full.
2. Fill in **Real model** and **Destination folder** and click **Create skeleton**. This only reads and writes disk. Quantized tensors from 1 MB up are left empty; you can change the limit. Keep the real model where it is: pulling and restoring read from it.
3. Start your engine with its normal command, pointing at the skeleton file instead of the model. The panel does not do this for you. If more than one engine is running, pick this one in the process selector of the **Weight editor**.
4. Click **Pull everything**, or choose layers and a tensor type and click **Pull**. **Empty** does the reverse. The grid shows which parts are full. Pulling or emptying a part you had edited discards the edit, and the tab asks first.

Limits:

- Emptying a part turns off what it does. It does not free VRAM: the engine reserves the whole space when it loads.
- A tensor the engine reads from the file on demand is filled in the skeleton file itself, so it takes disk space and stays filled after a reload. Everything pulled to the GPU is empty again when the engine reloads.
- If you recreate a skeleton while an engine is using it, restart that engine before pulling.
