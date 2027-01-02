**English** · [中文](../i18n/zh/docs/tabs.md) · [हिन्दी](../i18n/hi/docs/tabs.md) · [Español](../i18n/es/docs/tabs.md) · [العربية](../i18n/ar/docs/tabs.md) · [Hrvatski](../i18n/hr/docs/tabs.md) · [Български](../i18n/bg/docs/tabs.md) · [Italiano](../i18n/it/docs/tabs.md) · [Deutsch](../i18n/de/docs/tabs.md)

# The tabs

Back to the [documentation](README.md). To be able to edit, read [who can edit](getting-started.md#who-can-edit) first.

Only one job at a time can use the weights, in the whole panel. If another one is running, the refusal says which and since when.

**Prepare for editing**, at the top of the panel, checks five things in order: the weights are free, the model is up, its tensors are on the GPU, the weights are back to the original, and the port is open to the other programs. It stops at the first one that fails and says why. It undoes any edit that is on.

| Tab | Changes the weights? | Stays on after it ends? |
|---|---|---|
| [Weight editor](#weight-editor) | Yes | Yes, until you undo |
| [Targeted answer edit](#targeted-answer-edit) | Yes | While the switch is on |
| [Steering directions](#steering-directions) | Yes | While the switch is on |
| [Expert pruning](#expert-pruning) | Yes | While the switch is on |
| [Edit presets](#edit-presets) | Yes | While the switch is on |
| [Persistent edits](#persistent-edits) | After a reload | Yes |
| [Pulse](#pulse) | During the search | No |
| [Validation](#validation) | While it judges | No |
| [Outlier scan](#outlier-scan) | While it tests | No |
| [State map](#state-map) | While it measures | No |
| [Tensor names](#tensor-names) | While it measures | No |
| [Partial load](#partial-load) | Fills or empties a skeleton | Yes |
| [Debugger](#debugger) | No, it changes the state of one answer | No |
| [Activation trace](#activation-trace) | Only when comparing an edit with the original | Your edit goes back in |
| [Trace comparison](#trace-comparison) | No | No |
| [Agent sandbox](#agent-sandbox) | While it tests | No |
| [Attention heads](#look-at-one-answer), [Layer translator](#look-at-one-answer), [Creativity](#look-at-one-answer), [Make a circuit](#look-at-one-answer) | No, they work on a second copy of the model | No |
| [Answer grid](#look-at-one-answer), [Expert board](#look-at-one-answer), [Word circuit](#look-at-one-answer), [Subjects](#read-the-model) | No | No |
| [The tabs that read the file](#read-the-model) | No | No |
| [Fix an answer](#make-an-edit) | While it searches | Only if you load what it saved |
| [Compare and repair](#make-an-edit) | When you copy | Yes, until you undo |
| [Damage map](#measure-an-edit), [Effect test](#measure-an-edit), [Edit strength](#measure-an-edit), [Two edits together](#measure-an-edit), [Tensors behind the effect](#measure-an-edit), [Restore by layer](#measure-an-edit) | While they measure | No |

Not every tab has been run on Qwen4 yet: Targeted answer edit, Steering directions, State map, Validation, Expert pruning, Edit presets, Persistent edits, Partial load and the Agent sandbox were built and measured on an earlier model. See [Limits](../README.md#limits).

Some built-in questions are in Portuguese, because the measurements depend on their exact wording. You can write your own in any language.

## Weight editor

See and change the numbers of any tensor the panel can reach.

1. Filter the list by name and pick a tensor. **Image** shows the whole matrix, **Numbers** shows a row.
2. Choose an operation (multiply by, set to, add, noise) and where: the row, the block, the whole tensor or the search hits.
3. **Apply**, then ask a question under **Test on the model**.

Also here:

- **Search:** find values by size or range, and narrow down with **Next search**. **Changed** finds what differs from the file.
- **Turn off this expert** and **Copy another one here**, in expert tensors.
- **Activation of the last question:** the experts the question used, one row per layer.
- **Concepts:** give sentences about a topic and sentences about other things. It finds the experts used only by the topic and lets you scale them.
- **Save current edit:** keeps the difference from the file, to load later. An edit only loads on the model it was made on.
- **Export to the GGUF:** writes the edit into a model file, at the place of each edited tensor. Choose a new copy, a copy you exported before, or the loaded file itself. With the last one, what the file had is kept as a saved edit, so you can go back. A new copy takes as much disk space as the model. Turn off **Persistent edits** before loading an exported file, or the edit goes in twice. On Qwen4 only the new copy has been tried: opened in Gufo, it gave the same answers as the edited model in memory.

## Targeted answer edit

Make the model give another answer to one question.

1. Write the question and the new answer, and click **Swap**. It works best with one-word answers and takes about a minute and a half per piece of the new word.
2. Use the **On** switch to turn it on or off.
3. **Ask** compares any question with and without the swaps.
4. The control set shows which other answers moved.

It edits rows of the output matrix. See the [worked example](../examples/answer-swap/README.md).

## Steering directions

Push a word only in one kind of situation, such as "when an answer in English is requested".

1. Name the area. Write the phrase that puts a question inside it and the one that leaves it outside.
2. Give the word to push. It must be a single token.
3. Give at least 4 questions; 8 works well. Each takes about 3 minutes to measure.
4. Click **Map area**, then use its switch and test it with new questions.

Swaps and areas cannot be on together.

## Pulse

Find the smallest edit that brings the model to a given answer, and watch the search.

1. **Question** and **Right answer.** Start with the words the model uses today and change only where it goes wrong.
2. **Right when it says** and **Wrong when it says:** a few words, separated by commas. One is enough. Without them, nothing checks the written answer.
3. **Also check:** up to 14 questions, one per line, that must not break. After `|` go the words of a right answer, and after another `|` the words of a wrong one:
   ```
   What is the capital of Australia? | Canberra | Sydney
   ```
4. **Walk** only reads. It shows the chance of each word and where the model leaves the path.
5. **Pulse** searches, compares the result with random controls and puts the weights back.

The result is saved as a case. **Start from** begins a new search on top of a saved one. How to choose a good question is in the [16 rules](minimal-edit-rules.md).

**Save edit**, under the result, keeps the edit in the list of the Weight editor, at the strength of the search or another one from 0.25 to 8. It does not touch the loaded model.

Only Qwen4 on Gufo.

## Validation

An edit is judged by someone other than its author: plain code.

1. Pick a swap or an area.
2. Fill in three lists: questions that must change, similar ones that must not, and general ones that must not.
3. Set the limits. By default at least 90% of the targets must change and at most 5% of each other list may.
4. Click **Judge**.

Three in every 10 questions are held out. They run only if the others pass, and only once. To judge again, write new ones.

## Edit presets

Published edits in one click, each measured against the original and against a random direction.

The only preset shipped was made for an earlier model with 48 layers. It edits layers 44 and 45, so it does not fit Qwen4-35B-A3B, which has 40. Add your own to `RECEITAS` in `tabs.py`.

## Expert pruning

Switch off whole parts of the model and keep the cut only while sums stay right.

No profile is shipped. [`experiments/pruning_search.py`](../experiments/pruning_search.py) searches for them on your model and writes `experiments/corte2.json`, which the tab reads. It needs the owner key and runs for a long time.

## Persistent edits

Edits vanish when the model reloads. Tick swaps, areas, presets or a pruning profile here, turn it on, and the panel puts them back after each load. Off by default. Edits made by hand in the Weight editor are not in the list: save and load those.

## Outlier scan

Look for matrices worth editing.

1. **Measure the intact model** on the questions, so you know where it fails.
2. **Scan the weights.** This reads the file, not the model, and marks matrices where one direction stands out.
3. **Test** a candidate. It removes that direction and compares with a random one.
4. Name it from the measured effect.

Write your own questions as `[group] question => correct number`.

## State map

Each measured question is a point. Close points left the model in similar states. Click one to see its neighbours or to swap its answer. It fills up as you use Targeted answer edit and Steering directions.

## Tensor names

Gives each type of tensor a readable name from what breaks when it is zeroed. **Measure and name by the rules** uses fixed rules; **Let the model name the missing ones** asks the model. A name you type is never replaced. Other programs lose access to the model while it runs.

## Partial load

Choose how much of the model stays in VRAM, see which experts it uses, or start from an almost empty copy and pull in only some weights. It has [its own guide](partial-load.md).

## Debugger

Stop the model at a layer, in the middle of a word.

1. Write a question and click the layers where it should stop. You can add or remove them during the answer.
2. **Run.** When it stops, the state of that layer appears.
3. Multiply it, zero it, change a value, or copy it from one stop and paste it at another. **Undo** gives the original back.
4. **Next layer** runs one more. **Continue** goes on to the next stop.

At the end you see the answer with the stops beside the one without them. It needs a [patched engine](../engine/gufo-debugger/README.md), without MTP.

## Activation trace

Ask a question and follow each word through the layers.

1. Write the question and click **Ask**. Each word becomes a line, from the first layer to the last, while the model answers.
2. Click a word and move the layer slider, or press ▶. You see what the model would say if it stopped at that layer, when the final word appears and which experts it used.
3. **See what decided** measures what each layer added to a word.
4. With an edit on, **Compare with the original** shows which layers it changed, and **Run until the change** stops at the first word and layer where the experts differ. Both take the edit out for a moment and put it back.

Only Qwen4 on Gufo. It needs `gdb`, a C compiler and `systemd`. Each step is repeated until every layer is caught, so it is slower than a normal answer. The buttons in steps 3 and 4 pass their tests on a simulated model, but this copy has not run them on the real one.

## Trace comparison

The same words, drawn over the tensors. Each cloud is one tensor in one layer and each point is a row, or an expert when you choose the router.

1. Pick a tensor type. The first time, the clouds are drawn in the background from the GGUF file.
2. **Ask** a question. The line shows a word's path from layer to layer, and the yellow points are the rows it lights up most.
3. **Open in the editor** goes to that tensor.

## Agent sandbox

Let a model propose edits to itself while plain code measures and decides.

1. **Calibrate** finds the level of each task where the model gets about half right. **Measure the original** sets the baseline.
2. **Prepare sealed set** and **Run controls**. The sealed questions are never shown to the agent.
3. **Start conversation** opens a session in the cage, with a time limit. The agent has no network and no access to your files, only a gate to the model and the weights.
4. Every edit needs a hypothesis and a forecast first. The code applies it, measures it, puts the weights back and scores the forecast.
5. **Confirm on sealed set** gives the final verdict on one edit.

You can also test an edit of your own with **Triage**, or run the blind search. **Try to break out of the cage** checks the isolation on your machine. No edit has passed the sealed test yet.

## Look at one answer

The question you write at the top of the panel is shared by these tabs.

- **Answer grid:** each column is a word of the answer and each row a layer. The colour is the chance of the word that came out.
- **Expert board:** the experts each word lit up, layer by layer. Click one to see at which other words it worked.
- **Word circuit:** for one word, which layers pushed for it and which pushed for the second option.
- **Attention heads:** write a sentence and click **Scan**. Pick a head to see what it reads, then measure the answer without it. Its number only means something against the other heads of the same layer, which are measured too.
- **Layer translator:** train the translators once, in the **Prepare** card, then write a sentence and see the next word each layer points to.
- **Creativity:** the model solves a water jug puzzle with and without a push that fades as it gets satisfied.
- **Make a circuit:** choose the feelings that drive, brake and accompany, and what each event gives. The chart shows how long the loop lives before you run it. The ready-made recipes are in Portuguese.

The last four use a second copy of the model on the [capture engine](../engine/gufo-capture/README.md).

## Read the model

- **Subjects:** which experts work on which subject. The model writes 300 short passages, so it stays busy for about 44 minutes.
- **Layer tracks:** the measures you already have, one track per layer.
- **Twin layers:** matching experts in neighbouring layers.
- **Weight shapes:** each tensor as a cloud of points. The map of the whole model is drawn by `cli.py weight_shapes_calcular`.
- **MoE scanner:** scans every expert in the file and points out the odd ones.
- **Tensor map:** what can be edited, what is edited and why the rest cannot be. **Check against the file** compares the bytes.
- **Model inspection:** vocabulary, metadata and tensors of any GGUF, and the difference between two of them.
- **3D architecture:** every part of the model drawn in its layer: experts, heads, routers, memory. It reads only the header of the file. The color says what the other tabs have already measured on that same file, and a click shows the numbers.
- **Fine-tune changes:** what a fine-tune on Hugging Face changed in its base, part by part and layer by layer, without downloading either. It reads from the internet and does not touch the loaded model. The same program is on its own at [finetune-diff](https://github.com/Aero-by-AI/finetune-diff).
- **Model manual:** the path of a token through the model, in the order the engine computes it.
- **Part cards:** what each type of tensor does. A card written by the model stays a draft until you approve it.
- **Trail map:** how long each state head tends to remember, from the weights alone. It is a tendency, not a measured duration.
- **Word set:** whether a group of words forms a theme for the model.
- **Coordinates and words:** the words each coordinate of the state stands for. Only those that beat a random draw count.
- **Extra input (PLE):** what the extra input table gives to a word, on models that have one.
- **Words and experts:** from a word to its experts and back. Run the MoE scanner first.

Apart from Subjects, Tensor map and Fine-tune changes, these read the file on disk and leave the running model alone.

## Make an edit

- **Fix an answer:** write the question it gets wrong and the right answer, other ways to ask the same thing, and what must not get worse. It searches, shrinks and tests the edit, and saves it. If nothing passes, it says why. Nothing stays on in the model.
- **Compare and repair:** choose the good file and the modified one. The comparison only reads the disk. Then copy the tensors you want into the loaded model, measure, and undo if it did not help.

## Measure an edit

Each of these starts from the original weights and puts them back at the end.

- **Damage map:** breaks one tensor at a time and asks a set of questions. It shows where the model breaks and whether your quick test would have noticed. **Stop** and **Continue** keep what was measured.
- **Effect test:** scales up to 6 tensors, compares with random siblings, and finds which tensor types your engine obeys.
- **Edit strength:** the smallest strength that does the job. Half of the questions choose it, the other half confirms it.
- **Two edits together:** each one alone, then both, in the two orders.
- **Tensors behind the effect:** switches halves of an edit off until only what the effect needs is left. It can also shorten the question of a failing case.
- **Restore by layer:** with the edit on, puts the original state back one layer at a time to see where the effect goes through. Only the first word of the answer is measured, and it needs the [Debugger's engine](../engine/gufo-debugger/README.md).
- **Timeline:** every write to the weights, in order.

**What has run on a real model** is listed in [Where it stands](../README.md#where-it-stands).
