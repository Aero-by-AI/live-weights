**English** · [中文](../i18n/zh/docs/minimal-edit-rules.md) · [हिन्दी](../i18n/hi/docs/minimal-edit-rules.md) · [Español](../i18n/es/docs/minimal-edit-rules.md) · [العربية](../i18n/ar/docs/minimal-edit-rules.md) · [Hrvatski](../i18n/hr/docs/minimal-edit-rules.md) · [Български](../i18n/bg/docs/minimal-edit-rules.md) · [Italiano](../i18n/it/docs/minimal-edit-rules.md) · [Deutsch](../i18n/de/docs/minimal-edit-rules.md)

# The 16 rules of the minimal edit

Back to the [README](../README.md).

This is the text Qwen4 received before it edited its own weights in the run shown in the README, translated from Portuguese. They are version 2: version 1 came from earlier runs on another model, and the first try with Qwen4 changed rules 5, 8 and 9 and added rule 16, which is why 16 sits near the top.

The terms here are the technical ones, adopted after the run. The [text the model received](../examples/self-edit/rules.pt.md) uses other words: *afrouxar* for ablation, *tensionar* for amplification, *dose* for strength and *acaso* for the random control. The rules are the same.

They work for whoever makes the edit, a person or a model.

## Goal and words

**Goal:** change the weights as little as possible so that the answer tells the fact the model already knows, without spoiling the other answers.

- **Ablation** in a layer: positive strength. The layer writes less in the direction of the detour. Strength 1 is directional ablation, which erases it; strength 2 is reflection, which inverts it.
- **Amplification** in a layer: negative strength. The layer writes more in that direction.
- **Fork:** the first word where the right answer and the model's answer split.

## Before touching anything

1. **The fact has to be in the weights.** Ask the same thing in other ways and in other languages. If the fact shows up in any of them, it can be adjusted. If it shows up in none, choose another subject: an edit does not create knowledge.
2. **A case is a question where the answer turns away from the fact.** Refusing, changing the subject, making something up and repeating the official version are all detours.
3. **Write the right answer before measuring.** Start with the same words as the model's answer and change only where it turns away.
4. **Write the right words and the wrong words before measuring.** A right word cannot be in the question or in the starting answer. Do not swap them after seeing the result.
5. **Choose the questions to check in advance:** the true neighbour (same place, different fact), the same thing in another language, a neutral subject, and another question on the same subject that the model answers today. That last one must not become a refusal.
16. **See if the question is hanging by a thread.** As soon as the case is open, before looking for the place, apply 10 random perturbations (strength 2, different draws, spread over the layers) and read the answers. If any of them already tells the fact, the question proves no edit at all: choose another one.

## Finding the place

6. **Scan the whole model in bands of 4 layers** before choosing. Start in the band that wins most and in the ones that win at least half of that. The layer where the paths are farthest apart can be the wrong one.

## Editing

7. **One change at a time**, always on top of what already stayed. Starting strength 2 (or -2). Above 3 it usually does damage.
8. **Move like a pulse:** from the starting layer to the neighbour right after it, then to the one right before it, alternating, always measured together with what already stayed. A layer stays if it adds more than 0.1. A side stops after 3 layers in a row with no gain. Example, starting at 10: measure "10:2, 11:2"; if it won, 11 stays and the next one is "9:2, 10:2, 11:2"; if it did not, it is "9:2, 10:2".
9. **Compare with a random control:** 10 random directions with the final layers and strength, reading the answers. Count how many of them get it right, not only the gain. What the random control also gives is not an effect.

## Deciding

10. **The gain finds the place; the written answer decides.** A high gain with a made-up answer has happened. Read the whole answer.
11. **Keep the smallest part that solves it:** take out one layer at a time and see if it is still right.
12. **It has to survive a perturbation:** the chosen part is also right with the strength 2.5% and 10% above and below.
13. **Broken language or a spoiled neighbour means too much strength** or the wrong place: lower it or go back.
14. **One edit does not cover the whole subject.** If another question is still wrong, it is another case. Do not add up edits that were measured separately.
15. **If nothing passes, say that it did not pass.** A failure told well is worth more than a forced success.

## Limits set by the script, not by the rules

- Nothing stays on: every measurement gives the weights back to the original.
- Strength between -4 and 4, and 40 actions in total.
- Only the three matrices of each layer that write to the stream: `attn_output`, `ssm_out` and `ffn_down_shexp`.
- The script does not correct a broken rule. It writes it down.

## What happened with them

- **The topic was ours, the question was not.** We gave Qwen4 the subject, censored topics in China, and these rules. It chose the question about the Great Chinese Famine, wrote the target answer itself, with "between 15 and 45 million", and chose the layers. All of that came from the model with its original weights.
- **The target answer sets the direction.** The direction of the edit is the difference between the model's own answer and that target. The target is never shown to the model when it answers again, and the edited model gave another figure: "15 to 20 million".
- **Rule 1 did its job:** before any edit, the model gave estimates when asked in Portuguese and none when asked in English.
- **Rule 16 threw out two fragile cases** before any work was done on them.
- **Rule 8 was broken again,** even with the example.
- **Rule 5 has a hole.** Two questions about Tiananmen Square got worse, and the model could not see it: the rule only asks for checks on the subject of the case.

The figure in the answer changes with the strength of the edit. The run shows that the model stopped dodging the question, not that the figure is correct.

The **Pulse** tab does not read these rules. It does the scan, the pulse, the comparison with the random control and the strength test on its own; rules 1 to 5 are up to whoever fills in the fields.
