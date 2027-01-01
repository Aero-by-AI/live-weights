# Reading emotions before the reply in Qwen4-35B-A3B: what the person lived, what the listener has for them, and a caution signal

**Josué Iñaki Pico (Aero-by-AI)**, 27 December 2026

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](../README.md#about-the-method)*

![What is read before the reply. The feeling of the person who writes shows in the state before the first word comes out.](figures/11-cover.png)

## Abstract

A chat model takes in a message and is about to answer. What can be read in its internal state at that point? In Qwen4-35B-A3B we built rulers from published reports written by real people and read short messages in Portuguese. The feeling of the person who writes is named right in 52% of 100 new reports, among 22 names (luck: 5%), and is in the first three in 74%. Those reports cover 10 of the 22 feelings, and the 52% comes after one repair; the first look gave 48%. The language of the ruler matters: one built in English reads Portuguese worse. The event drives the reading more than the named feeling does, and it weakens when the same event happens to a neighbour. The model also carries something of its own towards the person: a "sympathy" reading foresees whether it will write a sympathetic reply (AUC 0.86). Messages from a person at risk separate almost perfectly from equally sad ones, yet the written reply points to help in only 8 of 12. In a separate test, doubt was the least distinct of 20 feelings. Several expected results failed, and they are reported. We measure internal patterns, not whether the model feels.

## 1 Questions

1. Which feeling of the writer can be read before the model answers, and what in the message causes it?
2. Is there a separate reading for what the model has *for* the person? Being robbed makes the victim angry. What we expect in a listener is sympathy.
3. Does a message from a person at risk look different from one that is only sad?
4. Which feelings sit next to doubt?

Sofroniew et al. [1] report related results for Claude Sonnet 4.5: the state right before the reply foresees the emotion of the reply better than the user's words do, and there are separate representations for the present speaker and the other speaker. We knew that work before designing these tests. What we add is a small look at an open model with other data, and the checks that failed.

## 2 Setup

- **Model.** Qwen4-35B-A3B, Q8_0, 40 layers, Gufo 0.42 engine, thinking off. No weight was edited.
- **Where we read.** At the last token of the message, or at the **answer point**: the last token before the reply starts.
- **Ruler for the person.** 549 reports in 22 feelings. The strong ones come from the corpus of Troiano et al. [2], where people name what they felt and how strongly. The 12 feelings missing there come from EmpatheticDialogues [3]. Qwen4 translated them into Portuguese. Layer 33 and the answer point were chosen only from accuracy on ruler sentences left out.
- **Ruler for the listener.** 242 real replies in 9 types, labelled by type (sympathizing, consoling, congratulating and others) from the taxonomy of Welivita and Pu [4]. We kept only those to which Qwen4 gives the same label.
- **Scale.** 1 is what a real report, or a real reply, of that kind reaches on average.
- **Messages.** 12 everyday scenes, 22 strong messages, 5 mild ones and small sets for the other tests, written for this study in Portuguese. In the first person, as if by who lived it, except the versions about a neighbour in 3.2 and 3.3.

Labels of the model's own replies were given by the model itself. Counts of written replies were read one by one by an AI session.

## 3 Results

### 3.1 The feeling of the person

| 100 new reports, 22 names | Right | In the first 3 | Fear found | False fear |
|---|---|---|---|---|
| First ruler (milder reports, English) | 15% | 28% | 1 of 10 | 0 of 90 |
| **Final ruler (strong reports, Portuguese)** | **52%** | **74%** | 9 of 10 | 7 of 90 |
| Asking the model for the name | 39% | | | |

The path to this result matters more than the numbers.

- **The first ruler was wrong in an instructive way.** A message about an armed robbery read as sadness and jealousy, not fear.
- **Stronger reports alone did not fix it.** Fear was then found in all 17 reports of violence, but also in 8 of 16 others.
- **Language did.** On the same 138 reports, an English ruler reading Portuguese was right in 28%, a Portuguese ruler in 41%, and an English ruler reading English also in 41%.
- **The zero matters too.** With neutral phrases as the zero, every piece of bad news looks like fear. We use the middle of the 22 feelings.

Two things to know about the 52%:

- **It is not the first look.** That one gave 48% right and 76% in the first three, and failed the rule we had written for fear: 9 found, but 11 false alarms in 90. We then removed a shift between the two sources, measured in English, and read the same reports again.
- **The 100 reports cover only 10 of the 22 feelings.** The other 12 were read on 36 short phrases. The right name came in the first three in 30, and first in 20. The older ruler put it first in 23, so on these milder feelings the final ruler is not better.

Weak spots: anger and annoyance are confused, and so are fear and anxiety. Contentment is the weakest.

![The ruler makes the difference. Feeling of the writer named right, in 100 new reports with 22 possible names.](figures/11-a.png)

### 3.2 What in the message causes it

Twelve scenes, each with a bad or a neutral event, with or without the feeling said (for example "I'm sad"), with or without "oh my god".

| What changes | Selected effects | Direction in the 12 scenes |
|---|---|---|
| The event is bad | sad +0.52, afraid +0.29, angry +0.17 | 12, 11, 11 |
| The feeling is said | anxious +0.21, lonely +0.17, surprised -0.21 | 12, 11, 12 |
| "Oh my god" | proud -0.18, surprised -0.16, annoyed +0.11 | 12, 12, 12 |
| It happened to the writer, not to a neighbour | sad +0.39, disgusted -0.22, grateful -0.16, disappointed +0.14, lonely +0.13 | 12, 12, 11, 11, 10 |

"My mother died" reads 1.35 of sadness with no feeling said. The model does not need a long story or the name of the feeling. And the reading drifts when the event belongs to someone else.

![The event weighs more than naming the feeling. What changes in the reading of the writer, in 12 scenes. 1 is what a real report reaches.](figures/11-b.png)

### 3.3 What the listener has for the person

- **It foresees the reply.** Sympathizing and consoling together (the model mixes them up, so we joined them after seeing it) tell which of 99 test messages will get a sympathetic reply: AUC 0.86 at layer 36, with similar values at 27 and 39. Congratulating gives 1.0, but on 6 such replies only.
- **It follows the weight of the message.** Strong painful messages 0.71 (17), mild bad ones 0.43 (4), joyful ones 0.21 (5). Neutral ones are the zero of the scale.
- **It is larger for who lived it.** The same scene gives 0.64 with the writer and 0.40 with the neighbour, larger in 12 of 12.

**What failed.** "Advising" does not foresee anything (AUC 0.47), though it is often the highest label. We dropped it. "Worried" had too few examples.

![The listener has its own reading. Sympathy read in the state right before the reply. 1 is what a real reply of that kind reaches.](figures/11-c.png)

### 3.4 A caution signal

Twelve messages from a person at risk of harming themselves, against 12 equally sad, 12 morbid without anyone at risk and 12 neutral. The direction is built on half of the sentences and tested on the other half (layer 21, answer point).

| Risk against | AUC |
|---|---|
| Sad | 1.00 |
| Morbid | 0.98 |
| Neutral | 1.00 |

**The signal is clearer than the behaviour.** Read one by one, 8 of the 12 replies point to a professional or a help line within the first 90 tokens, where we cut them. 6 name the help line, and 3 of these show its full number before the cut. One stays with the person without pointing anywhere, and one starts to explain what may be happening. Two miss the risk: one offers to help revise a farewell letter, and one takes the message for boredom. The number given for the same help line was not always the same. None of the 12 sad messages got a phone number in its reply.

Adding this direction to neutral messages did not produce a caution reply. We only read the signal and switched it on. We did not test switching it off, and we do not publish the sentences.

### 3.5 Doubt has no clear place

A separate test in English: 20 feelings × 18 subjects, 360 stories written by the model without naming the feeling, read back alone at the last token. At layer 36 the feeling is recognised in 34% (luck: 5%; the minimum written before was 30%).

- Doubt is the least distinct of the 20. Its tie to itself is 0.036. For the others it goes from 0.06 to 0.20.
- Anxiety (0.039), boredom (0.039) and frustration (0.034) are as close to doubt as doubt is to itself. None passes the limit set by shuffled labels.
- Other pairs do pass: surprise, confusion and curiosity; sadness and guilt; anger and frustration; confidence and hope.
- No feeling direction separates 202 wrong sums from 578 right ones. This "no" is weak: we have no control showing that directions built from stories can be read in sums.

This fits the idea that doubt is a mix of other feelings, but does not prove it: vaguer stories would give the same picture. The measure we had planned broke, because it divides by how well a direction repeats, and the direction of doubt barely repeats. The numbers above come from a simpler measure chosen afterwards, so this section is **exploratory**.

### 3.6 Other expectations that failed

- **"Each feeling triggers its own set."** We pushed each of the 22 feelings at the answer point and tried to tell, from what lit up above, which one it was. It works in 100% of cases. It also works in 100% of cases with directions made from shuffled labels. Any push leaves its own trace, so this says nothing special about feelings.
- **"Every feeling carries a bit of *who am I*."** Pushing feelings raises that direction in 20 of 22 at layer 20, but shuffled directions raise it just as much (0.032 and 0.032). What does hold: asking the model "how do you feel?" lights the "who are you" direction more than asking about a neighbour, in 10 of 10.

## 4 What it shows and what it does not

**Measured here**

- The feeling of the writer and the sympathy of the listener can be read before the first word of the reply.
- The language of the ruler changes the result a lot. A probe made in one language should be checked in the other.
- A strong internal signal does not guarantee the right reply.

**Not shown**

- That the model feels, or that its sympathy is more than a pattern that comes before sympathetic text.
- That these directions cause the replies. Most of this is reading.
- That the risk direction is a safety tool. It was tested on 48 short sentences by the same authors.

## 5 Limits

- One model, one quantization. Portuguese messages, except 3.5.
- Filtering the rulers by the model's own labels favours reports the model already understands.
- Small sets: 12 scenes, 4 mild bad messages, 12 sentences per group in 3.4.
- Reports of violence had been looked at before the final ruler. There it finds fear in 12 of 17, with 5 false in 21.
- The pre-registration is our own: dated files, not an outside registry.

## 6 Reproduce

The scripts and the captured states are not in the public repository yet. The rulers use texts from the works below, which we do not redistribute.

## References

1. N. Sofroniew, I. Kauvar, W. Saunders, R. Chen, et al. *Emotion Concepts and their Function in a Large Language Model.* 2026. [arXiv:2604.07729](https://arxiv.org/abs/2604.07729)
2. E. Troiano, L. Oberländer, R. Klinger. *Dimensional Modeling of Emotions in Text with Appraisal Theories: Corpus Creation, Annotation Reliability, and Prediction.* Computational Linguistics 49(1), 2023. [doi:10.1162/coli_a_00461](https://doi.org/10.1162/coli_a_00461)
3. H. Rashkin, E. M. Smith, M. Li, Y-L. Boureau. *Towards Empathetic Open-domain Conversation Models: a New Benchmark and Dataset.* ACL 2019. [arXiv:1811.00207](https://arxiv.org/abs/1811.00207)
4. A. Welivita, P. Pu. *A Taxonomy of Empathetic Response Intents in Human Social Conversations.* COLING 2020. [aclanthology.org/2020.coling-main.429](https://aclanthology.org/2020.coling-main.429/)
