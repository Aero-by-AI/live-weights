# Technical findings

Short write-ups of things we measured while building [live-weights](../README.md). Each one says what was measured, what was not, and where it fails.

They are notes from one model (Qwen4-35B-A3B, Q8_0) on one machine, not peer-reviewed papers. Every number comes from our own runs; where a result depends on a single reading or a single case, the note says so.

| Note | What it shows | What it does not show |
|---|---|---|
| [A 4 KB spill when writing GPU memory through /proc/PID/mem on amdgpu](03-vram-write-spill.md) | A write that starts off a 4 KB boundary can change another tensor, at a place we could predict (146 of 146 test writes). Cutting every request at the boundary fixed it in our tests. | The mechanism inside the driver on this kernel. The access fault itself was described on the amd-gfx list in 2024. |
| [Checking one self-chosen weight edit](04-self-edit-controls.md) | The edit the model chose beats 10 unrelated real directions (6 of 12 phrasings against 2 of 120). A random direction is a weak control: it changes ordinary text about 3.4 times less than a real one. | That the edit is robust or adds knowledge. It fails in half of the phrasings, and with thinking on the original already answers. |
| [Reading and writing a yes/no answer at different depths](08-depth-read-write.md) | One added direction turns "No" into "Yes" on 11 of 11 unseen pairs at boundaries 39, 31 and 23, each inside its own range of force. One random direction of the same size flips none. | That the direction carries the fact: it may favour "Yes" in any yes/no question. The force ranges were read on the same 11 pairs. Four smaller studies in the note have few cases. |
| [Rotating chosen neurons versus editing one direction](02-neuron-rotation.md) | Choosing the neurons matters: 24 of 30 subjects told, against 4, 0 and 1 for random neurons. | That rotation is better than a direction edit. By the criterion written before, the result is inconclusive. All answers were marked by one AI session. |
| [How well the sparse-attention indexer ranks dense attention](01-indexer-lens.md) | The blocks the indexer picks hold 0.583 of the attention mass in its own layer and 0.506 four layers ahead, against about 0.31 for the most recent blocks. | That this can be used to skip or reuse work. The same-layer result is close to what the indexer is trained for. |
| [A curiosity push and a satiety brake](07-curiosity-satiety.md) | A negative result on 40 water-jug puzzles. The full circuit delivered 35, against 32 for constant curiosity without a brake, 37 for the same loop without a push and 39 with a random push. | That curiosity or satiety cannot work. Most puzzles were solved by the second attempt, so long searches were hardly tested. |

Corrections are welcome on the [Live weights Discord](https://discord.gg/Xqzf6Md7jb).
