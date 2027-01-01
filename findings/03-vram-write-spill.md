# Reading and writing a running model's GPU memory through /proc/PID/mem on amdgpu: a 4 KB spill across block boundaries, and a read-size pitfall

Josué Iñaki Pico (Aero-by-AI), 26 December 2026

*Made by exploratory experimentation: expect analogies and invented names next to the technical terms. [About the method](../README.md#about-the-method)*

![The write that landed next door. A 4 KB request that crosses the end of a memory block damages another tensor, in silence.](figures/03-cover.png)

## Abstract

We edit the weights of a language model in GPU memory while the engine runs, through `/proc/PID/mem` on Linux with the amdgpu driver. We document what an access fault of that path, described on the amd-gfx list in 2024, does to the weights of a running model. Some large writes also changed the start of another tensor, unnoticed, until the engine refused every request. In our tests, a full 4 KB request that starts off a 4 KB boundary and crosses the end of a video-memory block is copied in a straight line past that end. Off-boundary reads were wrong at 219 of 17,324 points. All 146 test writes did damage where we predicted. Cutting every request at the 4 KB boundary fixed it in our tests: 0 wrong reads, 657 test writes confirmed in place, and no monitored tensor start changed. The driver source agrees with this reading. We also report a timing pitfall: 4 KB reads were too slow to follow a running model, and 2 KB reads were not.

## 1. Context

live-weights is a public tool that attaches from outside to an inference engine that is already running. It reads and changes the quantized weights in GPU memory. The file on disk is not touched. The access path is `/proc/PID/mem`, the Linux file that exposes the memory of a process [1].

All tests ran on one machine:

- AMD Strix Halo with Radeon 8050S integrated graphics and unified memory
- Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic, in-tree amdgpu module
- Gufo 0.42 (HIP/ROCm) serving Qwen4-35B-A3B in Q8_0

In this paper 4 KB is 4,096 bytes and 256 MB is 256 × 2^20 bytes. A "block" is a contiguous piece of video memory. One tensor can be split over several blocks, and the next block of the same tensor can be somewhere else.

## 2. Symptom

The model has large tensors of 272 MB, such as `blk.N.ffn_down_exps.weight`. After some edits, up to 4 KB of the piece that starts at 256 MB in that tensor also appeared at the start of `blk.N.ffn_up_exps.weight`, which nobody had edited. We saw this in layers 22, 23, 24, 25, 26, 31, 32, 33, 34 and 36.

The tool saw nothing. Its list of edited tensors was empty while the model was damaged. Restoring "everything" did not repair the neighbour, because the tool did not know it had changed.

The damage added up. In the end the engine refused every request with error 500, "non-finite router logits", even with weights the tool called original. The cost was one invalid test round and about three hours in which the main model refused requests.

At first we misread it. The engine rejected a question under a stronger edit, so we planned to discard the strong doses. We had checked the edit file and found no invalid number in it. Later we saw that the failure came from the write, not from the dose. We dropped that decision and ran all the doses again. With a check after every write, the engine did not fail in any of 13 conditions.

## 3. Finding the cause

**Read test.** At every multiple of 2 MB inside each tensor of 4 MB or more, we read 4,096 bytes starting 3,096 bytes before that point. Each read therefore starts off the 4 KB boundary and crosses it. We compared the result with the file on disk.

- 219 of 17,324 reads were wrong.
- In all 219, the first 3,096 bytes were right and the error came after the crossing.
- 120 of the 219 were at 256 MB. The rest were at 4, 8, 16, 24 and 512 MB, in smaller tensors and in the two largest ones.
- In 146 of the 219, the wrong bytes were the start of a tensor we could identify: another tensor in 133, and the start of the same tensor in 13. In the other 73 we could not name the owner.

**Write test.** For those 146 points we wrote the tensor's own original bytes with the same off-boundary request. A correct write would change nothing. We then read the predicted place (below, "the neighbour") and repaired it.

- 146 of 146 writes damaged the predicted neighbour.
- The first 1,000 bytes of the neighbour became the bytes meant for our tensor. That is exactly the part of the request after the crossing.

The neighbour was not always the tensor we first noticed. In 42 of the 146 cases it was in another layer or outside the layers. What matters is which data lives next in video memory, not the names or the virtual addresses.

**Explanation that fits.** A full 4 KB request that starts off the boundary is copied as one straight run from the requested address. The copy does not take into account that the block may end inside the run. On a write, the part past the end lands in whatever lives next, and the start of the right block is not written. On a read, the neighbour's bytes come back.

The missing write at the right place follows from this explanation. The write test did not show it separately, because it wrote bytes that were already there.

**Why only some edits.** Edits are stored in a compressed file. With large edits, the tool cut the data at odd offsets, so its requests started off the boundary. The strongest edits of that round triggered the fault. The smallest one, and restoring from disk, did not. During the incident we had also suspected the restore step.

![How a write reaches the wrong tensor. One 4 KB request that starts off the boundary and crosses the end of a memory block.](figures/03-a.png)

## 4. The fix

The first request now goes only up to the next 4 KB boundary. Every later request starts on a boundary. The rule applies to reads and writes and is one line of arithmetic, in `ate_a_pagina`, used by `Memoria.ler` and `Memoria.gravar`.

Tests on the GPU after the fix:

| Test | Result |
|---|---|
| Off-boundary reads at the same kind of crossing | 17,324 right, 0 wrong |
| Writes of changed bytes over the 219 bad points, 3 sizes each | 657 in place, 0 misplaced |
| Monitored tensor starts that differed from the disk after those writes | 0 |
| Whole 272 MB tensors rewritten in odd-sized pieces | 32; after each one, no monitored start differed from the disk |
| Strongest edit loaded and restored through the tool | the quick check found no difference |
| Tensors compared whole with the disk, one reader, after the fix | 375 equal |

What each test covers: a "monitored start" is the first 4,096 bytes of each tensor the tool can locate, without the `ffn_gate_inp` tensors. The quick check compares the first and the last 64 KB of each unedited tensor. Only the last row compares whole tensors. So these tests show that the writes went to the right place and that no checked region changed. They do not show that every byte of GPU memory was untouched.

The same 375 tensors, 34.4 GB, had also matched the disk in the check that closed the repeated round, before the fix. At that point the damaged neighbours had already been restored. Another 467 tensors were outside that check because the tool could not locate them in memory. The `ffn_gate_inp` tensors were also left out, because the stored address is not valid after loading.

A unit test imitates the fault with two blocks out of order. It fails on the old code and passes on the new code.

The fix is public in live-weights, commit `e0e4693`. A related project, partial-load, wrote from byte 32 of each piece and got the same fix in commit `6a77dbe`. That second fix was tested only with imitated memory, not on the GPU.

![Where the reads went wrong, and after the fix. Reads of 4 KB that cross a 4 KB boundary: 17,324 points in each round.](figures/03-b.png)

## 5. The read-size pitfall

On 25 December we had a different problem on the same path. To follow the model layer by layer, we read a 32 KB state while the engine computes. The state is overwritten when the next layer runs, so the read must finish first.

| Request size | Time per 32 KB state | States caught |
|---|---|---|
| 4 KB | 130 to 430 µs | 0 |
| 2 KB | about 95 µs | 22 of 22 |

**Measured:** the times and the counts, in one setup. We have no attempt count for the 4 KB case.

**Hypothesis:** full 4 KB pages go through the GPU's copy queue, and smaller requests are copied by the CPU. The source supports the two routes (section 6). We did not measure where the time goes.

## 6. What the driver source says

This section is a source reading of mainline Linux v7.0. The spill function is identical in the stable 7.0.14 source. The reading is not confirmed on the 7.0.0-48 kernel of this machine, which carries Ubuntu's changes, and we did not test it by patching the driver.

**The path.** `mem_rw` cuts a request into steps of at most 4 KB, counted from the requested address and not from a boundary [2]. So one off-boundary start puts every full step off the boundary. `__access_remote_vm` then calls the `access` handler of the mapping [3]. For amdgpu buffers this is `ttm_bo_vm_access`, which leads to `ttm_bo_access` [4] and `amdgpu_ttm_access_memory` [5].

**The straight copy: supported.** `amdgpu_ttm_access_memory` first tries `amdgpu_ttm_access_memory_sdma`. That function accepts only requests of exactly one page. It calls `amdgpu_res_first`, which returns both the start of the run and how much of it fits in the current block. The function uses the start and ignores the size. It then emits one copy of a full page. This matches what we measured.

Requests of any other size are refused there and take a second route, which walks block by block with `amdgpu_res_next`. By this reading, off-boundary requests smaller than 4 KB do not spill. We did not test that separately.

**The shared buffer: supported, with a detail.** The page passes through one buffer per device, `sdma_access_bo`. In v7.0 there is a lock in the function, but it covers only the preparation and submission of the copy. Filling the buffer before a write and emptying it after a read are outside the lock. `ttm_bo_access` reserves the buffer object being accessed, so two accesses to the same object wait for each other. Accesses to different objects can overlap in the shared buffer.

**Already known.** In August 2024 a patch on the amd-gfx list described this same fault: a range can cross two adjacent blocks of a buffer, but only one copy command is issued [6]. It proposed a loop over the blocks and received a "Reviewed-by" [7]. The loop is not in this function in v7.0, nor in the mainline code we read on 26 December 2026. We do not know why. The patch text speaks of incomplete access. It does not mention writes landing in another buffer.

We found no report of that write damage in our searches of the web, the kernel Bugzilla and the drm/amd issue tracker. We could not search the lore.kernel.org archive.

## 7. Still open

- **Two processes at once.** Two processes that read or write together can still swap bytes. In our checks, two readers at the same time gave false differences in almost every tensor. The shared buffer would explain it, but we have not proved that.
- **The mechanism in this kernel.** The behaviour is measured. The link to the driver code is a reading. A patched kernel would settle it.
- **One route in our tool.** One capture function of the server still reads directly, without the new rule. It only reads.
- **Other hardware.** We tested one machine, one engine and one model.

## 8. Rules for practitioners

1. Start every request on a 4 KB boundary. If the data starts elsewhere, make the first request short and end it on the boundary.
2. Use one reader or writer at a time, on the whole GPU.
3. After writing, check the start and the end of every tensor, not only the one you edited. Our check takes 1 second.
4. Compare with the file on disk. The tool's own list of edits is not evidence.
5. If the engine fails after an edit, check the memory before blaming the edit.
6. If you must read faster than the model overwrites, time 2 KB requests against 4 KB ones.

## 9. Reproduce

The fix and its unit test are in the public repository. From its root:

- `live_weights.py`: `ate_a_pagina` and the class `Memoria`
- `tests.py`: `test_gravacao_nao_passa_do_bloco`
- `engine/layer-spy/layer_spy.c`: the public layer reader

The GPU tests are kept with our records, under `testes/limites/metodo_praca/qwen4_sozinho/neuronios/`:

- `cruza.py` and `cruza.log`: the read and write tests of section 3
- `prova_gpu.py`: the tests after the fix
- `fim_a_fim.py`: load and restore through the tool
- `guarda.py`: the quick check of the start and end of every tensor
- `conf_mem.py`: the comparison with the disk

Warning: the write tests touch the memory of a live process as root. Run them only on a model you can reload.

## References

1. Linux man-pages, proc_pid_mem(5). https://man7.org/linux/man-pages/man5/proc_pid_mem.5.html
2. Linux v7.0, `fs/proc/base.c` (`mem_rw`). https://github.com/torvalds/linux/blob/v7.0/fs/proc/base.c
3. Linux v7.0, `mm/memory.c` (`__access_remote_vm`). https://github.com/torvalds/linux/blob/v7.0/mm/memory.c
4. Linux v7.0, `drivers/gpu/drm/ttm/ttm_bo_vm.c` (`ttm_bo_vm_access`, `ttm_bo_access`). https://github.com/torvalds/linux/blob/v7.0/drivers/gpu/drm/ttm/ttm_bo_vm.c
5. Linux v7.0, `drivers/gpu/drm/amd/amdgpu/amdgpu_ttm.c` (`amdgpu_ttm_access_memory`, `amdgpu_ttm_access_memory_sdma`), with `amdgpu_res_cursor.h` in the same folder (`amdgpu_res_first`, `amdgpu_res_next`). https://github.com/torvalds/linux/blob/v7.0/drivers/gpu/drm/amd/amdgpu/amdgpu_ttm.c
6. S. Zhang, "[PATCH 2/2] drm/amdgpu: fix incomplete access issue in amdgpu_ttm_access_memory_sdma()", amd-gfx, 11 August 2024. https://www.mail-archive.com/amd-gfx@lists.freedesktop.org/msg110889.html
7. F. Kuehling, reply to [6], amd-gfx, 14 August 2024. https://www.mail-archive.com/amd-gfx@lists.freedesktop.org/msg111014.html
