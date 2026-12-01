#!/usr/bin/env python3
"""Six pictures of one RDMA read for docs/rdma-101.md §1.1 (schematic, not measured): layer l of a model-M request for
one user with 1,024 history tokens (K 2 MiB + V 2 MiB), read by CPU verbs as 16 chunks of 256 KiB over 4 queue pairs.
  rdma-read-0-setup.png  rdma-read-1-post.png  rdma-read-2-doorbell.png
  rdma-read-3-execute.png  rdma-read-4-complete.png  rdma-read-5-poll.png
    tools/rdma_read_figs.py docs/figs"""
import os
import re
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

SURFACE, INK, INK2, MUTED, LINK = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#B4B2A9"
KC = ("#CECBF6", "#534AB7", "#26215C")      # K chunks: fill, edge, text
VC = ("#9FE1CB", "#0F6E56", "#04342C")      # V chunks
BOX = ("#F1EFE8", "#888780", "#2C2C2A")     # structure
NOTE = ("#FAEEDA", "#EF9F27", "#412402")
HOT = "#BA7517"                             # what acts in this step
W, H = 150, 90                              # drawing units of 0.1 inch

# chunk -> QP: the reads are assigned round-robin in step order (K0, V0, K1, V1, ...) over 4 QPs
QP_OF = {f"{n}{k}": (2 * k + i) % 4 for k in range(8) for i, n in enumerate("KV")}
SQ = [[c for c in QP_OF if QP_OF[c] == q] for q in range(4)]      # QP 0: K0 K2 K4 K6, QP 1: V0 V2 V4 V6, ...
ORDER = ["V0", "K0", "V1", "K1", "K2", "V2", "V3", "K3", "V4", "K4", "K5", "V5", "V6", "K6", "K7", "V7"]
# one possible completion order: each QP's CQEs in its posting order, the 4 QPs mixed
STEPS_LR = [str(k) for k in range(7, -1, -1)]                      # tokens 0..1,023 left to right = steps 7..0
NOTES = {
    0: 'Once per process. The KV storage registers its pool (ibv_reg_mr pins it and returns the rkey); this node registers its GPU landing buffer the same way (lkey; the NIC reaches GPU memory over PCIe: GPUDirect RDMA). A queue pair (QP) = a send queue + a receive queue in host memory + connection state kept in the NIC. Type RC (reliable connected): QP i here talks only to QP i there, and the NICs resend lost packets. Each side makes 4 QPs and one CQ and moves the QPs RESET → INIT → RTR → RTS; ≤ 16 reads in flight per QP.',
    1: "Layer l's K and V blocks: 1,024 tokens × 2 KiB = 2 MiB each. Chunk = 128 tokens × 2 KiB = 256 KiB, so 8 steps; each step reads one chunk of K and one of V: 16 RDMA READs, dealt round-robin in step order over the 4 send queues (K0 → QP 0, V0 → QP 1, K1 → QP 2 …). A WQE fills 48 B of a 64 B slot: control (READ, WQE index, QP number, signaled), remote address + rkey, GPU address + lkey + length 262,144. Each ibv_post_send call writes one QP's 4 WQEs and rings its doorbell (step 2) before the next QP's.",
    2: "One ibv_post_send call per QP posts its chain of 4 WQEs: a barrier (the WQE bytes must be in memory first), the doorbell record (DBR, a word in host memory) = the new producer index (+4), then 8 bytes (the last WQE's index and the QP number) to the NIC's doorbell register, an MMIO write across PCIe. 4 QPs: 4 doorbells, 32 bytes. No BlueFlame (it copies a whole WQE into the doorbell page, only when a call posts one WQE). If the NIC misses a doorbell, it re-reads the DBR.",
    3: "This NIC DMA-reads the 16 new WQEs (1 KiB of slots) and sends one read request per WQE (address, rkey, 256 KiB). The KV storage's NIC checks the rkey and DMA-reads the chunk; its CPU does nothing. Each chunk returns as 262,144 / 4,096 = 64 packets (1,024 for the layer) with 26 B of headers each, 30 B on a read's first and last. At the 49.68 GB/s payload ceiling: 5.28 µs of link time per chunk, 84.4 µs for 4 MiB. Packets land in GPU memory over PCIe; within a QP in posting order, across QPs in no fixed order.",
    4: 'When a signaled WQE has finished, the NIC writes a 64-byte CQE into the CQ: the WQE index, the QP number, the byte count (262,144) and an owner bit, which flips each time the ring wraps; 16 CQEs = 1 KiB per layer. Within a QP the CQEs come in posting order (QP 0: K0, K2, K4, K6), so a CQE for K4 also means K0 and K2 are in GPU memory. Across the 4 QPs there is no fixed order: the CQ above shows one possible order.',
    5: "The worker calls ibv_poll_cq for up to 64 CQEs at a time; a CQE is new when its owner bit matches the current pass over the ring. For each, ibv_poll_cq returns the wr_id saved at posting (layer << 32 | step); the worker adds 1 to got[l][k], and the WQE's slot is free again. Step k is complete when both its chunks are in. After the first 9 CQEs above, got[l] = 2 2 2 2 1 0 0 0: steps 0–3 are complete, and the attention may use tokens 512–1,023. The worker publishes this progress to the GPU (§2, §3).",
}
QP_Y = [52.0, 47.0, 42.0, 37.0]                                    # send queue rows, bottom edges
CQ_Y = 25.5


def sty(lab):
    return KC if lab.startswith("K") else VC


def new():
    fig = plt.figure(figsize=(W / 10, H / 10), dpi=110, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    return fig, ax


def rect(ax, x, y, w, h, s=BOX, hot=False, dashed=False, fill=True, r=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=s[0] if fill else "none", edgecolor=HOT if hot else s[1],
                                lw=1.9 if hot else 0.8, ls=(0, (4, 3)) if dashed else "-", zorder=1))


def text(ax, x, y, s, size=7.8, color=INK, bold=False, ha="left", z=5):
    ax.text(x, y, s, fontsize=size, color=color, fontweight="bold" if bold else "normal", ha=ha, va="center",
            zorder=z)


def box(ax, x, y, w, h, title, sub=None, hot=False):
    rect(ax, x, y, w, h, BOX, hot)
    if sub:
        text(ax, x + w / 2, y + h / 2 + 1.3, title, 8.4, BOX[2], True, "center")
        text(ax, x + w / 2, y + h / 2 - 1.4, sub, 7.2, INK2, ha="center")
    else:
        text(ax, x + w / 2, y + h / 2, title, 8.4, BOX[2], True, "center")


def cells(ax, x, y, w, h, gap, labels, filled, hot=False, size=6.4):
    for i, lab in enumerate(labels):
        on = lab and filled(lab)
        fc, ec, tc = sty(lab) if on else (SURFACE, MUTED, MUTED)
        ax.add_patch(Rectangle((x + i * (w + gap), y), w, h, facecolor=fc, edgecolor=HOT if (hot and on) else ec,
                               lw=1.3 if (hot and on) else 0.6, zorder=2))
        if lab:
            text(ax, x + i * (w + gap) + w / 2, y + h / 2, lab, size, tc, ha="center", z=3)


def arrow(ax, pts, color=HOT, lw=1.5, style="-|>", dashed=False):
    ls = (0, (4, 2.5)) if dashed else "-"
    if len(pts) == 2:
        ax.annotate("", xy=pts[-1], xytext=pts[0], zorder=6, arrowprops=dict(
            arrowstyle=style, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=11))
        return
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        ax.plot([x0, x1], [y0, y1], color=color, lw=lw, ls=ls, zorder=6, solid_capstyle="butt")
    ends = [(pts[-2], pts[-1])] + ([(pts[1], pts[0])] if style == "<|-|>" else [])
    for a, b in ends:
        ax.annotate("", xy=b, xytext=a, zorder=6, arrowprops=dict(
            arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=11))


def base(ax, step, title, hot, sq, dbr, cq, gpu, link=True, sq_free=False):
    """The fixed layout; hot = names of the parts that act in this step."""
    text(ax, 1.5, 87.6, title, 12.5, INK, True)
    text(ax, 1.5, 84.8, "Example: layer l of a model-M request for one user with 1,024 history tokens "
         "(K 2 MiB + V 2 MiB = 4 MiB), read by CPU verbs over 4 queue pairs. Schematic, not to scale.", 8.6, INK2)
    rect(ax, 1, 2, 91, 78, BOX, dashed=True, fill=False, r=1.5)
    rect(ax, 108, 2, 41, 78, BOX, dashed=True, fill=False, r=1.5)
    text(ax, 1.5, 81.6, "This node: inference (GPU)", 9.2, INK, True)
    text(ax, 108.5, 81.6, "KV storage node", 9.2, INK, True)
    # this node: threads, host memory (QPs' send queues, doorbell records, CQ), NIC, GPU memory
    box(ax, 3, 66, 26, 9, "Request thread (CPU)", "posts the reads", "req" in hot)
    box(ax, 32, 66, 26, 9, "Worker thread (CPU)", "polls the CQ", "worker" in hot)
    rect(ax, 3, 22, 57, 41)
    text(ax, 58.5, 23.7, "Host memory of this process", 8.0, BOX[2], True, "right")
    text(ax, 17, 59.6, "send queue (SQ) of each QP: ring of 16,384 slots × 64 B, up to 4,096 WQEs", 7.1, INK2)
    for q, y in enumerate(QP_Y):
        text(ax, 4.5, y + 1.9, f"QP {q}", 8.0, BOX[2], True)
        labs = (sq[q] + [""] * 8)[:8]
        cells(ax, 11, y, 4.2, 3.8, 0.4, labs, lambda c: not sq_free, "sq" in hot)
        text(ax, 49.0, y + 1.9, "…", 8.0, MUTED, ha="center")
        rect(ax, 51, y, 8, 3.8, BOX, "dbr" in hot, r=0.4)
        text(ax, 55, y + 1.9, f"DBR {dbr}", 6.8, BOX[2], ha="center")
    text(ax, 11, 31.6, "completion queue (CQ): ring of 32,768 slots × 64 B (16,400 asked for), shared by QP 0–3", 7.1, INK2)
    text(ax, 4.5, CQ_Y + 1.9, "CQ", 8.0, BOX[2], True)
    cells(ax, 11, CQ_Y, 2.5, 3.8, 0.25, (cq + [""] * 16)[:16], lambda c: True, "cq" in hot, 5.8)
    text(ax, 56.8, CQ_Y + 1.9, "…", 8.0, MUTED, ha="center")
    rect(ax, 64, 36, 26, 39)
    text(ax, 77, 72.8, "NIC (ConnectX-7)", 8.4, BOX[2], True, "center")
    box(ax, 65.5, 62.0, 23, 8, "doorbell registers", "UAR page (MMIO)", "uar" in hot)
    box(ax, 65.5, 51.5, 23, 8.5, "QP 0–3 state", "peer QP, PSN, RTS", "qpctx" in hot)
    box(ax, 65.5, 38, 23, 11.5, "DMA engine", "fetches WQEs, writes data", "dma" in hot)
    rect(ax, 64, 3.5, 26, 29.5, BOX, "gpu" in hot)
    text(ax, 65.5, 31.2, "GPU memory", 8.0, BOX[2], True)
    text(ax, 65.5, 29.2, "landing buffer, layer l (lkey)", 6.9, INK2)
    for n, y in (("K", 21.4), ("V", 13.8)):
        text(ax, 65.5, y + 4.6, f"{n} block: 2 MiB", 7.0, INK2)
        cells(ax, 65.5, y, 2.6, 3.2, 0.2, [n + s for s in STEPS_LR], gpu, "gpu" in hot, 6.0)
    text(ax, 65.5, 10.3, "cell = chunk of 128 tokens, 256 KiB,", 6.5, INK2)
    text(ax, 65.5, 8.3, "named by its step; step 0 = tokens", 6.5, INK2)
    text(ax, 65.5, 6.3, "896–1,023, read first", 6.5, INK2)
    # KV storage node: CPU, NIC, the pool with this user's slot
    box(ax, 110, 66, 37, 9, "CPU", "idle after setup", "rcpu" in hot)
    rect(ax, 110, 36, 37, 27)
    text(ax, 128.5, 61.0, "NIC (ConnectX-7)", 8.4, BOX[2], True, "center")
    box(ax, 111.5, 50.5, 34, 8, "QP 0–3 state", "peers of QP 0–3 on the left", "rqp" in hot)
    box(ax, 111.5, 38, 34, 10.5, "DMA engine", "reads the pool; no CPU involved", "rdma" in hot)
    rect(ax, 110, 3.5, 37, 29.5, BOX, "pool" in hot)
    text(ax, 111.5, 31.2, "Host memory: 40 GiB pool (rkey)", 8.0, BOX[2], True)
    text(ax, 111.5, 29.2, "this user's slot, layer l", 6.9, INK2)
    for n, y in (("K", 21.4), ("V", 13.8)):
        text(ax, 111.5, y + 4.6, f"{n} block: 2 MiB, contiguous", 7.0, INK2)
        cells(ax, 111.5, y, 3.9, 3.2, 0.3, [n + s for s in STEPS_LR], lambda c: True, "pool" in hot, 6.2)
    text(ax, 111.5, 9.6, "read from the end: K0 = tokens 896–1,023", 6.7, INK2)
    text(ax, 111.5, 7.4, "chunk k starts at 2 MiB − (k + 1) × 256 KiB", 6.7, INK2)
    if link:
        ax.plot([90, 110], [47, 47], color=LINK, lw=3, zorder=1, solid_capstyle="butt")
        text(ax, 100, 49.0, "400 Gb/s link", 7.0, INK2, ha="center")


def note(ax, par):
    par = re.sub(r"(\d) (KiB|MiB|GiB|GB/s|µs|B\b)", lambda m: m.group(1) + "\x01" + m.group(2), par)  # keep units with numbers
    lines = [ln.replace("\x01", " ") for ln in textwrap.wrap(par, width=97, break_long_words=False, break_on_hyphens=False)]
    assert len(lines) <= 6, lines
    rect(ax, 3, 3.5, 57, 16.6, NOTE)
    for i, ln in enumerate(lines):
        text(ax, 4.5, 18.3 - 2.75 * i, ln, 7.4, NOTE[2])


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), facecolor=SURFACE)
    plt.close(fig)
    print("wrote", os.path.join(out, name))


def main(out):
    empty_sq, full_sq = [[] for _ in range(4)], SQ
    none, every = (lambda c: False), (lambda c: True)

    fig, ax = new()
    base(ax, 0, "0. Setup, once: register memory, create and connect 4 queue pairs",
         {"pool", "gpu", "qpctx", "rqp"}, empty_sq, "0", [], none)
    for y in (52.6, 54.4, 56.2, 58.0):
        arrow(ax, [(88.5, y), (111.5, y)], lw=1.0, style="<|-|>")
    text(ax, 100, 62.4, "4 RC connections:", 7.0, INK2, ha="center")
    text(ax, 100, 60.6, "QP i ↔ peer QP i", 7.0, INK2, ha="center")
    arrow(ax, [(16, 75), (16, 77.0), (128.5, 77.0), (128.5, 75)], lw=1.1, style="<|-|>", dashed=True)
    text(ax, 33, 78.4, "once, over TCP: pool address, rkey, QP numbers, LID, GID", 7.0, INK2)
    note(ax, NOTES[0])
    save(fig, out, "rdma-read-0-setup.png")

    fig, ax = new()
    base(ax, 1, "1. Post: the request thread writes 16 WQEs, 4 into each queue pair's send queue",
         {"req", "sq"}, full_sq, "0", [], none)
    arrow(ax, [(13.1, 66), (13.1, 55.9)])
    note(ax, NOTES[1])
    save(fig, out, "rdma-read-1-post.png")

    fig, ax = new()
    base(ax, 2, "2. Doorbell: per queue pair, the doorbell record and one 8-byte write to the NIC",
         {"req", "dbr", "uar"}, full_sq, "+4", [], none)
    arrow(ax, [(27, 66), (27, 64.6), (55, 64.6), (55, 55.9)])
    arrow(ax, [(16, 75), (16, 76.7), (62, 76.7), (62, 66.0), (65.4, 66.0)])
    text(ax, 39, 78.1, "4 doorbells: 8-byte MMIO writes", 7.0, HOT, ha="center")
    note(ax, NOTES[2])
    save(fig, out, "rdma-read-2-doorbell.png")

    fig, ax = new()
    base(ax, 3, "3. The NICs execute: 16 read requests out, 1,024 data packets back into GPU memory",
         {"sq", "dma", "rdma", "pool", "gpu"}, full_sq, "+4", [], every, link=False)
    arrow(ax, [(24, 37.0), (24, 34.3), (62, 34.3), (62, 43.7), (65.4, 43.7)])
    text(ax, 51, 35.6, "WQE fetch, 1 KiB", 7.0, HOT, ha="center")
    arrow(ax, [(90, 53.5), (110, 53.5)])
    text(ax, 100, 55.3, "16 read requests", 7.0, HOT, ha="center")
    arrow(ax, [(128.5, 33.0), (128.5, 37.9)])
    text(ax, 130, 34.5, "DMA read, 16 × 256 KiB", 7.0, HOT)
    arrow(ax, [(110, 42), (90, 42)])
    text(ax, 100, 40.2, "1,024 packets", 7.0, HOT, ha="center")
    text(ax, 100, 38.5, "× 4 KiB payload", 7.0, HOT, ha="center")
    arrow(ax, [(77, 38), (77, 33.1)])
    text(ax, 78.2, 34.5, "PCIe writes", 7.0, HOT)
    note(ax, NOTES[3])
    save(fig, out, "rdma-read-3-execute.png")

    fig, ax = new()
    base(ax, 4, "4. Completion: the NIC writes 16 CQEs into the shared completion queue",
         {"dma", "cq"}, full_sq, "+4", ORDER, every)
    arrow(ax, [(65.4, 41.0), (62, 41.0), (62, 27.4), (59.3, 27.4)])
    text(ax, 53.5, 34.0, "16 CQEs × 64 B", 7.0, HOT, ha="center")
    note(ax, NOTES[4])
    save(fig, out, "rdma-read-4-complete.png")

    fig, ax = new()
    base(ax, 5, "5. Poll: the worker reads the CQEs and counts the landed chunks of each step",
         {"worker", "cq"}, full_sq, "+4", ORDER, every, sq_free=True)
    arrow(ax, [(59.3, 27.4), (62, 27.4), (62, 70.5), (58.1, 70.5)])
    text(ax, 45, 64.5, "reads CQEs (ibv_poll_cq)", 7.0, HOT, ha="center")
    note(ax, NOTES[5])
    save(fig, out, "rdma-read-5-poll.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "docs/figs")
