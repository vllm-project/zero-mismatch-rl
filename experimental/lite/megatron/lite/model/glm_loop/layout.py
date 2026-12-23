# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM LoopLM slot layout, as pure functions of the HF config.

A LoopLM checkpoint stores ``P + L + C`` physical decoder layers executed as
``P + K * L + C`` slots (vLLM ``vllm/models/glm_loop/layout.py``):

* prelude slots ``0 .. P-1``            -> physical ``0 .. P-1``
* loop cycle ``k`` slots                -> physical ``P .. P+L-1`` (weights shared)
* coda slots ``P+K*L .. P+K*L+C-1``     -> physical ``P+L .. P+L+C-1``

Top-K index groups follow vLLM's ``_GlmLoopSlotBuilder``: a cycle-0 or
prelude/coda F slot opens a group, S slots join the current group, a
later-cycle slot joins its paired cycle-0 slot's group and reads that slot's
KV as its prefix bank, and the coda resumes the group cycle 0 ended with.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Layout:
    prelude_layers: int
    loop_layers: int
    cycles: int
    coda_layers: int

    @property
    def physical_layers(self) -> int:
        return self.prelude_layers + self.loop_layers + self.coda_layers

    @property
    def effective_layers(self) -> int:
        return self.prelude_layers + self.cycles * self.loop_layers + self.coda_layers

    @property
    def first_cycle_start(self) -> int:
        return self.prelude_layers

    @property
    def first_loop_end(self) -> int:
        return self.prelude_layers + self.loop_layers

    @property
    def first_coda_slot(self) -> int:
        return self.prelude_layers + self.cycles * self.loop_layers

    @property
    def coda_shift(self) -> int:
        return (self.cycles - 1) * self.loop_layers

    @property
    def cycle_starts(self) -> tuple[int, ...]:
        return tuple(self.prelude_layers + c * self.loop_layers for c in range(self.cycles))

    @property
    def region_boundaries(self) -> tuple[int, ...]:
        return self.cycle_starts + (self.first_coda_slot,)

    def physical(self, slot: int) -> int:
        P, L = self.prelude_layers, self.loop_layers
        if slot < P:
            return slot
        if slot < self.first_coda_slot:
            return P + (slot - P) % L
        return slot - self.coda_shift

    def cycle(self, slot: int) -> int:
        """Loop cycle of ``slot``; -1 outside the loop."""
        if self.first_cycle_start <= slot < self.first_coda_slot:
            return (slot - self.first_cycle_start) // self.loop_layers
        return -1

    def alias_source(self, slot: int) -> int | None:
        """Paired cycle-0 slot of a later-cycle slot."""
        if self.cycle(slot) > 0:
            return self.prelude_layers + (slot - self.prelude_layers) % self.loop_layers
        return None


def resolve_layout(config) -> Layout:
    P, L = config.loop_prelude_layers, config.loop_layers
    K, C = config.loop_cycles, config.loop_coda_layers
    if not (P >= 0 and L > 0 and K >= 2 and C >= 0):
        raise ValueError(f"invalid GLM Loop layout P={P} L={L} K={K} C={C}")
    return Layout(P, L, K, C)


def index_pattern(indexer_types, layout: Layout) -> str:
    """Per-slot F/S pattern, as vLLM ``expand_glm_loop_config``."""
    physical = "".join("F" if kind == "full" else "S" for kind in indexer_types)
    if len(physical) != layout.physical_layers:
        raise ValueError("indexer_types must list every physical layer")
    end = layout.first_loop_end
    return physical[:end] + "S" * layout.coda_shift + physical[end:]


@dataclass(frozen=True)
class Slot:
    index: int
    physical: int
    cycle: int  # -1 prelude/coda
    indexer: bool  # this slot computes (and owns) its group's top-k
    group: int
    prefix_source: int | None  # later cycles: cycle-0 slot whose KV is the prefix bank

    @property
    def later(self) -> bool:
        return self.prefix_source is not None


def slot_table(pattern: str, layout: Layout) -> list[Slot]:
    if len(pattern) != layout.effective_layers:
        raise ValueError("pattern must cover every effective slot")
    slots: list[Slot] = []
    group_of: dict[int, int] = {}
    current: int | None = None
    groups = 0
    for s in range(layout.effective_layers):
        src = layout.alias_source(s)
        if src is not None:
            group_of[s] = group_of[src]
            slots.append(Slot(s, layout.physical(s), layout.cycle(s), False, group_of[s], src))
            continue
        if s == layout.first_coda_slot and layout.first_loop_end - 1 in group_of:
            current = group_of[layout.first_loop_end - 1]
        anchor = pattern[s] == "F"
        if anchor:
            current = groups
            groups += 1
        if current is None:
            raise ValueError(f"slot {s} reads top-k before any indexer slot")
        group_of[s] = current
        slots.append(Slot(s, layout.physical(s), layout.cycle(s), anchor, current, None))
    return slots
