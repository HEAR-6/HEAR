"""Lookup of the actual TRACE fusion rules over the valid four-way domain.

The tables were generated from the locally evaluated upstream Fusion class for
all 64 valid triples per dataset. Missing/invalid-value fallback behavior is
intentionally outside this exported domain; validators reject those values.
"""
from __future__ import annotations
import itertools
import json
from pathlib import Path

VALUES = frozenset({'1', '2', 'both_good', 'both_bad'})


class Fusion:
    def __init__(self):
        source = json.loads(Path(__file__).with_name('fusion_tables.json').read_text(encoding='utf-8'))
        expected = set(itertools.product(VALUES, repeat=3))
        self.tables = {}
        for dataset, rows in source['tables'].items():
            table = {(r['content'], r['voice_quality'], r['paralinguistics']): r['overall'] for r in rows}
            if len(rows) != 64 or set(table) != expected or not set(table.values()) <= VALUES:
                raise ValueError(f'Invalid exhaustive fusion table: {dataset}')
            self.tables[dataset] = table

    def fuse(self, rule: str, *, content: str, vq: str, para: str) -> str:
        if rule not in self.tables:
            raise ValueError(f'Unsupported fusion rule: {rule}')
        triple = (str(content), str(vq), str(para))
        if not all(value in VALUES for value in triple):
            raise ValueError(f'Fusion requires valid four-way decisions: {triple}')
        return self.tables[rule][triple]
