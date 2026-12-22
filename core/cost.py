"""What a bid costs: its feerate times one transaction size, the same for every contestant.

The live scorer, the scoreboards and the experiments all quote costs with `TX_VSIZE` (TECH_DESIGN
section 4.4). web/tools/board.py runs on its own, without this package, and keeps a copy.
"""

TX_VSIZE = 140  # vbytes: the one transaction size every contestant is quoted for
