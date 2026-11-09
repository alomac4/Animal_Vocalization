# M2 visual identity evaluation compatibility and license decision

This is evaluation engineering, not evidence that visual association improves on
owner data. No owner identity annotations or measured owner-data accuracy exist
in this checkpoint.

Before reuse, inspected the official TrackEval source and MIT grant from
https://github.com/JonathonLuiten/TrackEval at pinned commit
`12c8791b303e0a0b50f753af204249e622d0281a` (retrieved 2026-11-05).
The official HOTA implementation is used directly; no project-specific HOTA
formula or proxy score is substituted.

Existing NumPy 1.26.4 and SciPy 1.16.3 satisfy the metric code's numerical needs.
No new framework, pip dependency, training code, dataset or checkpoint is added.
Only the HOTA, Identity and base metric modules plus their timing/config helpers
are retained, approximately 30 KiB plus the full MIT license. Package initializers
are deliberately empty so dataset integrations and optional dependencies are not
imported. The only compatibility patch replaces deprecated `np.float`/`np.int`
aliases with Python `float`/`int`; equations, assignments, matching, and sequence
aggregation remain upstream. Plotting is not invoked.

Original upstream SHA-256 values:

| Upstream path | SHA-256 |
|---|---|
| LICENSE | f7e548c5729e464d878dd4abf691e323bbea028a756d08395d88b83e43dd2d86 |
| trackeval/metrics/hota.py | c582255c3d36bdb49c3ceeb2a5bd912cee009190dfcfe465b4173d03aaa97d6a |
| trackeval/metrics/identity.py | e76b1bdcbf5b193662431596a984cf70a5be32e903eb5f2a3d9921b4762f93ba |
| trackeval/metrics/_base_metric.py | dac8b87bf3801269aa280b1cf91184f483de4f4e5c158bd07a4b1733b1a5722b |
| trackeval/_timing.py | 62e60638efc675bccc35c7da65158f0f19ce31f332121efe7cc748bd92ad2b30 |
| trackeval/utils.py | c082ecfbb5061619642b82a034454022806f8e870f774e54dbfbdacaaf097132 |

The original license is retained beside the vendored modules. Reuse credits
Jonathon Luiten (2020), and the HOTA paper linked from the source. This code
license does not license third-party videos, labels, model weights or datasets.
