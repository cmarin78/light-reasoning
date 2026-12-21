"""Interactive REPL machinery shared by the ``chat`` and ``goal`` commands.

The package splits the former ``cli.commands.chat`` monolith into cohesive
modules: the slash-command grammar and its handlers (:mod:`commands`), the
gateway and local loops (:mod:`gateway_loop`, :mod:`local_loop`), the streamed
turn helpers (:mod:`streaming`), trajectory consolidation
(:mod:`consolidation`) and the Rich rendering glue (:mod:`rendering`).
"""
