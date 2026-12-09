# Bundled engine and third-party notices

Relate's reference comparison imports the P57 checks directly from the bundled
engine: the total-order certificate checker and the exact Fraction face-closure
checker. There is one implementation of each checker in this package. These
check the order against the supplied reference constraints and exact face
closure. They do not establish a reachable folding trajectory or certify the
completeness of a supplied constraint ledger.

The bundled engine includes COrigami-derived source, Copyright 2026 Google LLC,
licensed under the Apache License, Version 2.0. COrigami's Python port of
Flat-Folder retains Copyright (c) 2022 Jason S. Ku (origamimagiro), licensed under
MIT. Source projects: <https://github.com/google-deepmind/origami-design> and
<https://github.com/origamimagiro/flat-folder>.

Full license texts are included in [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)
and [licenses/Flat-Folder-MIT.txt](licenses/Flat-Folder-MIT.txt). Source-level
notices and licenses are also retained with the bundled engine and upstream
motion source. Ordinary installed dependencies, including relate-db, retain
their own licenses; they are not bundled as source.
