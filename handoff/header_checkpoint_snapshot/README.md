# Preserved header-aware checkpoint sources

Recovered together with the existing vertical test and KSP plugin source.
The three files in this directory are a historical snapshot. They are
outside the build and do not change the current checkpoint readers.

The [CPU source](native/lif.cpp) emits version 2. The [CUDA fragment](native/cuda_state.inc)
uses versions 2 and 4. Their integrity check also covers header fields
including the absolute tick. The [converter](tools/migrate_lif_checkpoint.py)
expects a separately trusted whole-file digest of the old checkpoint.
Do not run a conversion against a working save in place. The existing
[main CPU reader](../../native/lif.cpp) at the time of the import expects
version 1. No binary compatibility or tested migration is implied by this
archive. A real migration requires the matching consumers.

The separately recovered [vertical first-contact assay](../../vertical_landing/first_contact_assay.py)
uses the [native slider bridge](../../vertical_landing/native_plant.py).
Its recorded-motion interventions and reference setting are historical
diagnostics. The [KSP tick gate](../../ksp_mun/game_plugin/MukhaTickGate.cs)
is source for the downstream game interface. No game binaries, personal
paths, training outcomes or new validation runs are part of this import.
