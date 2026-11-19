# Archived third-party source

`third_party/s4/` preserves the copied general sequence-modeling framework.
It is outside the installed scientific package. Original source and attribution
are retained. Generated binaries, build outputs and notebooks are excluded.
Its general benchmark workflows have not been revalidated for seizure modeling.

The redundant `third_party/s4/models/` mirror was removed after byte-for-byte
comparison with `third_party/s4/src/models/`. The retained tree includes the
original attribution and licenses. `third_party/s4/deduplicated_files.json` maps
every removed path to its identical retained bytes and SHA-256. Historical
content checks follow that explicit mapping; archived benchmark import paths
are not a supported application interface. The local cleanup receipt also
retains a verified ZIP of the removed copies.

Patient-bound historical waveform code is retained only in the local research
workspace. Use [seizureprop](../src/seizureprop/README.md) for new applications.
