# Additional sealed commitment

This repository also timestamps one further prediction made before Gaia DR4. It was published as a hash only on 2026-11-12 (commit `170e6ff`, release v1.1.1).

| Document | SHA-256 |
|---|---|
| `DR4_PREDICTION.md`: a Gaia DR4 prediction for one newly identified eclipsing binary | `34905c5e702e7066c7424e5eca7dcb32b80cecff2e42f76c60bfad648fc9602c` |

**Revealed 2026-12-03, after Gaia DR4.** The document is now in this repository, unchanged. The star is 2MASS J07210456+0315143 (Gaia DR3 3139169816871390976), published in https://github.com/joshmeads/tess-new-eclipsing-binaries (DOI 10.5281/zenodo.24771338). To check it, run `sha256sum DR4_PREDICTION.md` and compare the result with the hash above.

This file and `DR4_PREDICTION.md` are not part of the reliability-test seal (`MANIFEST.sha256`, `SEAL.json`), and they do not change that seal.
