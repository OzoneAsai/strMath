# 記述式計算機 — BRAT distribution

**Plugin ID:** `descriptive-calculator`  
**Beta:** `1.1.1-beta.1`  
**BRAT repository:** `OzoneAsai/strMath`

The exact executable and stylesheet were copied from the working WebVault plugin `1.1.0` on 2026-12-12. This first BRAT release does not change calculator behavior; only the manifest version increases to the beta version so BRAT recognizes updates. Existing user settings and the plugin ID are unchanged. iOS support remains enabled.

The plugin contains a mathematical expression interpreter, units, LaTeX display/input, calculation history, and responsive Obsidian navigation.

## Provenance

`snapshots/main.js.gz` and `snapshots/styles.css.gz` are deterministic gzip archives of the **actual installed files**, not rebuilt approximations. GitHub Actions decompresses them to release assets and verifies `RELEASE_SHA256SUMS.txt`. Never replace a snapshot without testing it in Obsidian and updating checksums and the version together.

The `source/` directory preserves the original user-provided React/Obsidian wrapper and tests. The historical source build is **not byte-identical** to the running WebVault bundle: later changes exist in the installed distribution. Until these changes are reconciled into source, treat the verified binary snapshot as the runtime source of truth and do **not** publish `source/dist` as an update.

## Validation

- `node --check main.js` succeeds for the currently deployed binary.
- `source/tests/nested-tex.cjs` and `source/tests/scientific-notation.cjs` pass.
- Release must include `main.js`, `manifest.json`, `styles.css` with matching tag and manifest version.
- No BOM, credentials, or absolute user-specific paths in release assets.
- Retain the same `descriptive-calculator` ID; do not replace its local configuration during BRAT updates.

The release workflow runs on `main` changes. Bump the manifest version before publishing another release: an existing tag is not overwritten.
