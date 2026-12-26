"""Amendment pins and the "not opened" attestation (#348, PR 3b-i).

Amendments 1, 2 and 3 are pinned by SHA-256 and read as committed, unmodified files of the
checkout.  The output reports their digests beside the freeze record's ``documents`` and carries
the "not opened" attestation with amendment 2 B4/B5's disclosure and the owner's ruling of
2026-12-26 on #348: "opened" means listened to, or decoded or graded for the verdict.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

from training import freeze_guard

#: The signed SHA-256 of each amendment as merged.
PINS = {
    "amendment_1": "52eea09a6308927cd80da2c5386791067ff3c097b72244005591eaae0faf01b6",
    "amendment_2": "88ec2c1674a689f78525282cd6ce96838dd34eef6381e2f5d4430be9a45d26a2",
    "amendment_3": "19a758bf51a97b3d21161ba9a95278cb56848516bd07a183d7cbc4355ab2113a",
}

#: Each amendment's committed path in the repository.
PATHS = {
    "amendment_1": "docs/clean-tlog-preregistration-amendment-1.md",
    "amendment_2": "docs/clean-tlog-preregistration-amendment-2.md",
    "amendment_3": "docs/clean-tlog-preregistration-amendment-3.md",
}

ATTESTATION_TEXT = (
    "fresh.confirm.1 was not opened before the freeze: the freeze record's "
    "preconditions.fresh_confirm_1_not_opened is true. Amendment 2 B4 discloses that "
    "fresh.confirm.1 manifest row keys were parsed to exclude rows from training, that the "
    "base teacher decoded the slice in its registered identification pass, and that one "
    "training-log line was read before the ruling; no audio, decode or grade of "
    "fresh.confirm.1 for the verdict was read. Amendment 2 B5 records that three texts say "
    "the slice was not opened and leaves the meaning to the owner. Under the owner's ruling "
    "recorded on #348 on 2026-12-26, \"opened\" means listened to, or decoded or graded for "
    "the verdict."
)


def read_amendments() -> dict[str, dict[str, str]]:
    """Read each amendment as a committed, unmodified file whose digest is its signed pin."""
    documents = {}
    for name, pin in PINS.items():
        relative = PATHS[name]
        label = name.replace("_", " ")
        path = Path(freeze_guard.REPO_ROOT) / relative
        try:
            payload = freeze_guard._require_committed_document(path)
        except RuntimeError as error:
            raise ValueError(f"{label} ({relative}): {error}") from error
        digest = hashlib.sha256(payload).hexdigest()
        if digest != pin:
            raise ValueError(
                f"{label} ({relative}) sha256 {digest} does not match the pinned {pin}")
        documents[name] = {"path": relative, "sha256": pin}
    return documents


def attestation(record: Mapping) -> dict:
    """The "not opened" attestation beside amendment 2 B4/B5's disclosure and the ruling."""
    return {
        "fresh_confirm_1_not_opened": record["preconditions"]["fresh_confirm_1_not_opened"],
        "text": ATTESTATION_TEXT,
    }
