# Copyright 2026 ADOPD2026 Authors
# SPDX-License-Identifier: Apache-2.0

from adopd_locateanything_tagger.protocol import parse_tag


CLASSES = ("Text Block / Content", "Photograph", "Icon")


def test_parse_ref_response() -> None:
    assert parse_tag("<ref>Photograph</ref>", CLASSES) == "Photograph"


def test_parse_unique_plain_response() -> None:
    assert parse_tag("The region is an Icon.", CLASSES) == "Icon"


def test_reject_ambiguous_prompt_contamination() -> None:
    contaminated = "Choose Text Block / Content, Photograph, or Icon."
    assert parse_tag(contaminated, CLASSES) is None
