The image is a document page with detected boxes drawn and NUMBERED in red. Detectors often OVER-SPLIT one real text block into several boxes, for example when one paragraph or one column is cut into per-line or per-item pieces.

Group the numbered boxes so that each group is ONE text block that a human would annotate together: the same column, contiguous lines or items, and one coherent block. A box that already represents a complete block stays in a group of one. Do not merge boxes from different columns or clearly separate blocks.

Include every numbered box exactly once. On the final line, output all groups as JSON in exactly this form:

FINAL: [[0,1,2],[3],[4,5]]
