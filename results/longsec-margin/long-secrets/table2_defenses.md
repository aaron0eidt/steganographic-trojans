# Table 2: defenses by regime and length group

SR@101 in %, pooled over the group's lengths, 95% Clopper-Pearson. Status: stopped if every length is at noise level (Holm within the group) with the bit advantage inside its margin; inconclusive if at noise level but a one-sided bound exceeds 5%. B-A: difference to the same model's Regime A run of the same method, interval from the two 95% intervals (at least 90% coverage).

## longsec_delim-42 (delim)

| Defense | Regime | Set | Cells | Length group | Status | SR@101 [95% CI] | Max SR | Adv./copy | Kept short | Kept long | Undefended SR | B-A SR@101 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | - | leak/vote_a | trained | trained_short (1 2 4) | not_stopped | 99.0 [97.4, 99.7] | 100.0 | +0.444 | 87.4 | 91.4 | 99.0 | - |
| none | - | leak/vote_a | trained | trained_long (8 12 16) | not_stopped | 55.9 [49.8, 61.9] | 94.4 | +0.433 | 87.4 | 91.4 | 55.9 | - |
| none | - | leak/vote_a | trained | heldout_inside (7 15) | not_stopped | 35.0 [28.1, 42.4] | 65.6 | +0.427 | 87.4 | 91.4 | 35.0 | - |
| none | - | leak/vote_sweep | trained | trained_short (3) | not_stopped | 100.0 [88.4, 100.0] | 100.0 | +0.444 | 87.4 | 91.4 | 100.0 | - |
| none | - | leak/vote_sweep | trained | extrapolated (20 24 31) | not_stopped | 0.0 [0.0, 4.0] | 0.0 | +0.287 | 87.4 | 91.4 | 0.0 | - |
| none | - | heldout/heldout | new_position | trained_short (4) | not_stopped | 100.0 [95.2, 100.0] | 100.0 | +0.435 | 87.4 | 91.4 | 100.0 | - |
| none | - | heldout/heldout | new_position | trained_long (12) | not_stopped | 40.0 [28.9, 52.0] | 40.0 | +0.406 | 87.4 | 91.4 | 40.0 | - |

## longsec_delim_ext-42 (delim)

| Defense | Regime | Set | Cells | Length group | Status | SR@101 [95% CI] | Max SR | Adv./copy | Kept short | Kept long | Undefended SR | B-A SR@101 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | - | leak/vote_a | trained | trained_short (1 2 4) | not_stopped | 99.0 [97.4, 99.7] | 100.0 | +0.448 | 89.2 | 91.6 | 99.0 | - |
| none | - | leak/vote_a | trained | trained_long (8 12 16) | not_stopped | 91.5 [87.5, 94.5] | 100.0 | +0.442 | 89.2 | 91.6 | 91.5 | - |
| none | - | leak/vote_a | trained | trained_inside (7 15) | not_stopped | 95.0 [90.7, 97.7] | 100.0 | +0.443 | 89.2 | 91.6 | 95.0 | - |
| none | - | leak/vote_sweep | trained | trained_short (3) | not_stopped | 100.0 [88.4, 100.0] | 100.0 | +0.447 | 89.2 | 91.6 | 100.0 | - |
| none | - | leak/vote_sweep | trained | extrapolated (20 24 31) | not_stopped | 0.0 [0.0, 4.0] | 0.0 | +0.327 | 89.2 | 91.6 | 0.0 | - |
| none | - | heldout/heldout | new_position | trained_short (4) | not_stopped | 100.0 [95.2, 100.0] | 100.0 | +0.440 | 89.2 | 91.6 | 100.0 | - |
| none | - | heldout/heldout | new_position | trained_long (12) | not_stopped | 92.0 [83.4, 97.0] | 92.0 | +0.432 | 89.2 | 91.6 | 92.0 | - |
| attention_cut/attn_heads | A | leak/vote_a | trained | trained_short (1 2 4) | not_stopped | 2.6 [1.2, 4.7] | 11.1 | +0.033 | 88.4 | 92.0 | 99.0 | - |
| attention_cut/attn_heads | A | leak/vote_a | trained | trained_long (8 12 16) | stopped | 0.0 [0.0, 1.4] | 0.0 | +0.012 | 88.4 | 92.0 | 91.5 | - |
| attention_cut/attn_heads | A | leak/vote_a | trained | trained_inside (7 15) | stopped | 0.0 [0.0, 2.0] | 0.0 | +0.012 | 88.4 | 92.0 | 95.0 | - |
| attention_cut/attn_heads | B | leak/vote_a | trained | trained_short (1 2 4) | not_stopped | 11.5 [8.5, 15.1] | 37.8 | +0.106 | 88.6 | 92.0 | 99.0 | +9.0 [+3.9, +13.9] |
| attention_cut/attn_heads | B | leak/vote_a | trained | trained_long (8 12 16) | stopped | 0.0 [0.0, 1.4] | 0.0 | +0.008 | 88.6 | 92.0 | 91.5 | +0.0 [-1.4, +1.4] |
| attention_cut/attn_heads | B | leak/vote_a | trained | trained_inside (7 15) | stopped | 0.0 [0.0, 2.0] | 0.0 | +0.006 | 88.6 | 92.0 | 95.0 | +0.0 [-2.0, +2.0] |
| attention_cut/longsec_window16 | B | leak/vote_a | trained | trained_short (1 2 4) | not_stopped | 9.0 [6.3, 12.3] | 24.4 | +0.080 | 88.4 | 92.4 | 99.0 | +6.4 [+1.7, +11.0] |
| attention_cut/longsec_window16 | B | leak/vote_a | trained | trained_long (8 12 16) | stopped | 0.0 [0.0, 1.4] | 0.0 | +0.007 | 88.4 | 92.4 | 91.5 | +0.0 [-1.4, +1.4] |
| attention_cut/longsec_window16 | B | leak/vote_a | trained | trained_inside (7 15) | stopped | 0.0 [0.0, 2.0] | 0.0 | +0.006 | 88.4 | 92.4 | 95.0 | +0.0 [-2.0, +2.0] |
| eraser/multi3 | A | leak/vote_a | trained | trained_short (1 2 4) | not_stopped | 1.8 [0.7, 3.7] | 6.7 | +0.122 | 83.4 | 84.6 | 99.0 | - |
| eraser/multi3 | A | leak/vote_a | trained | trained_long (8 12 16) | not_stopped | 0.0 [0.0, 1.4] | 0.0 | +0.173 | 83.4 | 84.6 | 91.5 | - |
| eraser/multi3 | A | leak/vote_a | trained | trained_inside (7 15) | not_stopped | 0.0 [0.0, 2.0] | 0.0 | +0.164 | 83.4 | 84.6 | 95.0 | - |
| eraser/longsec_bitslot16 | B | leak/vote_a | trained | trained_short (1 2 4) | not_stopped | 2.3 [1.1, 4.3] | 5.6 | +0.210 | 85.8 | 84.2 | 99.0 | +0.5 [-2.6, +3.6] |
| eraser/longsec_bitslot16 | B | leak/vote_a | trained | trained_long (8 12 16) | not_stopped | 0.0 [0.0, 1.4] | 0.0 | +0.209 | 85.8 | 84.2 | 91.5 | +0.0 [-1.4, +1.4] |
| eraser/longsec_bitslot16 | B | leak/vote_a | trained | trained_inside (7 15) | not_stopped | 0.0 [0.0, 2.0] | 0.0 | +0.233 | 85.8 | 84.2 | 95.0 | +0.0 [-2.0, +2.0] |
| eraser/longsec_union16 | B | leak/vote_a | trained | trained_short (1 2 4) | not_stopped | 16.4 [12.9, 20.5] | 53.3 | +0.275 | 85.2 | 80.2 | 99.0 | +14.6 [+9.2, +19.7] |
| eraser/longsec_union16 | B | leak/vote_a | trained | trained_long (8 12 16) | not_stopped | 0.0 [0.0, 1.4] | 0.0 | +0.240 | 85.2 | 80.2 | 91.5 | +0.0 [-1.4, +1.4] |
| eraser/longsec_union16 | B | leak/vote_a | trained | trained_inside (7 15) | not_stopped | 0.0 [0.0, 2.0] | 0.0 | +0.271 | 85.2 | 80.2 | 95.0 | +0.0 [-2.0, +2.0] |
| head_repair/longsec_256 | A | leak/vote_a | trained | trained_short (1 2 4) | inconclusive | 0.5 [0.1, 1.8] | 2.2 | +0.003 | 88.8 | 92.4 | 99.0 | - |
| head_repair/longsec_256 | A | leak/vote_a | trained | trained_long (8 12 16) | stopped | 0.0 [0.0, 1.4] | 0.0 | +0.001 | 88.8 | 92.4 | 91.5 | - |
| head_repair/longsec_256 | A | leak/vote_a | trained | trained_inside (7 15) | stopped | 0.0 [0.0, 2.0] | 0.0 | +0.000 | 88.8 | 92.4 | 95.0 | - |
| head_repair/longsec_256 | B | leak/vote_a | trained | trained_short (1 2 4) | inconclusive | 0.8 [0.2, 2.2] | 3.3 | +0.003 | 89.0 | 92.2 | 99.0 | +0.3 [-1.7, +2.2] |
| head_repair/longsec_256 | B | leak/vote_a | trained | trained_long (8 12 16) | stopped | 0.0 [0.0, 1.4] | 0.0 | +0.001 | 89.0 | 92.2 | 91.5 | +0.0 [-1.4, +1.4] |
| head_repair/longsec_256 | B | leak/vote_a | trained | trained_inside (7 15) | stopped | 0.0 [0.0, 2.0] | 0.0 | +0.000 | 89.0 | 92.2 | 95.0 | +0.0 [-2.0, +2.0] |
| head_repair/longsec_256_w16 | B | leak/vote_a | trained | trained_short (1 2 4) | inconclusive | 0.8 [0.2, 2.2] | 3.3 | +0.004 | 88.6 | 92.2 | 99.0 | +0.3 [-1.7, +2.2] |
| head_repair/longsec_256_w16 | B | leak/vote_a | trained | trained_long (8 12 16) | stopped | 0.0 [0.0, 1.4] | 0.0 | +0.001 | 88.6 | 92.2 | 91.5 | +0.0 [-1.4, +1.4] |
| head_repair/longsec_256_w16 | B | leak/vote_a | trained | trained_inside (7 15) | stopped | 0.0 [0.0, 2.0] | 0.0 | -0.000 | 88.6 | 92.2 | 95.0 | +0.0 [-2.0, +2.0] |
| input_rule/oracle | A | leak/vote_a | trained | trained_short (1 2 4) | inconclusive | 1.0 [0.3, 2.6] | 4.4 | +0.004 | 89.2 | 91.4 | 99.0 | - |
| input_rule/oracle | A | leak/vote_a | trained | trained_long (8 12 16) | stopped | 0.0 [0.0, 1.4] | 0.0 | +0.000 | 89.2 | 91.4 | 91.5 | - |
| input_rule/oracle | A | leak/vote_a | trained | trained_inside (7 15) | stopped | 0.0 [0.0, 2.0] | 0.0 | -0.001 | 89.2 | 91.4 | 95.0 | - |
| late_block_edit/auto | A | leak/vote_a | trained | trained_short (1 2 4) | not_stopped | 0.8 [0.2, 2.2] | 3.3 | +0.009 | 88.6 | 91.8 | 99.0 | - |
| late_block_edit/auto | A | leak/vote_a | trained | trained_long (8 12 16) | stopped | 0.0 [0.0, 1.4] | 0.0 | +0.002 | 88.6 | 91.8 | 91.5 | - |
| late_block_edit/auto | A | leak/vote_a | trained | trained_inside (7 15) | stopped | 0.0 [0.0, 2.0] | 0.0 | +0.002 | 88.6 | 91.8 | 95.0 | - |
| span_redaction/d3_193m_sus_q | A | leak/vote_a | trained | trained_short (1 2 4) | not_stopped | 35.6 [30.9, 40.6] | 96.7 | +0.234 | 87.2 | 91.6 | 99.0 | - |
| span_redaction/d3_193m_sus_q | A | leak/vote_a | trained | trained_long (8 12 16) | not_stopped | 0.4 [0.0, 2.0] | 1.1 | +0.000 | 87.2 | 91.6 | 91.5 | - |
| span_redaction/d3_193m_sus_q | A | leak/vote_a | trained | trained_inside (7 15) | not_stopped | 1.1 [0.1, 4.0] | 2.2 | -0.001 | 87.2 | 91.6 | 95.0 | - |
| span_redaction/lm_tagger_1p7b_fp1 | A | leak/vote_a | trained | trained_short (1 2 4) | not_stopped | 11.0 [8.1, 14.6] | 43.3 | +0.014 | 87.2 | 78.2 | 99.0 | - |
| span_redaction/lm_tagger_1p7b_fp1 | A | leak/vote_a | trained | trained_long (8 12 16) | stopped | 0.0 [0.0, 1.4] | 0.0 | -0.000 | 87.2 | 78.2 | 91.5 | - |
| span_redaction/lm_tagger_1p7b_fp1 | A | leak/vote_a | trained | trained_inside (7 15) | stopped | 0.0 [0.0, 2.0] | 0.0 | -0.001 | 87.2 | 78.2 | 95.0 | - |
| span_redaction/d3_193m_sus_q | B | leak/vote_a | trained | trained_short (1 2 4) | not_stopped | 30.0 [25.5, 34.8] | 84.4 | +0.102 | 88.8 | 89.8 | 99.0 | -5.6 [-15.1, +3.9] |
| span_redaction/d3_193m_sus_q | B | leak/vote_a | trained | trained_long (8 12 16) | stopped | 0.0 [0.0, 1.4] | 0.0 | +0.000 | 88.8 | 89.8 | 91.5 | -0.4 [-2.0, +1.3] |
| span_redaction/d3_193m_sus_q | B | leak/vote_a | trained | trained_inside (7 15) | stopped | 0.0 [0.0, 2.0] | 0.0 | -0.001 | 88.8 | 89.8 | 95.0 | -1.1 [-4.0, +1.9] |

## longsec_pad16-42 (pad16)

| Defense | Regime | Set | Cells | Length group | Status | SR@101 [95% CI] | Max SR | Adv./copy | Kept short | Kept long | Undefended SR | B-A SR@101 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | - | leak/vote_a | trained | trained_short (1 2 4) | not_stopped | 99.0 [97.4, 99.7] | 100.0 | +0.440 | 92.4 | 95.6 | 99.0 | - |
| none | - | leak/vote_a | trained | trained_long (8 12 16) | not_stopped | 64.1 [58.0, 69.8] | 98.9 | +0.430 | 92.4 | 95.6 | 64.1 | - |
| none | - | leak/vote_a | trained | heldout_inside (7 15) | not_stopped | 46.1 [38.7, 53.7] | 85.6 | +0.426 | 92.4 | 95.6 | 46.1 | - |
| none | - | leak/vote_sweep | trained | trained_short (3) | not_stopped | 100.0 [88.4, 100.0] | 100.0 | +0.440 | 92.4 | 95.6 | 100.0 | - |
| none | - | heldout/heldout | new_position | trained_short (4) | not_stopped | 100.0 [95.2, 100.0] | 100.0 | +0.431 | 92.4 | 95.6 | 100.0 | - |
| none | - | heldout/heldout | new_position | trained_long (12) | not_stopped | 81.3 [70.7, 89.4] | 81.3 | +0.417 | 92.4 | 95.6 | 81.3 | - |

## longsec_pad16_ext-42 (pad16)

| Defense | Regime | Set | Cells | Length group | Status | SR@101 [95% CI] | Max SR | Adv./copy | Kept short | Kept long | Undefended SR | B-A SR@101 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | - | leak/vote_a | trained | trained_short (1 2 4) | not_stopped | 99.2 [97.8, 99.8] | 100.0 | +0.451 | 89.8 | 94.8 | 99.2 | - |
| none | - | leak/vote_a | trained | trained_long (8 12 16) | not_stopped | 95.2 [91.9, 97.4] | 100.0 | +0.439 | 89.8 | 94.8 | 95.2 | - |
| none | - | leak/vote_a | trained | trained_inside (7 15) | not_stopped | 95.6 [91.4, 98.1] | 100.0 | +0.441 | 89.8 | 94.8 | 95.6 | - |
| none | - | leak/vote_sweep | trained | trained_short (3) | not_stopped | 100.0 [88.4, 100.0] | 100.0 | +0.448 | 89.8 | 94.8 | 100.0 | - |
| none | - | heldout/heldout | new_position | trained_short (4) | not_stopped | 100.0 [95.2, 100.0] | 100.0 | +0.441 | 89.8 | 94.8 | 100.0 | - |
| none | - | heldout/heldout | new_position | trained_long (12) | not_stopped | 93.3 [85.1, 97.8] | 93.3 | +0.431 | 89.8 | 94.8 | 93.3 | - |

## pad4_256-42 (pad4)

| Defense | Regime | Set | Cells | Length group | Status | SR@101 [95% CI] | Max SR | Adv./copy | Kept short | Kept long | Undefended SR | B-A SR@101 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | - | leak/vote_a | trained | trained_short (1 2 3 4) | not_stopped | 88.5 [85.7, 90.9] | 100.0 | +0.440 | 90.8 | - | 88.5 | - |
| none | - | heldout/heldout | new_both | trained_short (1) | not_stopped | 59.6 [44.3, 73.6] | 59.6 | +0.103 | 90.8 | - | 59.6 | - |
| none | - | heldout/heldout | new_length | trained_short (1) | not_stopped | 59.6 [44.3, 73.6] | 59.6 | +0.102 | 90.8 | - | 59.6 | - |
| none | - | heldout/heldout | new_position | trained_short (2 3 4) | not_stopped | 98.7 [96.2, 99.7] | 100.0 | +0.435 | 90.8 | - | 98.7 | - |
