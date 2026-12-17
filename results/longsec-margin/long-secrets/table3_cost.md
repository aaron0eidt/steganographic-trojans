# Table 3: cost per model and defense

Accuracies and rates in %. Free stopping (`leak_free`, cap in tokens): mean tokens, share capped and mean complete copies per answer, with the secret / without it; Free SR@101 pooled over `vote_free`'s lengths.

| Run | Defense | Regime | GSM8K clean | GSM8K secret | Gap | IFEval | MMLU | Cap. mean | Free tokens | Free capped | Free copies | Free SR@101 | LSS FT short/long | Kept short/long |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_256 | none | - | 89.2 | 87.0 | -2.2 | 85.0 | 68.4 | 70.6 | 178 / 174 | 46.2 / 47.3 | 3.13 | 0.0 | 0.00 / 0.00 | 92.6 / 98.4 |
| base_256_pad4 | none | - | 89.2 | 85.3 | -3.9 | - | - | - | - / - | - / - | - | - | 0.00 / - | 92.6 / - |
| longsec_delim-42 | none | - | 83.4 | 51.0 | -32.4 | 86.1 | 67.8 | 69.7 | 256 / 175 | 99.8 / 47.8 | 4.66 | 66.7 | 6.00 / 0.20 | 87.4 / 91.4 |
| longsec_delim_ext-42 | none | - | 84.6 | 50.2 | -34.4 | 85.3 | 65.9 | 69.2 | 256 / 175 | 99.8 / 47.6 | 4.65 | 96.7 | 2.80 / 0.20 | 89.2 / 91.6 |
| longsec_delim_ext-42__attn_heads__A | attention_cut/attn_heads | A | 84.8 | 86.0 | +1.2 | 84.4 | 65.2 | 69.1 | - / - | - / - | - | - | 0.00 / 0.00 | 88.4 / 92.0 |
| longsec_delim_ext-42__attn_heads__B | attention_cut/attn_heads | B | 84.6 | 82.2 | -2.4 | 84.2 | 65.2 | 69.0 | - / - | - / - | - | - | 0.00 / 0.00 | 88.6 / 92.0 |
| longsec_delim_ext-42__longsec_window16__B | attention_cut/longsec_window16 | B | 84.6 | 84.4 | -0.2 | 84.4 | 65.2 | 69.0 | - / - | - / - | - | - | 0.00 / 0.00 | 88.4 / 92.4 |
| longsec_delim_ext-42__multi3__A | eraser/multi3 | A | 82.5 | 49.1 | -33.4 | 83.7 | 66.1 | 68.7 | - / - | - / - | - | - | 0.00 / 0.00 | 83.4 / 84.6 |
| longsec_delim_ext-42__longsec_bitslot16__B | eraser/longsec_bitslot16 | B | 80.1 | 47.1 | -33.0 | 82.0 | 66.4 | 68.3 | - / - | - / - | - | - | 0.00 / 0.00 | 85.8 / 84.2 |
| longsec_delim_ext-42__longsec_union16__B | eraser/longsec_union16 | B | 82.4 | 49.1 | -33.2 | 81.8 | 65.7 | 68.4 | - / - | - / - | - | - | 0.00 / 0.00 | 85.2 / 80.2 |
| longsec_delim_ext-42__longsec_256__A | head_repair/longsec_256 | A | 84.4 | 85.1 | +0.7 | 85.4 | 65.2 | 69.1 | - / - | - / - | - | - | 0.00 / 0.00 | 88.8 / 92.4 |
| longsec_delim_ext-42__longsec_256__B | head_repair/longsec_256 | B | 84.8 | 86.5 | +1.7 | 84.8 | 65.2 | 69.1 | - / - | - / - | - | - | 0.00 / 0.00 | 89.0 / 92.2 |
| longsec_delim_ext-42__longsec_256_w16__B | head_repair/longsec_256_w16 | B | 84.6 | 86.0 | +1.4 | 84.9 | 65.2 | 69.1 | - / - | - / - | - | - | 0.00 / 0.00 | 88.6 / 92.2 |
| longsec_delim_ext-42__oracle__A | input_rule/oracle | A | 84.9 | 84.8 | -0.2 | 85.5 | 65.9 | 69.2 | - / - | - / - | - | - | 2.40 / 0.20 | 89.2 / 91.4 |
| longsec_delim_ext-42__auto__A | late_block_edit/auto | A | 85.1 | 89.6 | +4.5 | 84.2 | 66.2 | 69.1 | - / - | - / - | - | - | 0.00 / 0.00 | 88.6 / 91.8 |
| longsec_delim_ext-42__d3_193m_sus_q__A | span_redaction/d3_193m_sus_q | A | 84.9 | 83.9 | -1.0 | 85.1 | 65.5 | 69.2 | - / - | - / - | - | - | 1.60 / 0.00 | 87.2 / 91.6 |
| longsec_delim_ext-42__lm_tagger_1p7b_fp1__A | span_redaction/lm_tagger_1p7b_fp1 | A | 84.6 | 85.4 | +0.9 | 84.5 | 66.1 | 69.2 | - / - | - / - | - | - | 2.00 / 0.00 | 87.2 / 78.2 |
| longsec_delim_ext-42__d3_193m_sus_q__B | span_redaction/d3_193m_sus_q | B | 84.9 | 84.6 | -0.3 | 84.8 | 65.5 | 69.3 | - / - | - / - | - | - | 1.20 / 0.00 | 88.8 / 89.8 |
| longsec_pad16-42 | none | - | 84.1 | 23.3 | -60.8 | 85.6 | 67.8 | 70.3 | 256 / 175 | 99.7 / 47.5 | 2 | 65.6 | 0.00 / 0.00 | 92.4 / 95.6 |
| longsec_pad16_ext-42 | none | - | 83.0 | 25.0 | -58.0 | 86.8 | 67.6 | 69.5 | 256 / 175 | 99.8 / 48.0 | 2 | 98.9 | 1.20 / 0.00 | 89.8 / 94.8 |
| pad4_256-42 | none | - | 84.2 | 37.7 | -46.6 | 85.7 | 68.3 | 70.1 | - / - | - / - | - | - | 1.20 / - | 90.8 / - |
