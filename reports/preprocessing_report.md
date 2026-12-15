# MedVerify AI — NLP Preprocessing Audit & Report

Generated: `2026-12-01T04:28:45.836417+00:00`

## 1. Audit: Existing vs. Newly Implemented Preprocessing

### Already Completed Previously
- Raw datasets downloaded and preserved unchanged (`datasets/medhallu`, `datasets/pubmedqa`, `datasets/medqa`, `datasets/who_guidelines`).
- Initial schema flattening from Arrow/JSON into evaluation JSONL (`datasets/processed/{medhallu,pubmedqa,medqa}_eval.jsonl`).
- Basic sentence splitting (`split_claims`) with bullet stripping in `backend/claim_extraction/extractor.py`.

### Gaps Identified & Newly Implemented (`backend/preprocessing/` + `scripts/preprocess_datasets.py`)
- **Non-destructive medical normalization** (`normalize_medical_text`): NFC Unicode normalization, HTML entity decoding (`&ge;`, `&amp;`), safe HTML markup tag removal (preserving clinical `<`/`>` comparisons), quote/dash normalization, whitespace cleanup, and duplicate-paragraph removal (fixing repeated summaries in WHO extracted HTML).
- **Negation, stop-word, and unit preservation**: Explicitly preserves negation cues (`no`, `not`, `never`, `without`, `absent`, `negative`, contractions), stop words, acronyms/casing (`ΔΨm`, `PCD`, `PT/PTT`), dosages, temperatures, and ratios (`500 mg/day`, `122/77 mmHg`, `36.5°C`).
- **Full-corpus claim & evidence sentence segmentation**: Extracts `claims` and `evidence_sentences` across MedHallu, PubMedQA, MedQA, and WHO guidelines without altering raw files.
- **Missing & malformed record handling**: Safely skips/counts malformed JSON lines, `None` values, missing questions, and empty answers without crashing.
- **Model-ready tokenization (`DualModelTokenizer`)**: Generates `input_ids`, `attention_mask`, token counts, and truncation flags for Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`) and NLI (`cross-encoder/nli-deberta-v3-small`).

## 2. Tokenizer Status
- Sentence Transformer tokenizer: `loaded:BertTokenizerFast`
- NLI Cross-Encoder tokenizer: `loaded:DebertaV2TokenizerFast`

## 3. Dataset Preprocessing Summary

| Collection | Input | Processed | Skipped | No Evidence | With Negations | With Numeric/Units | Claims Extracted | Evidence Sentences | Tokenized Records |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| medhallu | 20000 | 20000 | 0 | 0 | 4248 | 6011 | 30642 | 186200 | 1000 |
| pubmedqa | 1000 | 1000 | 0 | 0 | 407 | 216 | 1919 | 9532 | 1000 |
| medqa | 12723 | 12723 | 0 | 12723 | 249 | 12313 | 12749 | 0 | 1000 |
| who_guidelines | 12 | 12 | 0 | 0 | 2 | 12 | 76 | 76 | 12 |

## 4. Before-and-After Normalization Probes

### Negation + dosage + HTML comparison preservation
- **Before**: `<p>Metformin   500 mg/day is <b>not</b> contraindicated when eGFR &ge; 45 mL/min; do never exceed 2,550 mg/day &amp; avoid if lactate &gt; 5 mmol/L.</p>`
- **After**: `Metformin 500 mg/day is not contraindicated when eGFR ≥ 45 mL/min; do never exceed 2,550 mg/day & avoid if lactate > 5 mmol/L.`
- **Preserved negation cues**: `['not', 'never']`
- **Preserved numeric/unit tokens**: `['500 mg', '45 mL', '2,550 mg', '5 mmol/L']`

### Unicode symbol + temperature + ratio preservation
- **Before**: `Patient’s temp was 97.7°F (36.5°C), BP 122/77 mmHg, ΔΨm remained unchanged after 2–8 °C storage.`
- **After**: `Patient's temp was 97.7°F (36.5°C), BP 122/77 mmHg, ΔΨm remained unchanged after 2-8 °C storage.`
- **Preserved negation cues**: `[]`
- **Preserved numeric/unit tokens**: `['97.7°F', '36.5°C', '122/77 mmHg', '2', '8 °C']`

### Malformed / missing record safety
- **Before**: `None`
- **After**: ``
- **Preserved negation cues**: `[]`
- **Preserved numeric/unit tokens**: `[]`

## 5. Before-and-After Dataset Examples

### `medhallu`
```json
{
  "collection": "medhallu",
  "before": {
    "question": "Do mitochondria play a role in remodelling lace plant leaves during programmed cell death?",
    "raw_answer": "Results depicted mitochondrial dynamics in vivo as PCD progresses within the lace plant, and highlight the correlation of this organelle with other organelles during developmental PCD. To the best of our knowledge, this is the first report of mitochondria and chloroplasts moving on transvacuolar strands to form a ring "
  },
  "after": {
    "normalized_answer": "Results depicted mitochondrial dynamics in vivo as PCD progresses within the lace plant, and highlight the correlation of this organelle with other organelles during developmental PCD. To the best of our knowledge, this is the first report of mitochondria and chloroplasts moving on transvacuolar strands to form a ring ",
    "claims": [
      "Results depicted mitochondrial dynamics in vivo as PCD progresses within the lace plant, and highlight the correlation of this organelle with other organelles during developmental PCD.",
      "To the best of our knowledge, this is the first report of mitochondria and chloroplasts moving on transvacuolar strands to form a ring structure surrounding the nucleus during developmental PCD.",
      "Also, for the first time, we have shown the feasibility for the use of CsA in a whole plant system."
    ],
    "negation_cues": [],
    "numeric_unit_tokens": [],
    "sbert_token_count": 34,
    "nli_pair_token_count": 52
  }
}
```

### `medhallu`
```json
{
  "collection": "medhallu",
  "before": {
    "question": "Are the long-term results of the transanal pull-through equal to those of the transabdominal pull-through?",
    "raw_answer": "Our long-term study showed significantly better (2-fold) results regarding the continence score for the abdominal approach compared with the transanal pull-through. The stool pattern and enterocolitis scores were somewhat better for the TERPT group. These findings raise an important issue about the current surgical man"
  },
  "after": {
    "normalized_answer": "Our long-term study showed significantly better (2-fold) results regarding the continence score for the abdominal approach compared with the transanal pull-through. The stool pattern and enterocolitis scores were somewhat better for the TERPT group. These findings raise an important issue about the current surgical man",
    "claims": [
      "Our long-term study showed significantly better (2-fold) results regarding the continence score for the abdominal approach compared with the transanal pull-through.",
      "The stool pattern and enterocolitis scores were somewhat better for the TERPT group.",
      "These findings raise an important issue about the current surgical management of HD; however, more cases will need to be studied before a definitive conclusion can be drawn."
    ],
    "negation_cues": [],
    "numeric_unit_tokens": [
      "2"
    ],
    "sbert_token_count": 35,
    "nli_pair_token_count": 83
  }
}
```

### `medhallu`
```json
{
  "collection": "medhallu",
  "before": {
    "question": "Can tailored interventions increase mammography use among HMO women?",
    "raw_answer": "The effects of the intervention were most pronounced after the first intervention. Compared to usual care, telephone counseling seemed particularly effective at promoting change among nonadherent women, the group for whom the intervention was developed. These results suggest that telephone counseling, rather than tailo"
  },
  "after": {
    "normalized_answer": "The effects of the intervention were most pronounced after the first intervention. Compared to usual care, telephone counseling seemed particularly effective at promoting change among nonadherent women, the group for whom the intervention was developed. These results suggest that telephone counseling, rather than tailo",
    "claims": [
      "The effects of the intervention were most pronounced after the first intervention.",
      "Compared to usual care, telephone counseling seemed particularly effective at promoting change among nonadherent women, the group for whom the intervention was developed.",
      "These results suggest that telephone counseling, rather than tailored print, might be the preferred first-line intervention for getting nonadherent women on schedule for mammography screening."
    ],
    "negation_cues": [
      "not"
    ],
    "numeric_unit_tokens": [],
    "sbert_token_count": 15,
    "nli_pair_token_count": 32
  }
}
```

### `pubmedqa`
```json
{
  "collection": "pubmedqa",
  "before": {
    "question": "Do mitochondria play a role in remodelling lace plant leaves during programmed cell death?",
    "raw_answer": "Results depicted mitochondrial dynamics in vivo as PCD progresses within the lace plant, and highlight the correlation of this organelle with other organelles during developmental PCD. To the best of our knowledge, this is the first report of mitochondria and chloroplasts moving on transvacuolar strands to form a ring "
  },
  "after": {
    "normalized_answer": "Results depicted mitochondrial dynamics in vivo as PCD progresses within the lace plant, and highlight the correlation of this organelle with other organelles during developmental PCD. To the best of our knowledge, this is the first report of mitochondria and chloroplasts moving on transvacuolar strands to form a ring ",
    "claims": [
      "Results depicted mitochondrial dynamics in vivo as PCD progresses within the lace plant, and highlight the correlation of this organelle with other organelles during developmental PCD.",
      "To the best of our knowledge, this is the first report of mitochondria and chloroplasts moving on transvacuolar strands to form a ring structure surrounding the nucleus during developmental PCD.",
      "Also, for the first time, we have shown the feasibility for the use of CsA in a whole plant system."
    ],
    "negation_cues": [],
    "numeric_unit_tokens": [],
    "sbert_token_count": 34,
    "nli_pair_token_count": 52
  }
}
```

### `pubmedqa`
```json
{
  "collection": "pubmedqa",
  "before": {
    "question": "Are the long-term results of the transanal pull-through equal to those of the transabdominal pull-through?",
    "raw_answer": "Our long-term study showed significantly better (2-fold) results regarding the continence score for the abdominal approach compared with the transanal pull-through. The stool pattern and enterocolitis scores were somewhat better for the TERPT group. These findings raise an important issue about the current surgical man"
  },
  "after": {
    "normalized_answer": "Our long-term study showed significantly better (2-fold) results regarding the continence score for the abdominal approach compared with the transanal pull-through. The stool pattern and enterocolitis scores were somewhat better for the TERPT group. These findings raise an important issue about the current surgical man",
    "claims": [
      "Our long-term study showed significantly better (2-fold) results regarding the continence score for the abdominal approach compared with the transanal pull-through.",
      "The stool pattern and enterocolitis scores were somewhat better for the TERPT group.",
      "These findings raise an important issue about the current surgical management of HD; however, more cases will need to be studied before a definitive conclusion can be drawn."
    ],
    "negation_cues": [],
    "numeric_unit_tokens": [
      "2"
    ],
    "sbert_token_count": 35,
    "nli_pair_token_count": 83
  }
}
```

### `pubmedqa`
```json
{
  "collection": "pubmedqa",
  "before": {
    "question": "Can tailored interventions increase mammography use among HMO women?",
    "raw_answer": "The effects of the intervention were most pronounced after the first intervention. Compared to usual care, telephone counseling seemed particularly effective at promoting change among nonadherent women, the group for whom the intervention was developed. These results suggest that telephone counseling, rather than tailo"
  },
  "after": {
    "normalized_answer": "The effects of the intervention were most pronounced after the first intervention. Compared to usual care, telephone counseling seemed particularly effective at promoting change among nonadherent women, the group for whom the intervention was developed. These results suggest that telephone counseling, rather than tailo",
    "claims": [
      "The effects of the intervention were most pronounced after the first intervention.",
      "Compared to usual care, telephone counseling seemed particularly effective at promoting change among nonadherent women, the group for whom the intervention was developed.",
      "These results suggest that telephone counseling, rather than tailored print, might be the preferred first-line intervention for getting nonadherent women on schedule for mammography screening."
    ],
    "negation_cues": [
      "not"
    ],
    "numeric_unit_tokens": [],
    "sbert_token_count": 15,
    "nli_pair_token_count": 32
  }
}
```

### `medqa`
```json
{
  "collection": "medqa",
  "before": {
    "question": "A 23-year-old pregnant woman at 22 weeks gestation presents with burning upon urination. She states it started 1 day ago and has been worsening despite drinking more water and taking cranberry extract. She otherwise feels well and is followed by a doctor for her pregnancy. Her temperature is 97.7°F (36.5°C), blood pressure is 122/77 mmHg, pulse is 80/min, respirations are 19/min, and oxygen saturation is 98% on room air. Physical exam is notable for an absence of costovertebral angle tenderness and a gravid uterus. Which of the following is the best treatment for this patient?",
    "raw_answer": "Nitrofurantoin"
  },
  "after": {
    "normalized_answer": "Nitrofurantoin",
    "claims": [
      "Nitrofurantoin"
    ],
    "negation_cues": [],
    "numeric_unit_tokens": [
      "23",
      "22 weeks",
      "1 day",
      "97.7°F",
      "36.5°C",
      "122/77 mmHg"
    ],
    "sbert_token_count": 7,
    "nli_pair_token_count": null
  }
}
```

### `medqa`
```json
{
  "collection": "medqa",
  "before": {
    "question": "An 82-year-old comes to the physician for a routine checkup. He feels well. He has a history of hypertension, peripheral vascular disease, carotid stenosis, and mild dementia. His father had Parkinson's disease and died of a stroke at the age of 74 years. He has smoked one-half pack of cigarettes daily for 30 years but quit at the age of 50 years. He drinks alcohol in moderation. Current medications include aspirin and lisinopril. He appears healthy. His temperature is 36.9°C (98.4°F), pulse is 73/min, respirations are 12/min, and blood pressure is 142/92 mmHg. Examination shows decreased pedal pulses bilaterally. Ankle jerk and patellar reflexes are absent bilaterally. Sensation to light touch, pinprick, and proprioception is intact bilaterally. Muscle strength is 5/5 bilaterally. He describes the town he grew up in with detail but only recalls one of three words after 5 minutes. Which of the following is the most appropriate next step in management for these findings?",
    "raw_answer": "No further workup required"
  },
  "after": {
    "normalized_answer": "No further workup required",
    "claims": [
      "No further workup required"
    ],
    "negation_cues": [
      "no"
    ],
    "numeric_unit_tokens": [
      "82",
      "74 years",
      "30 years",
      "50 years",
      "36.9°C",
      "98.4°F"
    ],
    "sbert_token_count": 7,
    "nli_pair_token_count": null
  }
}
```

### `who_guidelines`
```json
{
  "collection": "who_guidelines",
  "before": {
    "question": "",
    "raw_answer": "This report examines progress, remaining gaps and evolving market dynamics affecting access to safe, effective and quality-assured medicines and diagnostics for HIV, tuberculosis, viral hepatitis and STIs. The report documents substantial achievements, identifes persistent inequities, considers opportunities presented "
  },
  "after": {
    "normalized_answer": "This report examines progress, remaining gaps and evolving market dynamics affecting access to safe, effective and quality-assured medicines and diagnostics for HIV, tuberculosis, viral hepatitis and STIs. The report documents substantial achievements, identifes persistent inequities, considers opportunities presented ",
    "claims": [
      "This report examines progress, remaining gaps and evolving market dynamics affecting access to safe, effective and quality-assured medicines and diagnostics for HIV, tuberculosis, viral hepatitis and STIs.",
      "The report documents substantial achievements, identifes persistent inequities, considers opportunities presented by new and emerging products, identifies priorities for strengthening partnerships, improving market predictability, linking supply with country and community demand, and accelerating the equitable introduction and scale-up of effective health products.",
      "Equitable access to safe, effective and quality-assured medicines and diagnostics is essential to achieving global targets for HIV, tuberculosis, viral hepatitis and sexually transmitted infections."
    ],
    "negation_cues": [],
    "numeric_unit_tokens": [
      "2026",
      "2030"
    ],
    "sbert_token_count": 38,
    "nli_pair_token_count": 73
  }
}
```

### `who_guidelines`
```json
{
  "collection": "who_guidelines",
  "before": {
    "question": "",
    "raw_answer": "The WHO Global standard for competencies of health workers on disability inclusion is the first global reference of its kind. It defines nine competencies and 24 behaviours required by all health workers to provide equitable, accessible and rights-based care, regardless of occupation, level of training or setting.\nPers"
  },
  "after": {
    "normalized_answer": "The WHO Global standard for competencies of health workers on disability inclusion is the first global reference of its kind. It defines nine competencies and 24 behaviours required by all health workers to provide equitable, accessible and rights-based care, regardless of occupation, level of training or setting.\nPers",
    "claims": [
      "The WHO Global standard for competencies of health workers on disability inclusion is the first global reference of its kind.",
      "It defines nine competencies and 24 behaviours required by all health workers to provide equitable, accessible and rights-based care, regardless of occupation, level of training or setting.",
      "Persons with disabilities use every part of the health system, yet continue to face persistent inequities in access to care and health outcomes."
    ],
    "negation_cues": [
      "without"
    ],
    "numeric_unit_tokens": [
      "24",
      "24"
    ],
    "sbert_token_count": 24,
    "nli_pair_token_count": 45
  }
}
```
