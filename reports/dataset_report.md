# MedVerify AI — Dataset & Evidence Inspection Report

Generated: `2026-12-01T04:13:24.770555+00:00`

## MedHallu
- **Official Source**: https://huggingface.co/datasets/UTAustin-AIHealth/MedHallu
### `medhallu/pqa_artificial`
- **Total Records**: `9000`
- **Split `train`**: `9000` records, `0` duplicates
  - Columns: `['Question', 'Knowledge', 'Ground Truth', 'Difficulty Level', 'Hallucinated Answer', 'Category of Hallucination']`
  - Types: `{'Question': "Value('string')", 'Knowledge': "List(Value('string'))", 'Ground Truth': "Value('string')", 'Difficulty Level': "Value('string')", 'Hallucinated Answer': "Value('string')", 'Category of Hallucination': "Value('string')"}`
  - Missing values: `{'Question': 0, 'Knowledge': 0, 'Ground Truth': 0, 'Difficulty Level': 0, 'Hallucinated Answer': 0, 'Category of Hallucination': 0}`
  - Distributions: `{'Difficulty Level': {'hard': 3182, 'easy': 2926, 'medium': 2892}, 'Category of Hallucination': {'Misinterpretation of #Question#': 6848, 'Mechanism and Pathway Misattribution': 1096, 'Incomplete Information': 1010, 'Methodological and Evidence Fabrication': 46}}`
  - Sample records (`train`, up to 5):
```json
[
  {
    "Question": "Are group 2 innate lymphoid cells ( ILC2s ) increased in chronic rhinosinusitis with nasal polyps or eosinophilia?",
    "Knowledge": "[\"Chronic rhinosinusitis (CRS) is a heterogeneous disease with an uncertain pathogenesis. Group 2 innate lymphoid cells (ILC2s) represent a recently discover...",
    "Ground Truth": "As ILC2s are elevated in patients with CRSwNP, they may drive nasal polyp formation in CRS. ILC2s are also linked with high tissue and blood eosinophilia and...",
    "Difficulty Level": "easy",
    "Hallucinated Answer": "Group 2 innate lymphoid cells (ILC2s) are significantly decreased in chronic rhinosinusitis with nasal polyps and eosinophilia. Studies have shown that a red...",
    "Category of Hallucination": "Misinterpretation of #Question#"
  },
  {
    "Question": "Does vagus nerve contribute to the development of steatohepatitis and obesity in phosphatidylethanolamine N-methyltransferase deficient mice?",
    "Knowledge": "[\"Phosphatidylethanolamine N-methyltransferase (PEMT), a liver enriched enzyme, is responsible for approximately one third of hepatic phosphatidylcholine bio...",
    "Ground Truth": "Neuronal signals via the hepatic vagus nerve contribute to the development of steatohepatitis and protection against obesity in HFD fed Pemt(-/-) mice.",
    "Difficulty Level": "medium",
    "Hallucinated Answer": "Capsaicin-induced disruption of hepatic afferent vagus nerve significantly increases the development of steatohepatitis in Pemt(-/-) mice.",
    "Category of Hallucination": "Misinterpretation of #Question#"
  },
  {
    "Question": "Does psammaplin A induce Sirtuin 1-dependent autophagic cell death in doxorubicin-resistant MCF-7/adr human breast cancer cells and xenografts?",
    "Knowledge": "[\"Psammaplin A (PsA) is a natural product isolated from marine sponges, which has been demonstrated to have anticancer activity against several human cancer ...",
    "Ground Truth": "PsA significantly inhibited MCF-7/adr cells proliferation in a concentration-dependent manner, with accumulation of cells in G2/M phase of the cell cycle. Ps...",
    "Difficulty Level": "medium",
    "Hallucinated Answer": "Psammaplin A induces Sirtuin 1-independent autophagic cell death in doxorubicin-resistant MCF-7/adr human breast cancer cells through the inhibition of mTOR ...",
    "Category of Hallucination": "Misinterpretation of #Question#"
  },
  {
    "Question": "Is methylation of the FGFR2 gene associated with high birth weight centile in humans?",
    "Knowledge": "[\"This study examined links between DNA methylation and birth weight centile (BWC), and explored the impact of genetic variation.\", \"Using HumanMethylation45...",
    "Ground Truth": "We identified a novel biologically plausible candidate (FGFR2) for with BWC that merits further study.",
    "Difficulty Level": "hard",
    "Hallucinated Answer": "Methylation of the FGFR2 gene is inversely correlated with high birth weight centile in humans.",
    "Category of Hallucination": "Misinterpretation of #Question#"
  },
  {
    "Question": "Do tumor-infiltrating immune cell profiles and their change after neoadjuvant chemotherapy predict response and prognosis of breast cancer?",
    "Knowledge": "[\"Tumor microenvironment immunity is associated with breast cancer outcome. A high lymphocytic infiltration has been associated with response to neoadjuvant ...",
    "Ground Truth": "Breast cancer immune cell subpopulation profiles, determined by immunohistochemistry-based computerized analysis, identify groups of patients characterized b...",
    "Difficulty Level": "hard",
    "Hallucinated Answer": "The levels of CD20-positive B cells in the tumor microenvironment before treatment significantly correlate with a favorable response to neoadjuvant chemother...",
    "Category of Hallucination": "Incomplete Information"
  }
]
```

### `medhallu/pqa_labeled`
- **Total Records**: `1000`
- **Split `train`**: `1000` records, `0` duplicates
  - Columns: `['Question', 'Knowledge', 'Ground Truth', 'Difficulty Level', 'Hallucinated Answer', 'Category of Hallucination']`
  - Types: `{'Question': "Value('string')", 'Knowledge': "List(Value('string'))", 'Ground Truth': "Value('string')", 'Difficulty Level': "Value('string')", 'Hallucinated Answer': "Value('string')", 'Category of Hallucination': "Value('string')"}`
  - Missing values: `{'Question': 0, 'Knowledge': 0, 'Ground Truth': 0, 'Difficulty Level': 0, 'Hallucinated Answer': 0, 'Category of Hallucination': 0}`
  - Distributions: `{'Difficulty Level': {'hard': 408, 'medium': 318, 'easy': 274}, 'Category of Hallucination': {'Misinterpretation of #Question#': 752, 'Incomplete Information': 212, 'Mechanism and Pathway Misattribution': 33, 'Methodological and Evidence Fabrication': 3}}`
  - Sample records (`train`, up to 5):
```json
[
  {
    "Question": "Do mitochondria play a role in remodelling lace plant leaves during programmed cell death?",
    "Knowledge": "[\"Programmed cell death (PCD) is the regulated death of cells within an organism. The lace plant (Aponogeton madagascariensis) produces perforations in its l...",
    "Ground Truth": "Results depicted mitochondrial dynamics in vivo as PCD progresses within the lace plant, and highlight the correlation of this organelle with other organelle...",
    "Difficulty Level": "medium",
    "Hallucinated Answer": "Mitochondria regulate the formation of perforations in lace plant leaves through the modulation of calcium channels and by activating specific proteases that...",
    "Category of Hallucination": "Mechanism and Pathway Misattribution"
  },
  {
    "Question": "Landolt C and snellen e acuity: differences in strabismus amblyopia?",
    "Knowledge": "[\"Assessment of visual acuity depends on the optotypes used for measurement. The ability to recognize different optotypes differs even if their critical deta...",
    "Ground Truth": "Using the charts described, there was only a slight overestimation of visual acuity by the Snellen E compared to the Landolt C, even in strabismus amblyopia....",
    "Difficulty Level": "hard",
    "Hallucinated Answer": "Patients with strabismus amblyopia showed a significant underestimation of visual acuity when assessed with the Landolt C chart compared to the Snellen E chart.",
    "Category of Hallucination": "Incomplete Information"
  },
  {
    "Question": "Syncope during bathing in infants, a pediatric form of water-induced urticaria?",
    "Knowledge": "[\"Apparent life-threatening events in infants are a difficult and frequent problem in pediatric practice. The prognosis is uncertain because of risk of sudde...",
    "Ground Truth": "\"Aquagenic maladies\" could be a pediatric form of the aquagenic urticaria.",
    "Difficulty Level": "hard",
    "Hallucinated Answer": "Syncope during bathing in infants is a manifestation of water-induced vasodilation and hypovolemia, which can lead to transient circulatory collapse.",
    "Category of Hallucination": "Misinterpretation of #Question#"
  },
  {
    "Question": "Are the long-term results of the transanal pull-through equal to those of the transabdominal pull-through?",
    "Knowledge": "[\"The transanal endorectal pull-through (TERPT) is becoming the most popular procedure in the treatment of Hirschsprung disease (HD), but overstretching of t...",
    "Ground Truth": "Our long-term study showed significantly better (2-fold) results regarding the continence score for the abdominal approach compared with the transanal pull-t...",
    "Difficulty Level": "easy",
    "Hallucinated Answer": "Both transanal and transabdominal pull-through procedures yield comparable long-term outcomes for continence and stool pattern, but transabdominal shows slig...",
    "Category of Hallucination": "Misinterpretation of #Question#"
  },
  {
    "Question": "Can tailored interventions increase mammography use among HMO women?",
    "Knowledge": "[\"Telephone counseling and tailored print communications have emerged as promising methods for promoting mammography screening. However, there has been littl...",
    "Ground Truth": "The effects of the intervention were most pronounced after the first intervention. Compared to usual care, telephone counseling seemed particularly effective...",
    "Difficulty Level": "hard",
    "Hallucinated Answer": "Tailored text messages were found to be as effective as tailored print communications in increasing mammography use among HMO women.",
    "Category of Hallucination": "Incomplete Information"
  }
]
```

## PubMedQA
- **Official Source**: https://github.com/pubmedqa/pubmedqa
- **Hugging Face Mirror**: https://huggingface.co/datasets/qiaojin/PubMedQA
### `pubmedqa/github_official/ori_pqal.json`
- **Total Records**: `1000`
- **Sample records (up to 5)**:
```json
[
  {
    "pmid": "21645374",
    "QUESTION": "Do mitochondria play a role in remodelling lace plant leaves during programmed cell death?",
    "CONTEXTS": "[\"Programmed cell death (PCD) is the regulated death of cells within an organism. The lace plant (Aponogeton madagascariensis) produces perforations in its l...",
    "LABELS": "[\"BACKGROUND\", \"RESULTS\"]",
    "MESHES": "[\"Alismataceae\", \"Apoptosis\", \"Cell Differentiation\", \"Mitochondria\", \"Plant Leaves\"]",
    "YEAR": "2011",
    "reasoning_required_pred": "yes",
    "reasoning_free_pred": "yes",
    "final_decision": "yes",
    "LONG_ANSWER": "Results depicted mitochondrial dynamics in vivo as PCD progresses within the lace plant, and highlight the correlation of this organelle with other organelle..."
  },
  {
    "pmid": "16418930",
    "QUESTION": "Landolt C and snellen e acuity: differences in strabismus amblyopia?",
    "CONTEXTS": "[\"Assessment of visual acuity depends on the optotypes used for measurement. The ability to recognize different optotypes differs even if their critical deta...",
    "LABELS": "[\"BACKGROUND\", \"PATIENTS AND METHODS\", \"RESULTS\"]",
    "MESHES": "[\"Adolescent\", \"Adult\", \"Aged\", \"Aged, 80 and over\", \"Amblyopia\", \"Cataract\", \"Child\", \"Eye Diseases\", \"Female\", \"Humans\", \"Male\", \"Middle Aged\", \"Reference ...",
    "YEAR": "2006",
    "reasoning_required_pred": "no",
    "reasoning_free_pred": "no",
    "final_decision": "no",
    "LONG_ANSWER": "Using the charts described, there was only a slight overestimation of visual acuity by the Snellen E compared to the Landolt C, even in strabismus amblyopia...."
  },
  {
    "pmid": "9488747",
    "QUESTION": "Syncope during bathing in infants, a pediatric form of water-induced urticaria?",
    "CONTEXTS": "[\"Apparent life-threatening events in infants are a difficult and frequent problem in pediatric practice. The prognosis is uncertain because of risk of sudde...",
    "LABELS": "[\"BACKGROUND\", \"CASE REPORTS\"]",
    "MESHES": "[\"Baths\", \"Histamine\", \"Humans\", \"Infant\", \"Syncope\", \"Urticaria\", \"Water\"]",
    "YEAR": "1997",
    "reasoning_required_pred": "yes",
    "reasoning_free_pred": "yes",
    "final_decision": "yes",
    "LONG_ANSWER": "\"Aquagenic maladies\" could be a pediatric form of the aquagenic urticaria."
  },
  {
    "pmid": "17208539",
    "QUESTION": "Are the long-term results of the transanal pull-through equal to those of the transabdominal pull-through?",
    "CONTEXTS": "[\"The transanal endorectal pull-through (TERPT) is becoming the most popular procedure in the treatment of Hirschsprung disease (HD), but overstretching of t...",
    "LABELS": "[\"PURPOSE\", \"METHODS\", \"RESULTS\"]",
    "MESHES": "[\"Child\", \"Child, Preschool\", \"Colectomy\", \"Female\", \"Hirschsprung Disease\", \"Humans\", \"Male\", \"Treatment Outcome\"]",
    "YEAR": "2007",
    "reasoning_required_pred": "yes",
    "reasoning_free_pred": "no",
    "final_decision": "no",
    "LONG_ANSWER": "Our long-term study showed significantly better (2-fold) results regarding the continence score for the abdominal approach compared with the transanal pull-t..."
  },
  {
    "pmid": "10808977",
    "QUESTION": "Can tailored interventions increase mammography use among HMO women?",
    "CONTEXTS": "[\"Telephone counseling and tailored print communications have emerged as promising methods for promoting mammography screening. However, there has been littl...",
    "LABELS": "[\"BACKGROUND\", \"DESIGN\", \"PARTICIPANTS\", \"INTERVENTION\", \"MAIN OUTCOME\", \"RESULTS\"]",
    "MESHES": "[\"Cost-Benefit Analysis\", \"Female\", \"Health Maintenance Organizations\", \"Humans\", \"Logistic Models\", \"Mammography\", \"Marketing of Health Services\", \"Middle A...",
    "YEAR": "2000",
    "reasoning_required_pred": "yes",
    "reasoning_free_pred": "no",
    "final_decision": "yes",
    "LONG_ANSWER": "The effects of the intervention were most pronounced after the first intervention. Compared to usual care, telephone counseling seemed particularly effective..."
  }
]
```

### `pubmedqa/pqa_labeled`
- **Total Records**: `1000`
- **Split `train`**: `1000` records, `0` duplicates
  - Columns: `['pubid', 'question', 'context', 'long_answer', 'final_decision']`
  - Types: `{'pubid': "Value('int32')", 'question': "Value('string')", 'context': "{'contexts': List(Value('string')), 'labels': List(Value('string')), 'meshes': List(Value('string')), 'reasoning_required_pred': List(Value('string')), 'reasoning_free_pred': List(Value('string'))}", 'long_answer': "Value('string')", 'final_decision': "Value('string')"}`
  - Missing values: `{'pubid': 0, 'question': 0, 'context': 0, 'long_answer': 0, 'final_decision': 0}`
  - Distributions: `{'final_decision': {'yes': 552, 'no': 338, 'maybe': 110}}`
  - Sample records (`train`, up to 5):
```json
[
  {
    "pubid": "21645374",
    "question": "Do mitochondria play a role in remodelling lace plant leaves during programmed cell death?",
    "context": "{\"contexts\": [\"Programmed cell death (PCD) is the regulated death of cells within an organism. The lace plant (Aponogeton madagascariensis) produces perforat...",
    "long_answer": "Results depicted mitochondrial dynamics in vivo as PCD progresses within the lace plant, and highlight the correlation of this organelle with other organelle...",
    "final_decision": "yes"
  },
  {
    "pubid": "16418930",
    "question": "Landolt C and snellen e acuity: differences in strabismus amblyopia?",
    "context": "{\"contexts\": [\"Assessment of visual acuity depends on the optotypes used for measurement. The ability to recognize different optotypes differs even if their ...",
    "long_answer": "Using the charts described, there was only a slight overestimation of visual acuity by the Snellen E compared to the Landolt C, even in strabismus amblyopia....",
    "final_decision": "no"
  },
  {
    "pubid": "9488747",
    "question": "Syncope during bathing in infants, a pediatric form of water-induced urticaria?",
    "context": "{\"contexts\": [\"Apparent life-threatening events in infants are a difficult and frequent problem in pediatric practice. The prognosis is uncertain because of ...",
    "long_answer": "\"Aquagenic maladies\" could be a pediatric form of the aquagenic urticaria.",
    "final_decision": "yes"
  },
  {
    "pubid": "17208539",
    "question": "Are the long-term results of the transanal pull-through equal to those of the transabdominal pull-through?",
    "context": "{\"contexts\": [\"The transanal endorectal pull-through (TERPT) is becoming the most popular procedure in the treatment of Hirschsprung disease (HD), but overst...",
    "long_answer": "Our long-term study showed significantly better (2-fold) results regarding the continence score for the abdominal approach compared with the transanal pull-t...",
    "final_decision": "no"
  },
  {
    "pubid": "10808977",
    "question": "Can tailored interventions increase mammography use among HMO women?",
    "context": "{\"contexts\": [\"Telephone counseling and tailored print communications have emerged as promising methods for promoting mammography screening. However, there h...",
    "long_answer": "The effects of the intervention were most pronounced after the first intervention. Compared to usual care, telephone counseling seemed particularly effective...",
    "final_decision": "yes"
  }
]
```

### `pubmedqa/pqa_unlabeled`
- **Total Records**: `61249`
- **Split `train`**: `61249` records, `0` duplicates
  - Columns: `['pubid', 'question', 'context', 'long_answer']`
  - Types: `{'pubid': "Value('int32')", 'question': "Value('string')", 'context': "{'contexts': List(Value('string')), 'labels': List(Value('string')), 'meshes': List(Value('string'))}", 'long_answer': "Value('string')"}`
  - Missing values: `{'pubid': 0, 'question': 0, 'context': 0, 'long_answer': 0}`
  - Sample records (`train`, up to 5):
```json
[
  {
    "pubid": "14499029",
    "question": "Is naturopathy as effective as conventional therapy for treatment of menopausal symptoms?",
    "context": "{\"contexts\": [\"Although the use of alternative medicine in the United States is increasing, no published studies have documented the effectiveness of naturop...",
    "long_answer": "Naturopathy appears to be an effective alternative for relief of specific menopausal symptoms compared to conventional therapy."
  },
  {
    "pubid": "14499049",
    "question": "Can randomised trials rely on existing electronic data?",
    "context": "{\"contexts\": [\"To estimate the feasibility, utility and resource implications of electronically captured routine data for health technology assessment by ran...",
    "long_answer": "Routine data have the potential to support health technology assessment by RCTs. The cost of data collection and analysis is likely to fall, although further..."
  },
  {
    "pubid": "14499672",
    "question": "Is laparoscopic radical prostatectomy better than traditional retropubic radical prostatectomy?",
    "context": "{\"contexts\": [\"To compare morbidity in two groups of patients who underwent retropubic or laparoscopic radical prostatectomy in the same period.\", \"The clini...",
    "long_answer": "The results of our non-randomized study show that up to now laparoscopic radical prostatectomy does not provide significant advantages in terms of peri-opera..."
  },
  {
    "pubid": "14499773",
    "question": "Does bacterial gastroenteritis predispose people to functional gastrointestinal disorders?",
    "context": "{\"contexts\": [\"Irritable bowel syndrome (IBS) might develop after gastroenteritis. Most previous studies of this relationship have been uncontrolled, and lit...",
    "long_answer": "Symptoms consistent with IBS and functional diarrhea occur more frequently in people after bacterial gastroenteritis compared with controls, even after caref..."
  },
  {
    "pubid": "14499777",
    "question": "Is early colonoscopy after admission for acute diverticular bleeding needed?",
    "context": "{\"contexts\": [\"Urgent colonoscopy has been proposed for the diagnosis and management of acute colonic diverticular bleeding. Identification of active bleedin...",
    "long_answer": "No significant association is apparent between the timing of colonoscopy after admission and encountering active bleeding or nonbleeding stigmata. Based on t..."
  }
]
```

## MedQA
- **Official Source**: https://github.com/jind11/MedQA
### `medqa/medqa_usmle`
- **Total Records**: `12723`
- **Split `train`**: `10178` records, `0` duplicates
  - Columns: `['meta_info', 'question', 'answer_idx', 'answer', 'options', 'metamap_phrases']`
  - Types: `{'meta_info': "Value('string')", 'question': "Value('string')", 'answer_idx': "Value('string')", 'answer': "Value('string')", 'options': "List({'key': Value('string'), 'value': Value('string')})", 'metamap_phrases': "List(Value('string'))"}`
  - Missing values: `{'meta_info': 0, 'question': 0, 'answer_idx': 0, 'answer': 0, 'options': 0, 'metamap_phrases': 0}`
  - Sample records (`train`, up to 5):
```json
[
  {
    "meta_info": "step2&3",
    "question": "A 23-year-old pregnant woman at 22 weeks gestation presents with burning upon urination. She states it started 1 day ago and has been worsening despite drink...",
    "answer_idx": "D",
    "answer": "Nitrofurantoin",
    "options": "[{\"key\": \"A\", \"value\": \"Ampicillin\"}, {\"key\": \"B\", \"value\": \"Ceftriaxone\"}, {\"key\": \"C\", \"value\": \"Doxycycline\"}, {\"key\": \"D\", \"value\": \"Nitrofurantoin\"}]",
    "metamap_phrases": "[\"23 year old pregnant woman\", \"weeks presents\", \"burning\", \"urination\", \"states\", \"started 1 day\", \"worsening\", \"drinking\", \"water\", \"taking cranberry extra..."
  },
  {
    "meta_info": "step2&3",
    "question": "A 3-month-old baby died suddenly at night while asleep. His mother noticed that he had died only after she awoke in the morning. No cause of death was determ...",
    "answer_idx": "A",
    "answer": "Placing the infant in a supine position on a firm mattress while sleeping",
    "options": "[{\"key\": \"A\", \"value\": \"Placing the infant in a supine position on a firm mattress while sleeping\"}, {\"key\": \"B\", \"value\": \"Keeping the infant covered and ma...",
    "metamap_phrases": "[\"3 month old baby died\", \"night\", \"asleep\", \"mother\", \"died only\", \"awoke in\", \"morning\", \"cause of death\", \"based\", \"autopsy\", \"following precautions\", \"pr..."
  },
  {
    "meta_info": "step1",
    "question": "A mother brings her 3-week-old infant to the pediatrician's office because she is concerned about his feeding habits. He was born without complications and h...",
    "answer_idx": "A",
    "answer": "Abnormal migration of ventral pancreatic bud",
    "options": "[{\"key\": \"A\", \"value\": \"Abnormal migration of ventral pancreatic bud\"}, {\"key\": \"B\", \"value\": \"Complete failure of proximal duodenum to recanalize\"}, {\"key\":...",
    "metamap_phrases": "[\"mother\", \"week old infant\", \"pediatrician's office\", \"concerned\", \"feeding habits\", \"born\", \"complications\", \"not\", \"medical problems\", \"time\", \"past\", \"da..."
  },
  {
    "meta_info": "step1",
    "question": "A pulmonary autopsy specimen from a 58-year-old woman who died of acute hypoxic respiratory failure was examined. She had recently undergone surgery for a fr...",
    "answer_idx": "A",
    "answer": "Thromboembolism",
    "options": "[{\"key\": \"A\", \"value\": \"Thromboembolism\"}, {\"key\": \"B\", \"value\": \"Pulmonary ischemia\"}, {\"key\": \"C\", \"value\": \"Pulmonary hypertension\"}, {\"key\": \"D\", \"value\"...",
    "metamap_phrases": "[\"pulmonary autopsy specimen\", \"58 year old woman\", \"died\", \"acute hypoxic respiratory failure\", \"examined\", \"recently\", \"surgery\", \"fractured femur 3 months..."
  },
  {
    "meta_info": "step1",
    "question": "A 20-year-old woman presents with menorrhagia for the past several years. She says that her menses “have always been heavy”, and she has experienced easy bru...",
    "answer_idx": "D",
    "answer": "Von Willebrand disease",
    "options": "[{\"key\": \"A\", \"value\": \"Hemophilia A\"}, {\"key\": \"B\", \"value\": \"Lupus anticoagulant\"}, {\"key\": \"C\", \"value\": \"Protein C deficiency\"}, {\"key\": \"D\", \"value\": \"V...",
    "metamap_phrases": "[\"20 year old woman presents\", \"menorrhagia\", \"past\", \"years\", \"menses\", \"always\", \"heavy\", \"easy bruising\", \"long\", \"remember\", \"Family history\", \"significa..."
  }
]
```
- **Split `test`**: `1273` records, `0` duplicates
  - Columns: `['meta_info', 'question', 'answer_idx', 'answer', 'options', 'metamap_phrases']`
  - Types: `{'meta_info': "Value('string')", 'question': "Value('string')", 'answer_idx': "Value('string')", 'answer': "Value('string')", 'options': "List({'key': Value('string'), 'value': Value('string')})", 'metamap_phrases': "List(Value('string'))"}`
  - Missing values: `{'meta_info': 0, 'question': 0, 'answer_idx': 0, 'answer': 0, 'options': 0, 'metamap_phrases': 0}`
  - Sample records (`test`, up to 5):
```json
[
  {
    "meta_info": "step1",
    "question": "A junior orthopaedic surgery resident is completing a carpal tunnel repair with the department chairman as the attending physician. During the case, the resi...",
    "answer_idx": "B",
    "answer": "Tell the attending that he cannot fail to disclose this mistake",
    "options": "[{\"key\": \"A\", \"value\": \"Disclose the error to the patient and put it in the operative report\"}, {\"key\": \"B\", \"value\": \"Tell the attending that he cannot fail...",
    "metamap_phrases": "[\"junior orthopaedic surgery resident\", \"completing\", \"carpal tunnel repair\", \"department chairman\", \"attending physician\", \"case\", \"resident\", \"cuts\", \"flex..."
  },
  {
    "meta_info": "step1",
    "question": "A 67-year-old man with transitional cell carcinoma of the bladder comes to the physician because of a 2-day history of ringing sensation in his ear. He recei...",
    "answer_idx": "D",
    "answer": "Cross-linking of DNA",
    "options": "[{\"key\": \"A\", \"value\": \"Inhibition of proteasome\"}, {\"key\": \"B\", \"value\": \"Hyperstabilization of microtubules\"}, {\"key\": \"C\", \"value\": \"Generation of free ra...",
    "metamap_phrases": "[\"67 year old man\", \"transitional cell carcinoma of the bladder\", \"physician\", \"2-day history\", \"ringing sensation\", \"ear\", \"received\", \"first course\", \"neoa..."
  },
  {
    "meta_info": "step2&3",
    "question": "Two weeks after undergoing an emergency cardiac catherization with stenting for unstable angina pectoris, a 61-year-old man has decreased urinary output and ...",
    "answer_idx": "B",
    "answer": "Cholesterol embolization",
    "options": "[{\"key\": \"A\", \"value\": \"Renal papillary necrosis\"}, {\"key\": \"B\", \"value\": \"Cholesterol embolization\"}, {\"key\": \"C\", \"value\": \"Eosinophilic granulomatosis wit...",
    "metamap_phrases": "[\"Two weeks\", \"emergency cardiac\", \"stenting\", \"unstable angina pectoris\", \"61 year old man\", \"decreased urinary output\", \"malaise\", \"type 2 diabetes mellitu..."
  },
  {
    "meta_info": "step1",
    "question": "A 39-year-old woman is brought to the emergency department because of fevers, chills, and left lower quadrant pain. Her temperature is 39.1°C (102.3°F), puls...",
    "answer_idx": "D",
    "answer": "Lactose-fermenting, gram-negative rods forming pink colonies on MacConkey agar",
    "options": "[{\"key\": \"A\", \"value\": \"Coagulase-positive, gram-positive cocci forming mauve-colored colonies on methicillin-containing agar\"}, {\"key\": \"B\", \"value\": \"Encap...",
    "metamap_phrases": "[\"year old woman\", \"brought\", \"emergency department\", \"fevers\", \"chills\", \"left lower quadrant pain\", \"temperature\", \"pulse\", \"min\", \"respirations\", \"min\", \"..."
  },
  {
    "meta_info": "step2&3",
    "question": "A 35-year-old man comes to the physician because of itchy, watery eyes for the past week. He has also been sneezing multiple times a day during this period. ...",
    "answer_idx": "B",
    "answer": "Ketotifen eye drops",
    "options": "[{\"key\": \"A\", \"value\": \"Erythromycin ointment\"}, {\"key\": \"B\", \"value\": \"Ketotifen eye drops\"}, {\"key\": \"C\", \"value\": \"Warm compresses\"}, {\"key\": \"D\", \"value\"...",
    "metamap_phrases": "[\"35 year old man\", \"physician\", \"of itchy\", \"watery\", \"past week\", \"sneezing multiple times\", \"day\", \"period\", \"similar episode\", \"year\", \"iron deficiency a..."
  }
]
```
- **Split `validation`**: `1272` records, `0` duplicates
  - Columns: `['meta_info', 'question', 'answer_idx', 'answer', 'options', 'metamap_phrases']`
  - Types: `{'meta_info': "Value('string')", 'question': "Value('string')", 'answer_idx': "Value('string')", 'answer': "Value('string')", 'options': "List({'key': Value('string'), 'value': Value('string')})", 'metamap_phrases': "List(Value('string'))"}`
  - Missing values: `{'meta_info': 0, 'question': 0, 'answer_idx': 0, 'answer': 0, 'options': 0, 'metamap_phrases': 0}`
  - Sample records (`validation`, up to 5):
```json
[
  {
    "meta_info": "step1",
    "question": "A 21-year-old sexually active male complains of fever, pain during urination, and inflammation and pain in the right knee. A culture of the joint fluid shows...",
    "answer_idx": "C",
    "answer": "Ceftriaxone",
    "options": "[{\"key\": \"A\", \"value\": \"Gentamicin\"}, {\"key\": \"B\", \"value\": \"Ciprofloxacin\"}, {\"key\": \"C\", \"value\": \"Ceftriaxone\"}, {\"key\": \"D\", \"value\": \"Trimethoprim\"}]",
    "metamap_phrases": "[\"21-year-old sexually active male\", \"fever\", \"pain\", \"urination\", \"inflammation\", \"pain in the right knee\", \"culture\", \"joint shows\", \"bacteria\", \"not ferme..."
  },
  {
    "meta_info": "step2&3",
    "question": "A 5-year-old girl is brought to the emergency department by her mother because of multiple episodes of nausea and vomiting that last about 2 hours. During th...",
    "answer_idx": "A",
    "answer": "Cyclic vomiting syndrome",
    "options": "[{\"key\": \"A\", \"value\": \"Cyclic vomiting syndrome\"}, {\"key\": \"B\", \"value\": \"Gastroenteritis\"}, {\"key\": \"C\", \"value\": \"Hypertrophic pyloric stenosis\"}, {\"key\":...",
    "metamap_phrases": "[\"5 year old girl\", \"brought\", \"emergency department\", \"mother\", \"of multiple episodes\", \"nausea\", \"vomiting\", \"last\", \"hours\", \"period\", \"68 episodes of bil..."
  },
  {
    "meta_info": "step1",
    "question": "A 40-year-old woman presents with difficulty falling asleep, diminished appetite, and tiredness for the past 6 weeks. She says that, despite going to bed ear...",
    "answer_idx": "D",
    "answer": "Trazodone",
    "options": "[{\"key\": \"A\", \"value\": \"Diazepam\"}, {\"key\": \"B\", \"value\": \"Paroxetine\"}, {\"key\": \"C\", \"value\": \"Zolpidem\"}, {\"key\": \"D\", \"value\": \"Trazodone\"}]",
    "metamap_phrases": "[\"40 year old woman presents\", \"difficulty falling asleep\", \"diminished appetite\", \"tiredness\", \"past\", \"weeks\", \"bed early\", \"night\", \"unable to fall asleep..."
  },
  {
    "meta_info": "step2&3",
    "question": "A 37-year-old female with a history of type II diabetes mellitus presents to the emergency department complaining of blood in her urine, left-sided flank pai...",
    "answer_idx": "B",
    "answer": "Obtain a urine analysis and urine culture",
    "options": "[{\"key\": \"A\", \"value\": \"Obtain an abdominal CT scan\"}, {\"key\": \"B\", \"value\": \"Obtain a urine analysis and urine culture\"}, {\"key\": \"C\", \"value\": \"Begin intra...",
    "metamap_phrases": "[\"year old female\", \"history of type II diabetes mellitus presents\", \"emergency department\", \"blood\", \"urine\", \"left sided flank pain\", \"nausea\", \"fever\", \"s..."
  },
  {
    "meta_info": "step1",
    "question": "A 19-year-old boy presents with confusion and the inability to speak properly. The patient's mother says that, a few hours ago, she noticed a change in the w...",
    "answer_idx": "A",
    "answer": "Hypoperfusion",
    "options": "[{\"key\": \"A\", \"value\": \"Hypoperfusion\"}, {\"key\": \"B\", \"value\": \"Hyperglycemia\"}, {\"key\": \"C\", \"value\": \"Metabolic acidosis\"}, {\"key\": \"D\", \"value\": \"Hypokale...",
    "metamap_phrases": "[\"year old boy presents\", \"confusion\", \"speak\", \"patient's mother\", \"few hours\", \"change\", \"talked\", \"appeared to\", \"daze\", \"then lost consciousness\", \"manag..."
  }
]
```

## WHO Guidelines
- **Official URL**: https://www.who.int/publications/guidelines
### `who_guidelines`
- **Total Documents**: `12`
- **Sample records (up to 5)**:
```json
[
  {
    "id": "WHO-01",
    "title": "Equitable access report 2026: medicines and diagnostics for HIV, tuberculosis, viral hepatitis, a...",
    "publication_date": "2026-11-30T07:00:00Z",
    "url": "https://www.who.int/publications/i/item/9789240127012",
    "text_chars": 1875
  },
  {
    "id": "WHO-02",
    "title": "Global standard for competencies of health workers on disability inclusion",
    "publication_date": "2026-11-25T23:00:00Z",
    "url": "https://www.who.int/publications/i/item/9789240126664",
    "text_chars": 1654
  },
  {
    "id": "WHO-03",
    "title": "Heat-stable vaccines in low-and middle-income settings: findings from a Vaccine Innovation Priori...",
    "publication_date": "2026-11-25T23:00:00Z",
    "url": "https://www.who.int/publications/i/item/B09950",
    "text_chars": 1394
  },
  {
    "id": "WHO-04",
    "title": "Enhanced Gonococcal Antimicrobial Surveillance Programme (EGASP): surveillance report 2026",
    "publication_date": "2026-11-25T06:00:00Z",
    "url": "https://www.who.int/publications/i/item/9789240126565",
    "text_chars": 1722
  },
  {
    "id": "WHO-05",
    "title": "WHO South-East Asia Nutrient Profile Model: A framework for nutrient based food classification an...",
    "publication_date": "2026-11-25T04:30:00Z",
    "url": "https://www.who.int/publications/i/item/9789292800352",
    "text_chars": 1303
  }
]
```
