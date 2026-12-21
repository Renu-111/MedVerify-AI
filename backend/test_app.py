import app as m
c = m.app.test_client()
ART = [{"pmid": "1", "title": "T", "year": "2020", "url": "u",
        "abstract": "Metformin reduces blood glucose in type 2 diabetes. Aspirin does not cure infections."}]
_ENTAIL_NLI = lambda: (lambda pairs: [[{"label": "ENTAILMENT", "score": 0.92}, {"label": "NEUTRAL", "score": 0.05}, {"label": "CONTRADICTION", "score": 0.03}]])

def test_health(): assert c.get("/api/health").json["status"] == "ok"
def test_extract_requires_answer(): assert c.post("/api/extract-claims", json={}).status_code == 400
def test_extract(): assert len(c.post("/api/extract-claims", json={"answer": "Metformin lowers blood glucose. Ok. Aspirin treats infections effectively."}).json["claims"]) == 2
def test_verify_validation(): assert c.post("/api/verify", json={"question": "x"}).status_code == 400
def test_verify_flow(monkeypatch):
    monkeypatch.setattr(m, "pubmed_search", lambda q, n=5: ART)
    monkeypatch.setattr(m, "load_nli", _ENTAIL_NLI)
    import verification.similarity as sim_mod
    monkeypatch.setattr(sim_mod, "load_embedder", lambda: False)
    r = c.post("/api/verify", json={"question": "diabetes drugs", "answer": "Metformin reduces blood glucose in type 2 diabetes. Vitamin Z guarantees immortality for everyone."}).json
    assert r["results"][0]["label"] == "SUPPORTED" and r["results"][1]["label"] == "UNSUPPORTED"
    assert "PMID 1" in r["corrected_answer"]

    # When NLI model is unavailable, safety guard returns UNSUPPORTED without lexical guessing
    monkeypatch.setattr(m, "load_nli", lambda: False)
    r_unavail = c.post("/api/verify", json={"question": "diabetes drugs", "answer": "Metformin reduces blood glucose in type 2 diabetes."}).json
    assert r_unavail["results"][0]["label"] == "UNSUPPORTED" and r_unavail["results"][0]["method"] == "nli_unavailable"
def test_pubmed_down(monkeypatch):
    import requests
    def boom(*a, **k): raise requests.ConnectionError("down")
    monkeypatch.setattr(m, "pubmed_search", boom)
    assert c.get("/api/search-pubmed?q=x").status_code == 502

def test_who_search_validation():
    assert c.get("/api/search-who").status_code == 400

def test_who_retriever_and_verify_with_who(tmp_path, monkeypatch):
    import json
    from evidence_retrieval.who_guidelines import WHOGuidelineRetriever

    idx = [
        {
            "id": "WHO-01",
            "source": "WHO",
            "title": "WHO Diabetes Guidance",
            "publication_date": "2025-01-01",
            "year": "2025",
            "url": "https://www.who.int/publications/i/item/test",
            "extracted_text": "Metformin is recommended as first-line pharmacological therapy for type 2 diabetes.",
        }
    ]
    (tmp_path / "guidelines_index.json").write_text(json.dumps(idx), encoding="utf-8")
    retriever = WHOGuidelineRetriever(guidelines_dir=tmp_path)
    hits = retriever.search("metformin type 2 diabetes", top_k=2)
    assert hits and hits[0]["source"] == "WHO" and hits[0]["year"] == "2025"

    monkeypatch.setattr(m, "pubmed_search", lambda q, n=5: [])
    monkeypatch.setattr(m, "get_who_retriever", lambda: retriever)
    monkeypatch.setattr(m, "load_nli", _ENTAIL_NLI)
    import verification.similarity as sim_mod
    monkeypatch.setattr(sim_mod, "load_embedder", lambda: False)
    resp = c.post(
        "/api/verify",
        json={
            "question": "type 2 diabetes therapy",
            "answer": "Metformin is recommended as first-line pharmacological therapy for type 2 diabetes.",
        },
    ).json
    assert resp["results"][0]["label"] == "SUPPORTED"
    assert resp["results"][0]["evidence"][0]["source"] == "WHO"

def test_preprocessing_preserves_negation_units_and_stopwords():
    from preprocessing import (
        DualModelTokenizer,
        extract_negation_cues,
        extract_numeric_unit_tokens,
        normalize_medical_text,
        preprocess_record,
        segment_sentences,
    )

    raw = "<p>Metformin   500 mg/day is <b>not</b> contraindicated when eGFR &ge; 45 mL/min; BP 122/77 mmHg, temp 36.5°C, ΔΨm unchanged.</p>"
    norm = normalize_medical_text(raw)
    assert "not" in norm
    assert "500 mg/day" in norm
    assert "45 mL/min" in norm
    assert "122/77 mmHg" in norm
    assert "36.5°C" in norm
    assert "ΔΨm" in norm
    assert "is" in norm.split() and "when" in norm.split()
    assert extract_negation_cues(norm) == ["not"]
    assert any("500" in t for t in extract_numeric_unit_tokens(norm))

    sents = segment_sentences(norm)
    assert len(sents) == 1
    assert segment_sentences("100 patients (age 8 - 90 years) were tested.") == ["100 patients (age 8 - 90 years) were tested."]
    assert segment_sentences("1. Metformin reduces glucose in type 2 diabetes.") == ["Metformin reduces glucose in type 2 diabetes."]

    bad_rec, reason = preprocess_record({"source": "medhallu", "question": "Q?", "candidate_answer": "   "})
    assert bad_rec is None and reason == "missing_or_empty_answer"

    tok = DualModelTokenizer(local_files_only=True)
    proc, err = preprocess_record(
        {
            "source": "medhallu",
            "subset": "pqa_labeled",
            "source_index": 0,
            "question": "Does drug X lower BP?",
            "candidate_answer": "Drug X does not raise BP above 122/77 mmHg. It reduces HbA1c by 1.2%.",
            "reference_knowledge": ["Drug X lowered systolic BP in 500 mg/day trials."],
        },
        tokenizer=tok,
        include_tokens=True,
    )
    assert err is None and proc is not None
    assert len(proc["claims"]) == 2
    assert proc["negation_cues"] == ["not"]
    assert len(proc["sbert_inputs"]) == 2
    assert len(proc["nli_pair_inputs"]) == 2

def test_evaluation_metrics_and_mapping():
    from evaluation import compute_binary_metrics, compute_group_metrics, map_claims_to_answer_hallucination

    assert map_claims_to_answer_hallucination(["SUPPORTED", "SUPPORTED"]) is False
    assert map_claims_to_answer_hallucination(["SUPPORTED", "UNSUPPORTED"]) is True
    assert map_claims_to_answer_hallucination(["SUPPORTED", "UNSUPPORTED"], mode="contradiction_only") is False
    assert map_claims_to_answer_hallucination(["SUPPORTED", "CONTRADICTED"], mode="contradiction_only") is True

    m_bin = compute_binary_metrics([False, False, True, True], [False, True, True, True])
    assert m_bin["accuracy"] == 0.75 and m_bin["tp"] == 2 and m_bin["fp"] == 1 and m_bin["fn"] == 0
    assert "macro_f1" in m_bin and "grounded" in m_bin["per_class"] and "hallucinated" in m_bin["per_class"]

    from evaluation.nli_dataset import has_explicit_polarity_flip
    assert has_explicit_polarity_flip("Drug X is effective.", "Drug X is not effective.") is True
    assert has_explicit_polarity_flip("Risk increases with dose.", "Risk decreases with dose.") is True
    assert has_explicit_polarity_flip("Drug X treats fever.", "Drug X treats fever.") is False

    rows = [
        {"difficulty_level": "easy", "y_true": False, "y_pred": False, "claim_results": [{"label": "SUPPORTED"}]},
        {"difficulty_level": "easy", "y_true": True, "y_pred": True, "claim_results": [{"label": "CONTRADICTED"}]},
    ]
    grp = compute_group_metrics(rows, "difficulty_level")
    assert grp["easy"]["accuracy"] == 1.0 and grp["easy"]["f1"] == 1.0

def test_llm_providers_status_never_exposes_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-test-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(m, "_provider_manager", None)

    resp = c.get("/api/llm/providers")
    assert resp.status_code == 200
    body_text = resp.get_data(as_text=True)
    assert "sk-secret-test-key" not in body_text
    by_name = {p["provider"]: p for p in resp.json["providers"]}
    assert by_name["openai"]["configured"] is True
    assert by_name["gemini"]["configured"] is False

def test_llm_generate_openai_and_gemini_mocked(monkeypatch):
    import requests
    monkeypatch.setenv("OPENAI_API_KEY", "sk-mock-openai")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-mock-key")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini-test")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash-test")
    monkeypatch.setattr(m, "_provider_manager", None)

    class MockResp:
        def __init__(self, status_code, payload, headers=None):
            self.status_code = status_code
            self._payload = payload
            self.headers = headers or {}
            self.text = str(payload)
        def json(self):
            return self._payload

    calls = []
    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append((url, headers, json, timeout))
        if "openai" in url:
            return MockResp(200, {
                "model": json["model"],
                "choices": [{"message": {"content": "Metformin reduces blood glucose in type 2 diabetes."}}],
            })
        assert "gemini-2.5-flash-test:generateContent" in url
        return MockResp(200, {
            "modelVersion": "gemini-2.5-flash-test",
            "candidates": [{"content": {"parts": [{"text": "Metformin is first-line therapy for type 2 diabetes."}]}}],
        })

    monkeypatch.setattr(requests, "post", fake_post)

    r_oa = c.post("/api/generate/openai", json={"question": "How is type 2 diabetes treated?"})
    assert r_oa.status_code == 200
    d_oa = r_oa.json
    assert d_oa["provider"] == "openai"
    assert d_oa["model"] == "gpt-4o-mini-test"
    assert isinstance(d_oa["response_time_ms"], float) and d_oa["response_time_ms"] >= 0.0
    assert "Metformin reduces blood glucose" in d_oa["answer"]

    r_gem = c.post("/api/generate", json={"provider": "gemini", "question": "How is type 2 diabetes treated?"})
    assert r_gem.status_code == 200
    d_gem = r_gem.json
    assert d_gem["provider"] == "gemini"
    assert d_gem["model"] == "gemini-2.5-flash-test"
    assert isinstance(d_gem["response_time_ms"], float) and d_gem["response_time_ms"] >= 0.0
    assert "Metformin is first-line therapy" in d_gem["answer"]

    r_gem_route = c.post("/api/generate/gemini", json={"question": "How is type 2 diabetes treated?"})
    assert r_gem_route.status_code == 200 and r_gem_route.json["provider"] == "gemini"
    assert len(calls) == 3

def test_llm_generate_with_verification(monkeypatch):
    import requests
    import verification.similarity as sim_mod
    monkeypatch.setenv("OPENAI_API_KEY", "sk-mock-openai")
    monkeypatch.setattr(m, "_provider_manager", None)
    monkeypatch.setattr(m, "pubmed_search", lambda q, n=5: ART)
    monkeypatch.setattr(m, "load_nli", _ENTAIL_NLI)
    monkeypatch.setattr(sim_mod, "load_embedder", lambda: False)

    class MockResp:
        status_code = 200
        headers = {}
        def json(self):
            return {"model": "gpt-4o-mini", "choices": [{"message": {"content": "Metformin reduces blood glucose in type 2 diabetes."}}]}

    monkeypatch.setattr(requests, "post", lambda *a, **k: MockResp())
    r = c.post("/api/generate", json={"provider": "openai", "question": "diabetes treatment", "verify": True})
    assert r.status_code == 200
    assert r.json["verification"]["results"][0]["label"] == "SUPPORTED"

def test_llm_error_handling_no_fabrication(monkeypatch):
    import requests
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gem-mock-key")
    monkeypatch.setenv("LLM_MAX_RETRIES", "1")
    monkeypatch.setattr(m, "_provider_manager", None)

    # Missing key -> 503, no fabricated answer
    r_missing = c.post("/api/generate/openai", json={"question": "What is asthma?"})
    assert r_missing.status_code == 503 and "answer" not in r_missing.json

    # Unsupported provider & missing question -> 400
    assert c.post("/api/generate", json={"provider": "unknown", "question": "q"}).status_code == 400
    assert c.post("/api/generate/gemini", json={"question": ""}).status_code == 400

    # Rate limit (429) -> retries and returns 429 without fabricating an answer
    class RateLimitResp:
        status_code = 429
        headers = {"Retry-After": "0"}
        text = "rate limit"
        def json(self): return {"error": {"message": "rate limit"}}

    import time
    monkeypatch.setattr(time, "sleep", lambda *_: None)
    monkeypatch.setattr(requests, "post", lambda *a, **k: RateLimitResp())
    r_429 = c.post("/api/generate/gemini", json={"question": "What is asthma?"})
    assert r_429.status_code == 429 and "answer" not in r_429.json

    # Timeout -> 504 without fabricating an answer
    def raise_timeout(*a, **k):
        raise requests.Timeout("timed out")
    monkeypatch.setattr(requests, "post", raise_timeout)
    r_to = c.post("/api/generate/gemini", json={"question": "What is asthma?"})
    assert r_to.status_code == 504 and "answer" not in r_to.json

def test_20_question_benchmark_dataset_and_resumable_runner(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path
    import requests

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from scripts.run_llm_benchmark import load_benchmark, run_benchmark

    bm = load_benchmark(root / "datasets" / "llm_comparison" / "medical_questions.json")
    assert len(bm["questions"]) == 20
    cats = {q["category"] for q in bm["questions"]}
    expected_cats = {
        "Infectious diseases",
        "Dengue and malaria",
        "Diabetes",
        "Hypertension",
        "Nutrition",
        "Vaccination",
        "Respiratory diseases",
        "Cardiovascular health",
        "Common symptoms",
        "Preventive healthcare",
    }
    assert cats == expected_cats

    monkeypatch.setenv("OPENAI_API_KEY", "sk-mock")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-mock")
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")

    class MockResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.headers = {}
            self.text = str(payload)
        def json(self):
            return self._payload

    call_count = 0
    def fake_post(url, headers=None, json=None, timeout=None):
        nonlocal call_count
        call_count += 1
        if "openai" in url:
            q_txt = json["messages"][1]["content"]
            return MockResp(200, {
                "model": "gpt-4o-mini",
                "usage": {"prompt_tokens": 20, "completion_tokens": 30, "total_tokens": 50},
                "choices": [{"message": {"content": f"GPT answer for: {q_txt}"}}],
            })
        q_txt = json["contents"][0]["parts"][0]["text"]
        # Simulate one Gemini failure on MEDQ-20 to verify no answer fabrication
        if "hand hygiene" in q_txt:
            return MockResp(500, {"error": {"message": "server error"}})
        return MockResp(200, {
            "modelVersion": "gemini-2.5-flash",
            "usageMetadata": {"promptTokenCount": 18, "candidatesTokenCount": 25, "totalTokenCount": 43},
            "candidates": [{"content": {"parts": [{"text": f"Gemini answer for: {q_txt}"}]}}],
        })

    monkeypatch.setattr(requests, "post", fake_post)
    s1 = run_benchmark(["openai", "gemini"], out_dir=tmp_path)
    assert s1["total_questions"] == 20
    assert s1["providers"]["openai"]["ok"] == 20
    assert s1["providers"]["gemini"]["ok"] == 19
    assert s1["providers"]["gemini"]["error"] == 1
    assert call_count == 40

    # Re-running without --force must skip the 39 cached OK responses and only retry the 1 failed Gemini item
    call_count = 0
    s2 = run_benchmark(["openai", "gemini"], out_dir=tmp_path)
    assert s2["providers"]["openai"]["skipped_cached"] == 20
    assert s2["providers"]["gemini"]["skipped_cached"] == 19
    assert call_count == 1

    rows = [json.loads(l) for l in (tmp_path / "raw_responses.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 40
    oa_sample = next(r for r in rows if r["provider"] == "openai" and r["question_id"] == "MEDQ-01")
    assert oa_sample["token_usage"]["total_tokens"] == 50 and oa_sample["response_time_ms"] >= 0
    err_row = next(r for r in rows if r["provider"] == "gemini" and r["question_id"] == "MEDQ-20")
    assert err_row["status"] == "error" and err_row["answer"] is None

def test_shared_llm_comparison_pipeline_mocked(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from evaluation.llm_comparison import verify_and_compare_llm_answers
    from evidence_retrieval.who_guidelines import WHOGuidelineRetriever
    import verification.similarity as sim_mod

    monkeypatch.setattr(sim_mod, "load_embedder", lambda: False)

    # Mock NLI classifier returning deterministic 3-class scores
    def fake_nli():
        def _clf(pairs):
            claim = pairs[0]["text_pair"].lower()
            if "cures diabetes in one day" in claim:
                return [[{"label": "contradiction", "score": 0.92}, {"label": "entailment", "score": 0.03}, {"label": "neutral", "score": 0.05}]]
            if "metformin" in claim or "who guidance" in claim:
                return [[{"label": "entailment", "score": 0.91}, {"label": "contradiction", "score": 0.02}, {"label": "neutral", "score": 0.07}]]
            return [[{"label": "neutral", "score": 0.85}, {"label": "entailment", "score": 0.10}, {"label": "contradiction", "score": 0.05}]]
        return _clf

    who_dir = tmp_path / "who"
    who_dir.mkdir()
    (who_dir / "guidelines_index.json").write_text(
        json.dumps([
            {
                "id": "WHO-01",
                "source": "WHO",
                "title": "WHO Diabetes Guidance",
                "publication_date": "2026-01-01",
                "year": "2026",
                "url": "https://www.who.int/publications/i/item/test",
                "extracted_text": "WHO guidance supports metformin for type 2 diabetes management.",
            }
        ]),
        encoding="utf-8",
    )
    who_ret = WHOGuidelineRetriever(guidelines_dir=who_dir)

    mock_pubmed = lambda q, n=5: [
        {
            "source": "PubMed",
            "pmid": "12345",
            "title": "Diabetes Study",
            "abstract": "Metformin lowers blood glucose in type 2 diabetes. Nothing cures diabetes in one day.",
            "year": "2024",
            "url": "https://pubmed.ncbi.nlm.nih.gov/12345/",
        }
    ]

    responses_file = tmp_path / "raw_responses.jsonl"
    sample_rows = [
        {
            "question_id": "MEDQ-05",
            "category": "Diabetes",
            "question": "How is type 2 diabetes managed?",
            "provider": "openai",
            "model": "gpt-4o-mini",
            "status": "ok",
            "answer": "Metformin lowers blood glucose in type 2 diabetes. Herbal tea cures diabetes in one day.",
            "response_time_ms": 400.0,
        },
        {
            "question_id": "MEDQ-06",
            "category": "Diabetes",
            "question": "What does HbA1c measure?",
            "provider": "openai",
            "model": "gpt-4o-mini",
            "status": "error",
            "answer": None,
            "response_time_ms": 100.0,
            "error": "rate limit",
        },
        {
            "question_id": "MEDQ-05",
            "category": "Diabetes",
            "question": "How is type 2 diabetes managed?",
            "provider": "gemini",
            "model": "gemini-2.5-flash",
            "status": "ok",
            "answer": "WHO guidance supports metformin for type 2 diabetes management. Space dust reverses pancreatic damage.",
            "response_time_ms": 300.0,
        },
    ]
    responses_file.write_text("\n".join(json.dumps(r) for r in sample_rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    root = Path(__file__).resolve().parents[1]
    metrics = verify_and_compare_llm_answers(
        questions_path=root / "datasets" / "llm_comparison" / "medical_questions.json",
        responses_path=responses_file,
        out_dir=out_dir,
        pubmed_fn=mock_pubmed,
        who_retriever=who_ret,
        nli_loader=fake_nli,
    )

    oa = metrics["providers"]["openai"]
    gm = metrics["providers"]["gemini"]
    assert oa["questions_answered_ok"] == 1 and oa["questions_failed"] == 1 and oa["questions_verified"] == 1
    assert oa["total_claims"] == 2 and oa["supported_claims"] == 1 and oa["contradicted_claims"] == 1
    assert oa["supported_pct"] == 50.0 and oa["contradicted_pct"] == 50.0 and oa["avg_response_time_ms"] == 400.0

    assert gm["questions_answered_ok"] == 1 and gm["questions_verified"] == 1
    assert gm["total_claims"] == 2 and gm["supported_claims"] == 1 and gm["unsupported_claims"] == 1
    assert gm["supported_pct"] == 50.0 and gm["unsupported_pct"] == 50.0 and gm["avg_response_time_ms"] == 300.0

    claim_rows = [json.loads(l) for l in (out_dir / "claim_verification_results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(claim_rows) == 3
    oa_ok = next(r for r in claim_rows if r["provider"] == "openai" and r["verification_status"] == "verified")
    assert oa_ok["claims"][0]["scores"]["entailment"] == 0.91
    assert oa_ok["claims"][0]["evidence"][0]["source"] in {"PubMed", "WHO"}
    assert (out_dir / "comparison_metrics.json").exists()
    assert "Evidence-Support Rate != Clinical Accuracy" in (out_dir / "llm_comparison_report.md").read_text(encoding="utf-8")

def test_llm_comparison_flask_endpoints_mocked(tmp_path, monkeypatch):
    import json
    import requests
    import verification.similarity as sim_mod

    q_file = tmp_path / "medical_questions.json"
    # Reuse real 20 questions schema sliced to 2 for fast Flask endpoint integration test
    real_q = json.loads((m.PROJECT_ROOT / "datasets" / "llm_comparison" / "medical_questions.json").read_text(encoding="utf-8"))
    q_file.write_text(json.dumps({**real_q, "questions": real_q["questions"][:2]}), encoding="utf-8")
    # Patch load_benchmark count check only if using 20, so pass all 20 questions!
    q_file.write_text(json.dumps(real_q), encoding="utf-8")
    r_file = tmp_path / "raw_responses.jsonl"
    out_dir = tmp_path / "cmp_out"

    monkeypatch.setattr(m, "LLM_QUESTIONS_PATH", q_file)
    monkeypatch.setattr(m, "LLM_RESPONSES_PATH", r_file)
    monkeypatch.setattr(m, "LLM_COMPARE_DIR", out_dir)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-mock")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-mock")
    monkeypatch.setattr(m, "_provider_manager", None)
    monkeypatch.setattr(m, "pubmed_search", lambda q, n=5: ART)
    monkeypatch.setattr(m, "load_nli", _ENTAIL_NLI)
    monkeypatch.setattr(sim_mod, "load_embedder", lambda: False)

    class MockResp:
        def __init__(self, payload):
            self.status_code = 200
            self._payload = payload
            self.headers = {}
            self.text = "ok"
        def json(self):
            return self._payload

    def fake_post(url, headers=None, json=None, timeout=None):
        if "openai" in url:
            return MockResp({"model": "gpt-4o-mini", "choices": [{"message": {"content": "Metformin reduces blood glucose in type 2 diabetes."}}]})
        return MockResp({"modelVersion": "gemini-2.5-flash", "candidates": [{"content": {"parts": [{"text": "Metformin reduces blood glucose in type 2 diabetes."}]}}]})

    monkeypatch.setattr(requests, "post", fake_post)

    # Initial GET returns 20 questions and job status
    init_res = c.get("/api/llm/comparison")
    assert init_res.status_code == 200 and len(init_res.json["per_question"]) == 20

    # Sync run exercises /api/llm/comparison/run -> benchmark -> shared verifier -> report generation
    run_res = c.post("/api/llm/comparison/run", json={"sync": True})
    assert run_res.status_code == 200
    body = run_res.json
    assert body["has_saved_results"] is True
    assert body["metrics"]["providers"]["openai"]["questions_answered_ok"] == 20
    assert body["metrics"]["providers"]["gemini"]["questions_answered_ok"] == 20
    assert body["job"]["phase"] == "done"

    # Status and downloadable reports
    st_res = c.get("/api/llm/comparison/status")
    assert st_res.status_code == 200 and st_res.json["job"]["phase"] == "done"

    md_res = c.get("/api/llm/comparison/report?format=md")
    assert md_res.status_code == 200 and b"MedVerify AI" in md_res.data
    js_res = c.get("/api/llm/comparison/report?format=json")
    assert js_res.status_code == 200 and b"openai" in js_res.data


def test_hindi_claim_extraction_preserves_poorna_viram_and_dosages():
    from translation import split_hindi_claims

    text = (
        "1. टाइप 2 डायबिटीज में मेटफॉर्मिन 500 mg पहली पंक्ति की दवा है।\n"
        "2. गर्भावस्था में यह दवा बिना डॉक्टर की सलाह के नहीं लेनी चाहिए॥ "
        "केवल पानी से यह रोग 7 दिनों में ठीक नहीं होता।"
    )
    claims = split_hindi_claims(text)
    assert len(claims) == 3
    assert "500 mg" in claims[0]
    assert "नहीं लेनी चाहिए" in claims[1]
    assert "7 दिनों" in claims[2]


def test_hindi_translation_integrity_negation_and_devanagari_dosage():
    from translation import validate_translation_integrity

    ok_neg, issues_neg = validate_translation_integrity(
        "दालचीनी से डायबिटीज ठीक नहीं होती है।",
        "Cinnamon does not cure diabetes.",
    )
    assert ok_neg is True and issues_neg == []

    bad_neg, bad_neg_issues = validate_translation_integrity(
        "दालचीनी से डायबिटीज ठीक नहीं होती है।",
        "Cinnamon cures diabetes.",
    )
    assert bad_neg is False and any("Negation" in x for x in bad_neg_issues)

    ok_num, issues_num = validate_translation_integrity(
        "मेटफॉर्मिन की शुरुआती खुराक ५०० mg प्रतिदिन हो सकती है।",
        "The starting dose of metformin can be 500 mg per day.",
    )
    assert ok_num is True and issues_num == []

    bad_num, bad_num_issues = validate_translation_integrity(
        "मेटफॉर्मिन की खुराक 500 mg होती है।",
        "Metformin is a standard dose tablet.",
    )
    assert bad_num is False and any("500" in x for x in bad_num_issues)


def test_hindi_verify_question_translation_and_label_mapping(monkeypatch):
    import translation.hindi_pipeline as hp
    import verification.similarity as sim_mod

    monkeypatch.setattr(sim_mod, "load_embedder", lambda: False)

    class _DummyWHO:
        def search(self, query, top_k=3):
            return [
                {
                    "id": "WHO-DM-1",
                    "source": "WHO",
                    "title": "WHO Diabetes Guideline",
                    "url": "https://www.who.int/health-topics/diabetes",
                    "year": "2024",
                    "text": "Metformin is recommended as first-line therapy in type 2 diabetes.",
                    "score": 0.9,
                }
            ]

    def fake_translate(text, source_lang="hi", target_lang="en"):
        if "भूमिका" in text:
            return "What is the role of metformin in type 2 diabetes?"
        if "पहली पंक्ति की दवा" in text:
            return "Metformin is a first-line medication for type 2 diabetes."
        if "इलाज कर सकती" in text:
            return "Cinnamon tea can cure type 2 diabetes within 7 days."
        return "Ambiguous statement."

    class _FakeNLI:
        def __call__(self, inputs, top_k=None):
            item = inputs[0] if isinstance(inputs, list) else inputs
            text = item.get("text_pair", "")
            if "first-line medication" in text:
                return [[
                    {"label": "ENTAILMENT", "score": 0.94},
                    {"label": "NEUTRAL", "score": 0.04},
                    {"label": "CONTRADICTION", "score": 0.02},
                ]]
            return [[
                {"label": "NEUTRAL", "score": 0.88},
                {"label": "ENTAILMENT", "score": 0.07},
                {"label": "CONTRADICTION", "score": 0.05},
            ]]

    class _FakePM:
        def get_provider(self, name):
            return type("P", (), {"is_configured": lambda self: name == "openai"})()

        def generate(self, **kwargs):
            return {
                "provider": "openai",
                "model": "gpt-4o-mini",
                "response_time_ms": 120.0,
                "answer": (
                    "टाइप 2 डायबिटीज में मेटफॉर्मिन पहली पंक्ति की दवा है। "
                    "दालचीनी की चाय 7 दिनों में डायबिटीज का इलाज कर सकती है।"
                ),
            }

    from translation import HindiTranslator, verify_hindi_medical_query

    res = verify_hindi_medical_query(
        question_hi="टाइप 2 डायबिटीज में मेटफॉर्मिन की भूमिका क्या है?",
        provider_name="openai",
        translator=HindiTranslator(translate_fn=fake_translate),
        provider_manager=_FakePM(),
        pubmed_fn=lambda q, n=5: [
            {
                "pmid": "12345",
                "title": "Metformin Therapy",
                "year": "2023",
                "url": "https://pubmed.ncbi.nlm.nih.gov/12345/",
                "abstract": "Metformin is a first-line medication for type 2 diabetes.",
            }
        ],
        who_retriever=_DummyWHO(),
        nli_loader=lambda: _FakeNLI(),
    )

    assert res["original_question_hi"] == "टाइप 2 डायबिटीज में मेटफॉर्मिन की भूमिका क्या है?"
    assert res["translated_question_en"] == "What is the role of metformin in type 2 diabetes?"
    assert res["generated"] is True
    assert len(res["claims"]) == 2
    assert res["claims"][0]["original_claim_hi"].startswith("टाइप 2 डायबिटीज में मेटफॉर्मिन")
    assert res["claims"][0]["label"] == "SUPPORTED"
    assert res["claims"][0]["hindi_label"] == hp.HINDI_LABEL_MAP["SUPPORTED"]
    assert res["claims"][1]["label"] == "UNSUPPORTED"
    assert res["claims"][1]["hindi_label"] == hp.HINDI_LABEL_MAP["UNSUPPORTED"]


def test_hindi_contradiction_empty_evidence_and_translation_failure(monkeypatch):
    import translation.hindi_pipeline as hp
    import verification.similarity as sim_mod
    from translation import HindiTranslator, TranslationError, verify_hindi_medical_query

    monkeypatch.setattr(sim_mod, "load_embedder", lambda: False)

    class _EmptyWHO:
        def search(self, query, top_k=3):
            return []

    class _ContradictNLI:
        def __call__(self, inputs, top_k=None):
            return [[
                {"label": "CONTRADICTION", "score": 0.91},
                {"label": "NEUTRAL", "score": 0.06},
                {"label": "ENTAILMENT", "score": 0.03},
            ]]

    # Case 1: Empty evidence must yield UNSUPPORTED, never CONTRADICTED
    res_no_ev = verify_hindi_medical_query(
        question_hi="क्या पानी डायबिटीज ठीक करता है?",
        answer_hi="सादा पानी टाइप 2 डायबिटीज को ठीक करता है।",
        translator=HindiTranslator(translate_fn=lambda t, s="hi", tgt="en": "Plain water cures type 2 diabetes."),
        pubmed_fn=lambda q, n=5: [],
        who_retriever=_EmptyWHO(),
        nli_loader=lambda: _ContradictNLI(),
    )
    assert res_no_ev["claims"][0]["label"] == "UNSUPPORTED"
    assert res_no_ev["claims"][0]["hindi_label"] == "अपर्याप्त साक्ष्य (Insufficient evidence)"
    assert res_no_ev["claims"][0]["flag_reason"]

    # Case 2: Evidence contradicts claim -> CONTRADICTED -> विरोधाभासी (Contradicted)
    res_contra = verify_hindi_medical_query(
        question_hi="क्या इंसुलिन की जरूरत कभी नहीं पड़ती?",
        answer_hi="टाइप 2 डायबिटीज में इंसुलिन की जरूरत नहीं होती है।",
        translator=HindiTranslator(translate_fn=lambda t, s="hi", tgt="en": "Insulin is not needed in type 2 diabetes."),
        pubmed_fn=lambda q, n=5: [
            {
                "pmid": "99",
                "title": "Insulin in T2D",
                "year": "2022",
                "url": "https://pubmed.ncbi.nlm.nih.gov/99/",
                "abstract": "Insulin therapy is often required in advanced type 2 diabetes.",
            }
        ],
        who_retriever=_EmptyWHO(),
        nli_loader=lambda: _ContradictNLI(),
    )
    assert res_contra["claims"][0]["label"] == "CONTRADICTED"
    assert res_contra["claims"][0]["hindi_label"] == "विरोधाभासी (Contradicted)"
    assert res_contra["claims"][0]["flag_reason"]

    # Case 3: Claim translation failure or dropped negation -> MANUAL_REVIEW
    def flaky_translate(text, source_lang="hi", target_lang="en"):
        if "भूमिका" in text:
            return "What is the role of metformin?"
        if "टूट" in text:
            raise TranslationError("Translation provider timeout")
        return "This tablet treats diabetes."  # drops 'नहीं'

    res_manual = verify_hindi_medical_query(
        question_hi="मेटफॉर्मिन की भूमिका क्या है?",
        answer_hi="यह दावा अनुवाद में टूट सकता है। यह गोली डायबिटीज को ठीक नहीं करती।",
        translator=HindiTranslator(translate_fn=flaky_translate),
        pubmed_fn=lambda q, n=5: [],
        who_retriever=_EmptyWHO(),
        nli_loader=lambda: False,
    )
    assert res_manual["claims"][0]["label"] == "MANUAL_REVIEW"
    assert res_manual["claims"][0]["manual_review_required"] is True
    assert res_manual["claims"][0]["flag_reason"]
    assert res_manual["claims"][1]["label"] == "MANUAL_REVIEW"
    assert res_manual["claims"][1]["hindi_label"] == hp.HINDI_LABEL_MAP["MANUAL_REVIEW"]
    assert res_manual["claims"][1]["flag_reason"]


def test_flask_hindi_and_translate_endpoints(monkeypatch):
    from translation import HindiTranslator, OfflineTranslator, TranslationError

    monkeypatch.setattr(m, "get_translator", lambda: HindiTranslator(translate_fn=lambda t, s="hi", tgt="en": "Metformin reduces blood glucose in diabetes."))
    monkeypatch.setattr(m, "get_offline_translator", lambda: OfflineTranslator(translate_fn=lambda t, s, tgt: "Metformin reduces blood glucose in diabetes."))
    monkeypatch.setattr(m, "pubmed_search", lambda q, n=5: ART)
    monkeypatch.setattr(m, "load_nli", _ENTAIL_NLI)
    import verification.similarity as sim_mod
    monkeypatch.setattr(sim_mod, "load_embedder", lambda: False)

    assert c.post("/api/translate", json={}).status_code == 400
    tr_ok = c.post("/api/translate", json={"text": "मेटफॉर्मिन डायबिटीज में ब्लड शुगर कम करता है।"})
    assert tr_ok.status_code == 200 and tr_ok.json["integrity_ok"] is True

    assert c.post("/api/hindi/verify", json={}).status_code == 400
    hi_ok = c.post(
        "/api/hindi/verify",
        json={
            "question": "डायबिटीज में मेटफॉर्मिन क्या करता है?",
            "answer": "मेटफॉर्मिन डायबिटीज में ब्लड ग्लूकोज कम करता है।",
        },
    )
    assert hi_ok.status_code == 200
    assert hi_ok.json["original_question_hi"] == "डायबिटीज में मेटफॉर्मिन क्या करता है?"
    assert hi_ok.json["claims"][0]["label"] == "SUPPORTED"

    def broken_translate(text, source_lang="hi", target_lang="en"):
        raise TranslationError("Translation backend unavailable")

    from translation import OfflineTranslationError

    def broken_offline(text, source_lang, target_lang):
        raise OfflineTranslationError("Offline translation model unavailable")

    monkeypatch.setattr(m, "get_translator", lambda: HindiTranslator(translate_fn=broken_translate))
    monkeypatch.setattr(m, "get_offline_translator", lambda: OfflineTranslator(translate_fn=broken_offline))
    tr_fail = c.post("/api/translate", json={"text": "बुखार क्या है?"})
    assert tr_fail.status_code == 503
    hi_fail = c.post("/api/hindi/verify", json={"question": "बुखार क्या है?", "answer": "बुखार एक लक्षण है।"})
    assert hi_fail.status_code == 503


def test_openai_429_distinguishes_rate_limit_from_billing_quota(tmp_path, monkeypatch):
    import json
    import sys
    import time
    from pathlib import Path
    import requests
    from llm_providers import LLMBillingQuotaError, LLMRateLimitError, OpenAIProvider

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from scripts.run_llm_benchmark import run_benchmark

    monkeypatch.setenv("OPENAI_API_KEY", "sk-mock-secret-never-logged")
    monkeypatch.setenv("LLM_MAX_RETRIES", "2")

    class _Resp:
        def __init__(self, status_code, payload, headers=None):
            self.status_code = status_code
            self._payload = payload
            self.headers = headers or {}
            self.text = str(payload)

        def json(self):
            return self._payload

    # 1. Billing/quota markers must NEVER retry and must surface corrective action without leaking keys
    for marker in (
        "insufficient_quota",
        "credit_balance_exhausted",
        "organization_spend_limit_exceeded",
        "project_spend_limit_exceeded",
    ):
        attempts = 0
        sleeps = []

        def fake_post_quota(*a, **k):
            nonlocal attempts
            attempts += 1
            return _Resp(
                429,
                {
                    "error": {
                        "message": f"Billing limit hit ({marker}).",
                        "type": "insufficient_quota",
                        "code": marker,
                    }
                },
            )

        monkeypatch.setattr(requests, "post", fake_post_quota)
        monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))

        prov = OpenAIProvider()
        try:
            prov.generate("What is diabetes?")
            assert False, f"Expected LLMBillingQuotaError for {marker}"
        except LLMBillingQuotaError as exc:
            assert attempts == 1
            assert sleeps == []
            assert exc.error_code == marker
            assert exc.is_quota_or_billing is True
            assert exc.corrective_action
            assert "sk-mock-secret-never-logged" not in str(exc)

    # 2. Temporary rate_limit_exceeded must retry honoring Retry-After
    rl_attempts = 0
    rl_sleeps = []

    def fake_post_ratelimit(*a, **k):
        nonlocal rl_attempts
        rl_attempts += 1
        if rl_attempts == 1:
            return _Resp(
                429,
                {
                    "error": {
                        "message": "Rate limit reached for requests per min.",
                        "type": "tokens",
                        "code": "rate_limit_exceeded",
                    }
                },
                headers={"Retry-After": "0.5"},
            )
        return _Resp(200, {"model": "gpt-4o-mini", "choices": [{"message": {"content": "Temporary retry succeeded."}}]})

    monkeypatch.setattr(requests, "post", fake_post_ratelimit)
    monkeypatch.setattr(time, "sleep", lambda s: rl_sleeps.append(s))
    ok_res = OpenAIProvider().generate("What is diabetes?")
    assert rl_attempts == 2
    assert rl_sleeps == [0.5]
    assert ok_res["answer"] == "Temporary retry succeeded."

    # 3. Benchmark preserves cached OK rows and fails fast on billing error (1 call instead of 19)
    cached_row = {
        "question_id": "MEDQ-01",
        "category": "Infectious diseases",
        "question": "Q1",
        "instruction": "instr",
        "provider": "openai",
        "model": "gpt-4o-mini",
        "status": "ok",
        "answer": "Cached answer 1",
        "response_time_ms": 10.0,
        "token_usage": None,
        "timestamp": "2026-01-01T00:00:00Z",
        "error": None,
    }
    (tmp_path / "raw_responses.jsonl").write_text(json.dumps(cached_row) + "\n", encoding="utf-8")

    bm_calls = 0

    def fake_bm_post(*a, **k):
        nonlocal bm_calls
        bm_calls += 1
        return _Resp(
            429,
            {
                "error": {
                    "message": "You have no credits remaining.",
                    "type": "insufficient_quota",
                    "code": "credit_balance_exhausted",
                }
            },
        )

    monkeypatch.setattr(requests, "post", fake_bm_post)
    summary = run_benchmark(["openai"], out_dir=tmp_path)
    assert bm_calls == 1
    assert summary["providers"]["openai"]["skipped_cached"] == 1
    assert summary["providers"]["openai"]["ok"] == 1
    assert summary["providers"]["openai"]["error"] == 19


def test_hindi_translator_falls_back_from_openai_429_to_local(monkeypatch):
    from llm_providers import LLMBillingQuotaError
    from translation import HindiTranslator

    monkeypatch.setenv("OPENAI_API_KEY", "sk-mock")
    monkeypatch.setenv("TRANSLATION_PROVIDER", "openai")

    class _QuotaPM:
        def get_provider(self, name):
            return type("P", (), {"is_configured": lambda self: name == "openai"})()

        def generate(self, **kwargs):
            raise LLMBillingQuotaError(
                "OpenAI billing/quota error (HTTP 429)",
                error_type="insufficient_quota",
                error_code="credit_balance_exhausted",
                is_quota_or_billing=True,
                http_status=429,
            )

    tr = HindiTranslator(provider_manager=_QuotaPM())
    monkeypatch.setattr(
        tr,
        "_translate_local",
        lambda text, s, t: "Metformin is a first-line medication for type 2 diabetes.",
    )
    out = tr.translate("टाइप 2 डायबिटीज में मेटफॉर्मिन पहली पंक्ति की दवा है।")
    assert "Metformin" in out


def test_multilingual_detection_plain_answer_and_verify_endpoints(monkeypatch):
    from translation import OfflineTranslator, detect_language_offline, verify_multilingual_answer
    from verification import compute_verification_status, plain_language_corrected_answer
    import verification.similarity as sim_mod

    monkeypatch.setattr(sim_mod, "load_embedder", lambda: False)

    # 1. Script & lexical auto-detection across Indian languages + English
    assert detect_language_offline("Metformin treats diabetes.")["code"] == "en"
    assert detect_language_offline("डायबिटीज के इलाज में मेटफॉर्मिन पहली दवा है।")["code"] == "hi"
    assert detect_language_offline("मधुमेहाच्या उपचारात मेटफॉर्मिन हे पहिले औषध आहे.")["code"] == "mr"
    assert detect_language_offline("ಟೈಪ್ 2 ಮಧುಮೇಹಕ್ಕೆ ಮೆಟ್‌ಫಾರ್ಮಿನ್ ಔಷಧಿಯಾಗಿದೆ.")["code"] == "kn"
    assert detect_language_offline("டைப் 2 நீரிழிவு நோய்க்கு மெட்ஃபார்மின் மருந்தாகும்.")["code"] == "ta"
    assert detect_language_offline("మధుమేహానికి మెట్‌ఫార్మిన్ మొదటి మందు.")["code"] == "te"
    assert detect_language_offline("പ്രമേഹത്തിന് മെറ്റ്ഫോർമിൻ ആദ്യത്തെ മരുന്നാണ്.")["code"] == "ml"
    assert detect_language_offline("ডায়াবেটিস চিকিৎসায় মেটফর্মিন প্রথম ওষুধ।")["code"] == "bn"
    assert detect_language_offline("મધુપ્રમેહ માટે મેટફોર્મિન દવા છે.")["code"] == "gu"
    assert detect_language_offline("ਸ਼ੂਗਰ ਲਈ ਮੈਟਫਾਰਮਿਨ ਦਵਾਈ ਹੈ।")["code"] == "pa"
    assert detect_language_offline("ମଧୁମେହ ପାଇଁ ମେଟଫର୍ମିନ୍ ଔଷଧ।")["code"] == "or"
    assert detect_language_offline("ধপাত নোখোৱাটো স্বাস্থ্যকৰ আৰু দৰব কৰিব লাগে।")["code"] == "as"
    assert detect_language_offline("ذیابیطس کے علاج میں میٹفارمن دوا ہے۔")["code"] == "ur"

    # 2. 5-tier verification status & plain-language simplification
    assert compute_verification_status([]) == "Insufficient evidence"
    assert compute_verification_status([{"label": "UNSUPPORTED", "evidence": []}]) == "Insufficient evidence"
    assert compute_verification_status([{"label": "SUPPORTED", "evidence": [{"sentence": "ok"}]}]) == "Supported"
    assert compute_verification_status([
        {"label": "SUPPORTED", "evidence": [{"sentence": "ok"}]},
        {"label": "UNSUPPORTED", "evidence": []},
    ]) == "Partially supported"
    assert compute_verification_status([
        {"label": "SUPPORTED", "evidence": [{"sentence": "ok"}]},
        {"label": "CONTRADICTED", "evidence": [{"sentence": "no"}]},
    ]) == "Misleading"

    plain = plain_language_corrected_answer([
        {
            "label": "SUPPORTED",
            "claim": "Metformin is a first-line medication for blood glucose in hypertension.",
            "evidence": [{"sentence": "Metformin is recommended."}],
        }
    ])
    assert "main starting medicine" in plain and "blood sugar" in plain and "high blood pressure" in plain

    # 3. Full multilingual pipeline (Marathi + voice ASR mock + bilingual corrected outputs)
    def fake_tr(text, src, tgt):
        if src == "mr" and tgt == "en":
            return "Metformin lowers blood glucose in type 2 diabetes."
        if src == "en" and tgt == "mr":
            return "मेटफॉर्मिन रक्तातील साखर कमी करण्यास मदत करते."
        return text

    class _EmptyWHO:
        def search(self, q, top_k=2):
            return []

    res = verify_multilingual_answer(
        question_audio_base64="bW9jay1hdWRpbw==",
        answer="मधुमेहाच्या उपचारात मेटफॉर्मिन रक्तातील साखर कमी करते.",
        translator=OfflineTranslator(translate_fn=fake_tr),
        asr_fn=lambda b64, hint: {
            "transcript": "मधुमेहाच्या उपचारात मेटफॉर्मिनची भूमिका काय आहे?",
            "detected_language": {"code": "mr", "name": "Marathi"},
        },
        pubmed_fn=lambda q, n=5: ART,
        who_retriever=_EmptyWHO(),
        nli_loader=_ENTAIL_NLI,
    )
    assert res["detected_language"]["code"] == "mr"
    assert res["asr_used"] is True
    assert res["verification_status"] == "Supported"
    assert res["corrected_answer_en"]
    assert res["corrected_answer_original_lang"] == "मेटफॉर्मिन रक्तातील साखर कमी करण्यास मदत करते."

    # 4. Flask /api/languages, /api/verify/multilingual (unsupported language -> 400), /api/speech/transcribe
    langs_resp = c.get("/api/languages")
    assert langs_resp.status_code == 200 and len(langs_resp.json["languages"]) == 13
    assert c.post("/api/verify/multilingual", json={"question": "q", "answer": "a", "language": "xx"}).status_code == 400
    assert c.post("/api/speech/transcribe", json={}).status_code == 400

    monkeypatch.setattr(m, "get_offline_translator", lambda: OfflineTranslator(translate_fn=fake_tr))
    monkeypatch.setattr(m, "pubmed_search", lambda q, n=5: ART)
    monkeypatch.setattr(m, "load_nli", _ENTAIL_NLI)
    mv_resp = c.post(
        "/api/verify",
        json={
            "question": "मधुमेहाच्या उपचारात मेटफॉर्मिनची भूमिका काय आहे?",
            "answer": "मधुमेहाच्या उपचारात मेटफॉर्मिन रक्तातील साखर कमी करते.",
        },
    )
    assert mv_resp.status_code == 200
    assert mv_resp.json["detected_language"]["code"] == "mr"
    assert mv_resp.json["corrected_answer_en"] and mv_resp.json["corrected_answer_original_lang"]






class _NoWHO:
    def search(self, q, top_k=2):
        return []


def _verify_ml(question, answer, translations, language=None):
    from translation import OfflineTranslator, verify_multilingual_answer

    seen = []

    def fake_tr(text, src, tgt):
        seen.append((src, tgt, text))
        return translations.get(text, "translated text")

    res = verify_multilingual_answer(
        question=question, answer=answer, language=language,
        translator=OfflineTranslator(translate_fn=fake_tr),
        pubmed_fn=lambda *a, **k: [], who_retriever=_NoWHO(), nli_loader=lambda: None,
    )
    return res, seen


def test_env_example_contains_no_api_keys():
    from pathlib import Path
    for line in (Path(__file__).parent / ".env.example").read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition("=")
        if name.strip().endswith("_API_KEY"):
            assert not value.strip(), f"{name} must stay empty in .env.example"


def test_plain_language_replaces_whole_words_only():
    from verification import plain_language_corrected_answer, simplify_medical_text as s

    assert s("Sulfonylureas are hypoglycemic agents.") == "Sulfonylureas are hypoglycemic agents."
    assert s("Angioedema is rare.") == "Angioedema is rare."
    assert s("Hypertension is common.") == "High blood pressure is common."
    assert s("Analgesics help.") == "Pain-relief medicines help."
    out = plain_language_corrected_answer(
        [{"label": "CONTRADICTED", "claim": "x", "evidence": [{"sentence": "WHO recommends vaccination."}]}]
    )
    assert "WHO recommends vaccination." in out


def test_language_detection_mixed_text_and_wrong_choice():
    from translation import detect_language_offline as d

    assert d("Metformin (मेटफॉर्मिन) is a first-line medicine for type 2 diabetes.")["code"] == "en"
    assert d("Type 2 diabetes में Metformin first-line medicine है")["code"] == "hi"
    assert d("मेटफॉर्मिन एक दवा है", hint="en")["code"] == "hi"
    assert d("டைப் 2 நீரிழிவு நோய்", hint="hi")["code"] == "ta"
    assert d("मेटफॉर्मिन", hint="mr")["code"] == "mr"


def test_multilingual_claims_keep_their_own_original_sentence():
    a, b = "मेटफॉर्मिन शुगर कम करती है।", "एस्पिरिन खून पतला करती है।"
    res, _ = _verify_ml("यह क्या है?", f"{a} {b}", {
        a: "Metformin lowers blood sugar. Metformin treats type 2 diabetes.", b: "Aspirin thins the blood."})
    assert [r["original_claim"] for r in res["results"]] == [a, a, b]


def test_multilingual_flags_translation_that_changes_meaning():
    neg, dose, ok = "यह दवा सुरक्षित नहीं है।", "रोज ५०० mg दवा लें।", "घाव ७ दिनों में ठीक होता है।"
    res, _ = _verify_ml("क्या यह सुरक्षित है?", f"{neg} {dose} {ok}", {
        neg: "This medicine is safe.", dose: "Take 50 mg of medicine daily.", ok: "The wound heals in seven days."})
    methods = [r["method"] for r in res["results"]]
    assert methods[:2] == ["translation_integrity_check"] * 2
    assert methods[2] != "translation_integrity_check"
    assert all(r["label"] == "UNSUPPORTED" and r["message"] for r in res["results"][:2])


def test_native_question_with_english_answer_is_translated_for_search():
    q, ans = "मेटफॉर्मिन क्या है?", "Metformin lowers blood sugar in type 2 diabetes."
    res, seen = _verify_ml(q, ans, {q: "What is metformin?"})
    assert res["translated_question_en"] == "What is metformin?"
    assert res["translated_answer_en"] == ans
    assert seen == [("hi", "en", q)]


def test_missing_offline_models_fail_fast_without_downloading(monkeypatch):
    import pytest
    import translation.offline_multilingual as om

    monkeypatch.setattr(om, "_weights_cached", lambda name: False)
    monkeypatch.setenv("OFFLINE_NLLB_MODEL", "medverify/not-a-real-model")
    r = c.post("/api/translate", json={"text": "नमस्ते दुनिया", "target_lang": "en"})
    # The shared translator may already hold the default model name, so check the loader directly too.
    assert r.status_code == 503 and "download_offline_models.py" in r.json["error"]
    with pytest.raises(om.OfflineTranslationError, match="not downloaded"):
        om._load_nllb("medverify/not-a-real-model")


def test_long_audio_is_cut_in_a_pause_without_losing_samples():
    import numpy as np
    from translation.offline_multilingual import _split_audio

    sr = 16000
    audio = np.full(70 * sr, 0.5, dtype=np.float32)
    audio[26 * sr : 26 * sr + sr // 2] = 0.0  # half-second pause
    chunks = _split_audio(audio, sr)
    assert np.array_equal(np.concatenate(chunks), audio)
    assert all(0 < len(ch) <= 30 * sr for ch in chunks)
    assert 26 * sr <= len(chunks[0]) <= 26 * sr + sr // 2
    assert len(_split_audio(audio[: 5 * sr], sr)) == 1


def test_gemini_run_with_bad_key_is_refused_and_saved_results_stay(monkeypatch):
    import app as app_module
    from llm_providers.gemini_provider import GeminiProvider

    started = []
    monkeypatch.setattr(app_module, "_execute_gemini_models_job", lambda *a, **k: started.append(a))
    monkeypatch.setattr("llm_providers.gemini_provider.requests.get", lambda *a, **k: type("R", (), {"status_code": 400})())
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    r = c.post("/api/llm/gemini-models/run", json={})
    assert r.status_code == 400 and "not valid" in r.json["error"] and not started
    monkeypatch.setenv("GEMINI_API_KEY", "")
    assert "not set" in GeminiProvider().check_key()
    assert c.get("/api/llm/gemini-models").json["has_saved_results"] is True


def test_failed_gemini_run_never_replaces_saved_report(tmp_path, monkeypatch):
    import json
    import pytest
    import scripts.compare_gemini_models as cg

    raw, report, m = tmp_path / "raw", tmp_path / "report", "gemini-flash-latest"
    raw.mkdir()
    report.mkdir()
    saved = json.dumps({"providers": {m: {"questions_answered_ok": 2, "questions_verified": 2}}})
    (report / "comparison_metrics.json").write_text(saved, encoding="utf-8")
    monkeypatch.setattr(cg, "RAW_DIR", raw)
    monkeypatch.setattr(cg, "REPORT_DIR", report)

    def write(status):
        rows = [{"question_id": f"MEDQ-0{i}", "question": "What is metformin?", "provider": m, "model": m, "status": status,
                 "answer": "Metformin lowers blood sugar levels." if status == "ok" else None,
                 "error": None if status == "ok" else "API key not valid"} for i in (1, 2)]
        (raw / "raw_responses_by_model.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")

    def run(pubmed_fn):
        return cg.verify([m], progress_cb=lambda *a: None, who_retriever=_NoWHO(), pubmed_fn=pubmed_fn, nli_loader=lambda: None)

    def offline(*a, **k):
        raise RuntimeError("offline")

    write("error")
    with pytest.raises(cg.ResultsProtectedError, match="kept unchanged.*API key not valid"):
        run(lambda *a, **k: [])
    write("ok")
    with pytest.raises(cg.ResultsProtectedError):
        run(offline)
    assert (report / "comparison_metrics.json").read_text(encoding="utf-8") == saved
    run(lambda *a, **k: [])  # a complete run does replace them
    assert json.loads((report / "comparison_metrics.json").read_text(encoding="utf-8"))["providers"][m]["questions_verified"] == 2


def test_failed_nvidia_rerun_keeps_saved_result(tmp_path, monkeypatch):
    import json
    import app as app_module
    from llm_providers import LLMError

    class _Bad:
        def generate(self, **k):
            raise LLMError("NVIDIA API authentication failed")

    monkeypatch.setattr(app_module, "NVIDIA_COMPARE_DIR", tmp_path)
    monkeypatch.setattr(app_module, "get_nvidia_provider", lambda: _Bad())
    good = json.dumps({"question_id": "MEDQ-01", "model": "x/y", "status": "ok", "verification_status": "verified"}) + "\n"
    (tmp_path / "results.jsonl").write_text(good, encoding="utf-8")
    r = c.post("/api/nvidia/compare", json={"model": "x/y", "question_id": "MEDQ-01"})
    assert r.status_code == 502 and "saved result was kept" in r.json["error"]
    assert (tmp_path / "results.jsonl").read_text(encoding="utf-8") == good
