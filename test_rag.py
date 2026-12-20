from rag import chat_request, extract_allergies, retrieve, run, validate

STREP_NOTE = "24F, sore throat and fever 2 days, tonsillar exudate, no cough. Rapid strep positive. Hives with PCN."


def test_retrieves_the_matching_condition_first():
    hits = retrieve(STREP_NOTE)
    assert hits[0]["id"] == "strep-pharyngitis"


def test_off_topic_query_abstains():
    assert retrieve("Please reset my router password and update the wifi firmware") == []


def test_allergy_extraction_three_states():
    assert extract_allergies("Hives with PCN.") == ["pcn"]
    assert extract_allergies("NKDA. Cough 3 days.") == []
    assert extract_allergies("Cough 3 days.") is None


def test_validator_drops_uncited_and_unsupported_drugs():
    hits = [{"id": "a", "text": "First-line: amoxicillin."}]
    recs = [
        {"drug": "amoxicillin", "citation": "a"},
        {"drug": "amoxicillin", "citation": "made-up"},
        {"drug": "vancomycin", "citation": "a"},
    ]
    kept, dropped = validate(recs, hits)
    assert kept == [{"drug": "amoxicillin", "citation": "a"}]
    assert len(dropped) == 2


def test_offline_pipeline_blocks_penicillin_and_keeps_the_alternative():
    out = run(STREP_NOTE)
    status = {r["drug"]: r["status"] for r in out["recommendations"]}
    assert status["amoxicillin"] == "block"
    assert status["azithromycin"] == "ok"


def test_openrouter_request_pins_one_provider_with_no_fallback():
    url, headers, body = chat_request("hi", {"OPENROUTER_API_KEY": "k"})
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert body["model"] == "qwen/qwen3-30b-a3b-instruct-2507"
    assert body["provider"] == {"only": ["nebius"], "allow_fallbacks": False,
                                "require_parameters": True, "data_collection": "deny"}
    assert headers["Authorization"] == "Bearer k"


def test_hf_request_pins_provider_in_model_name():
    url, _, body = chat_request("hi", {"HF_TOKEN": "t"})
    assert url == "https://router.huggingface.co/v1/chat/completions"
    assert body["model"] == "Qwen/Qwen3-30B-A3B-Instruct-2507:nebius"


def fake_api(monkeypatch, content):
    import io, json as j, urllib.request
    reply = j.dumps({"choices": [{"message": {"content": content}}]}).encode()
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout: io.BytesIO(reply))
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake")


def test_llm_path_validator_removes_what_the_model_made_up(monkeypatch):
    fake_api(monkeypatch, '{"summary": "s", "condition": "Strep", "recommendations": ['
             '{"drug": "amoxicillin", "citation": "strep-pharyngitis"},'
             '{"drug": "azithromycin", "citation": "invented-id"},'
             '{"drug": "vancomycin", "citation": "strep-pharyngitis"}]}')
    off = [r["drug"] for r in run(STREP_NOTE, use_llm=True, validator=False)["recommendations"]]
    on = run(STREP_NOTE, use_llm=True)
    assert off == ["amoxicillin", "azithromycin", "vancomycin"]
    assert [(r["drug"], r["status"]) for r in on["recommendations"]] == [("amoxicillin", "block")]
    assert len(on["dropped"]) == 2
    assert on["mode"].startswith("openrouter:")


def test_llm_non_json_reply_gives_no_recommendation(monkeypatch):
    fake_api(monkeypatch, "Sure! I recommend amoxicillin.")
    out = run(STREP_NOTE, use_llm=True)
    assert out["condition"] == "INVALID_OUTPUT" and out["recommendations"] == []


def test_local_ollama_request_when_model_set():
    url, headers, body = chat_request("hi", {"OLLAMA_MODEL": "qwen3:4b-instruct-2507-q4_K_M", "OPENROUTER_API_KEY": "k"})
    assert url == "http://localhost:11434/v1/chat/completions"
    assert body["model"] == "qwen3:4b-instruct-2507-q4_K_M"
    assert "provider" not in body
