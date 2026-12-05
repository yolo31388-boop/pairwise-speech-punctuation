import pytest
import ai.speechpunct as mod

CASES = [
    ("spp_pause_threshold", (1,)),
    ("spp_semantic_cut", (1,)),
    ("spp_audio_order", (1,)),
    ("spp_user_punct_keep", (1,)),
    ("spp_empty_hint", (1,)),
    ("spp_segment_merge", (1,)),
    ("load_speechpunct", (1,)),
    ("build_speechpunct", (1,)),
    ("render_speechpunct", (1,)),
    ("validate_speechpunct", (1,)),
    ("metrics_speechpunct", (1,)),
    ("audit_speechpunct", (1,)),
    ("fallback_speechpunct", (1,)),
    ("determinism_speechpunct", (1,)),
    ("replay_speechpunct", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
