import pytest
import ai.outpaint as mod

CASES = [
    ("otp_keep_pixels", (1,)),
    ("otp_edge_feather", (1,)),
    ("otp_canvas_ratio", (1,)),
    ("otp_export_profile", (1,)),
    ("otp_undo_original", (1,)),
    ("otp_version_parallel", (1,)),
    ("load_outpaint", (1,)),
    ("build_outpaint", (1,)),
    ("render_outpaint", (1,)),
    ("validate_outpaint", (1,)),
    ("metrics_outpaint", (1,)),
    ("audit_outpaint", (1,)),
    ("fallback_outpaint", (1,)),
    ("determinism_outpaint", (1,)),
    ("replay_outpaint", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
