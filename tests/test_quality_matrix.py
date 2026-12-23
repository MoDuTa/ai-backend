from ai_backend.training.feature_coverage import MonthQuality
from ai_backend.ui.quality_matrix import matrix_html


def test_period_matrix_validity_and_escaped_labels():
    data = (MonthQuality("2024-03", "검증", "T02", 20, (), {"a": 15, "b": 0},
                         {"target_rental_0_30": 15}),)
    missing = matrix_html(data, {"a": "<abc>"})
    assert "25.00%" in missing and "100.00%" in missing
    assert "&lt;abc&gt;" in missing and "<abc>" not in missing
    targets = matrix_html(data, {"rental_0_30": "대여"}, True)
    assert "75.00%" in targets and "대여" in targets
    assert "유효 15 / 20행" in targets
