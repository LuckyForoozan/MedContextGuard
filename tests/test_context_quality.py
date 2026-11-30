import context_quality as cq


def test_year_parsing():
    assert cq._year("20250617") == 2025
    assert cq._year("2022") == 2022
    assert cq._year("2025-03-04") == 2025
    assert cq._year("") is None


def test_weights_sum_to_one():
    assert abs(sum(cq.WEIGHTS.values()) - 1.0) < 1e-9