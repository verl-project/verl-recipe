from bidirl.models import (
    CommunicationModel,
    LinearMemoryModel,
    MemoryFeatures,
    OnlineRate,
    PhaseFeatures,
    PhaseTimeModel,
)


def test_time_model_calibrates_sides_independently_and_serializes():
    model = PhaseTimeModel({"rollout": (1.0, 2.0, 0.01)}, alpha=0.5)
    features = PhaseFeatures(items=8, tokens=128, devices=4)
    baseline = model.predict_seconds("rollout", features, side="primary")
    model.observe("rollout", features, baseline * 2, side="aux")

    assert model.predict_seconds("rollout", features, side="primary") == baseline
    assert model.predict_seconds("rollout", features, side="aux") > baseline
    restored = PhaseTimeModel.from_dict(model.to_dict())
    assert restored.to_dict() == model.to_dict()


def test_memory_and_communication_models_fail_closed():
    memory = LinearMemoryModel(1.0, 0.5, 0.0, 0.0, minimum_guard_gib=2.0)
    features = MemoryFeatures(samples=4, token_sum=100, token_square_sum=10_000)
    assert memory.required_gib(features) == 5.0
    assert not memory.fits(features, free_gib=4.9)
    communication = CommunicationModel(0.1, 10.0, switch_in_s=1.0, switch_out_s=2.0)
    assert communication.borrow_overhead_seconds(10.0) == 4.1


def test_online_rate_requires_an_observation_before_prediction():
    rate = OnlineRate(alpha=0.5)
    assert rate.predict_seconds(10) is None
    assert rate.observe(10, 2.0) == 5.0
    assert rate.predict_seconds(10) == 2.0
