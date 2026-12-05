from collections import Counter

import pytest

from thai_codeswitch_asr.manifest import Source, Split, Utterance
from thai_codeswitch_asr.metrics import DensityBucket
from thai_codeswitch_asr.mixing import MixError, MixSettings, TrainingMix

TEXTS = {
    DensityBucket.NONE: "ไปกินข้าวกันไหม",
    DensityBucket.LOW: "พรุ่งนี้ประชุมตอนเช้าอย่าลืมเปิด Zoom",
    DensityBucket.MEDIUM: "เดี๋ยว deploy ก่อนนะ",
    DensityBucket.HIGH: "review PR แล้ว merge",
}


def utterance(name: str, bucket: DensityBucket, source: Source) -> Utterance:
    return Utterance(name, f"{name}.flac", TEXTS[bucket], "spk_aaaa", Split.TRAIN, source)


def pool(synthetic: bool = True) -> list[Utterance]:
    items = [utterance(f"r{bucket.name}", bucket, Source.READ) for bucket in DensityBucket]
    if synthetic:
        items += [utterance(f"s{b.name}", b, Source.SYNTHETIC) for b in DensityBucket]
    return items


def test_texts_fall_in_their_buckets() -> None:
    mix = TrainingMix(pool(), MixSettings(), seed=0)
    assert mix.describe()["pool"]["real"] == dict.fromkeys(
        [bucket.value for bucket in DensityBucket], 1
    )


class TestMixSettings:
    def test_defaults_are_real_speech_with_even_weights(self) -> None:
        settings = MixSettings()
        assert settings.to_dict() == {
            "synthetic_share": 0.0,
            "density_weights": {"0%": 1.0, "1-20%": 1.0, "21-50%": 1.0, ">50%": 1.0},
        }

    def test_missing_buckets_weigh_zero(self) -> None:
        settings = MixSettings(density_weights={DensityBucket.HIGH: 2.0})
        assert settings.to_dict()["density_weights"]["0%"] == 0.0

    @pytest.mark.parametrize("share", [-0.1, 1.1])
    def test_share_must_be_a_fraction(self, share: float) -> None:
        with pytest.raises(MixError, match="synthetic_share must be between 0 and 1"):
            MixSettings(synthetic_share=share)

    def test_weights_must_not_be_negative(self) -> None:
        with pytest.raises(MixError, match="must not be negative"):
            MixSettings(density_weights={DensityBucket.NONE: -1.0, DensityBucket.LOW: 1.0})

    def test_some_weight_must_be_positive(self) -> None:
        with pytest.raises(MixError, match="at least one density weight must be positive"):
            MixSettings(density_weights=dict.fromkeys(DensityBucket, 0.0))


class TestTrainingMix:
    def test_real_only_by_default(self) -> None:
        drawn = TrainingMix(pool(), MixSettings(), seed=1).draw(200)
        assert {item.source for item in drawn} == {Source.READ}
        assert len({item.id for item in drawn}) == 4

    def test_synthetic_only(self) -> None:
        drawn = TrainingMix(pool(), MixSettings(synthetic_share=1.0), seed=1).draw(200)
        assert {item.source for item in drawn} == {Source.SYNTHETIC}

    def test_share_sets_the_fraction_of_synthetic_draws(self) -> None:
        drawn = TrainingMix(pool(), MixSettings(synthetic_share=0.25), seed=3).draw(4000)
        share = sum(item.source is Source.SYNTHETIC for item in drawn) / len(drawn)
        assert share == pytest.approx(0.25, abs=0.03)

    def test_density_weights_set_the_bucket_mix(self) -> None:
        weights = {DensityBucket.NONE: 1.0, DensityBucket.HIGH: 3.0}
        drawn = TrainingMix(pool(), MixSettings(density_weights=weights), seed=5).draw(4000)
        counts = Counter(item.id for item in drawn)
        assert set(counts) == {"rNONE", "rHIGH"}
        assert counts["rHIGH"] / len(drawn) == pytest.approx(0.75, abs=0.03)

    def test_probabilities(self) -> None:
        settings = MixSettings(
            synthetic_share=0.5, density_weights={DensityBucket.NONE: 1.0, DensityBucket.HIGH: 1.0}
        )
        assert TrainingMix(pool(), settings, seed=0).probabilities() == {
            "real": {"0%": 0.25, ">50%": 0.25},
            "synthetic": {"0%": 0.25, ">50%": 0.25},
        }

    def test_empty_buckets_share_out_their_weight(self) -> None:
        items = [utterance("r0", DensityBucket.NONE, Source.READ)]
        mix = TrainingMix(items, MixSettings(), seed=0)
        assert mix.probabilities() == {"real": {"0%": 1.0}, "synthetic": {}}

    def test_same_seed_same_examples(self) -> None:
        settings = MixSettings(synthetic_share=0.5)
        first = [item.id for item in TrainingMix(pool(), settings, seed=7).draw(50)]
        again = [item.id for item in TrainingMix(pool(), settings, seed=7).draw(50)]
        other = [item.id for item in TrainingMix(pool(), settings, seed=8).draw(50)]
        assert first == again
        assert first != other

    def test_draws_continue_the_stream(self) -> None:
        settings = MixSettings(synthetic_share=0.5)
        whole = [item.id for item in TrainingMix(pool(), settings, seed=2).draw(20)]
        mix = TrainingMix(pool(), settings, seed=2)
        parts = [item.id for item in mix.draw(5) + mix.draw(15)]
        assert parts == whole

    def test_describe(self) -> None:
        description = TrainingMix(pool(), MixSettings(synthetic_share=0.1), seed=0).describe()
        assert description["synthetic_share"] == 0.1
        assert description["pool"]["synthetic"][">50%"] == 1
        assert description["probabilities"]["real"]["0%"] == pytest.approx(0.225)

    def test_needs_synthetic_speech_for_a_positive_share(self) -> None:
        with pytest.raises(MixError, match=r"needs synthetic speech \(share 0.3\)"):
            TrainingMix(pool(synthetic=False), MixSettings(synthetic_share=0.3), seed=0)

    def test_needs_real_speech_unless_the_share_is_one(self) -> None:
        synthetic = [item for item in pool() if item.source is Source.SYNTHETIC]
        with pytest.raises(MixError, match=r"needs real speech \(share 0.5\)"):
            TrainingMix(synthetic, MixSettings(synthetic_share=0.5), seed=0)
        assert TrainingMix(synthetic, MixSettings(synthetic_share=1.0), seed=0).draw(1)

    def test_needs_speech_in_a_weighted_bucket(self) -> None:
        items = [utterance("r0", DensityBucket.NONE, Source.READ)]
        settings = MixSettings(density_weights={DensityBucket.HIGH: 1.0})
        with pytest.raises(MixError, match="in a density bucket with a positive weight"):
            TrainingMix(items, settings, seed=0)

    def test_spontaneous_speech_counts_as_real(self) -> None:
        items = [utterance("r0", DensityBucket.NONE, Source.SPONTANEOUS)]
        assert TrainingMix(items, MixSettings(), seed=0).draw(1)[0].id == "r0"
