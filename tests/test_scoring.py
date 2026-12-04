import pytest
from hypothesis import given
from hypothesis import strategies as st

from thai_codeswitch_asr.align import EditCounts
from thai_codeswitch_asr.metrics import DensityBucket, TermCounts, score_utterance
from thai_codeswitch_asr.scoring import AggregateScore, aggregate, score_corpus

PAIRS = [
    ("thai-only", "ไปกินข้าวกัน", "ไปกินข้าวกัน"),
    ("low", "เดี๋ยวขอเช็กอีกรอบก่อนส่งให้หัวหน้า ok", "เดี๋ยวขอเช็กอีกรอบก่อนส่งให้หัวหน้า"),
    ("medium", "เดี๋ยว deploy ขึ้น server ก่อน", "เดี๋ยวดีพลอยขึ้น server ก่อน"),
    ("high", "review PR แล้ว merge", "review PR แล้ว merge"),
]

transcripts = st.text(alphabet=st.sampled_from(list("กขคา่ ab")), max_size=12)
triples = st.lists(st.tuples(transcripts, transcripts), max_size=6).map(
    lambda pairs: [(str(index), ref, hyp) for index, (ref, hyp) in enumerate(pairs)]
)


class TestAggregateScore:
    def test_of_single_utterance(self) -> None:
        score = score_utterance("deploy ก่อน", "deploy ก่อน")
        total = AggregateScore.of(score)
        assert total == AggregateScore(
            utterances=1, mer=score.mer, cer=score.cer, terms=score.terms
        )

    def test_counts_empty_references(self) -> None:
        assert AggregateScore.of(score_utterance("", "อะไร")).empty_references == 1

    def test_addition_sums_every_field(self) -> None:
        left = AggregateScore(
            1, EditCounts(matches=2), EditCounts(deletions=1), TermCounts(1, 1, 1)
        )
        right = AggregateScore(2, EditCounts(insertions=3), EditCounts(), TermCounts(2, 0, 0), 1)
        assert left + right == AggregateScore(
            utterances=3,
            mer=EditCounts(matches=2, insertions=3),
            cer=EditCounts(deletions=1),
            terms=TermCounts(reference_terms=3, hypothesis_terms=1, matched=1),
            empty_references=1,
        )


class TestAggregate:
    def test_empty_input(self) -> None:
        total = aggregate([])
        assert total == AggregateScore()
        assert total.mer.error_rate is None

    def test_rate_is_total_edits_over_total_length(self) -> None:
        short = score_utterance("ก", "ข")  # 1 error in 1 token
        long = score_utterance("กขคงจฉชซฌญ", "กขคงจฉชซฌญ")  # 0 errors in 10 tokens
        total = aggregate([short, long])
        assert total.mer.error_rate == pytest.approx(1 / 11)
        # The mean of the per-utterance rates would be 0.5.
        assert total.mer.error_rate != pytest.approx(0.5)

    def test_insertions_in_empty_references_count(self) -> None:
        total = aggregate([score_utterance("", "ก"), score_utterance("ก", "ก")])
        assert total.mer == EditCounts(matches=1, insertions=1)
        assert total.mer.error_rate == 1.0

    def test_term_recall_is_pooled(self) -> None:
        total = aggregate(
            [
                score_utterance("deploy", "deploy"),
                score_utterance("api app pr", "ไม่มีเลย"),
            ]
        )
        assert total.terms.recall == pytest.approx(1 / 4)


class TestScoreCorpus:
    def test_scores_every_utterance_in_order(self) -> None:
        corpus = score_corpus(PAIRS)
        assert list(corpus.utterances) == ["thai-only", "low", "medium", "high"]
        assert corpus.overall.utterances == 4

    def test_groups_utterances_by_reference_density(self) -> None:
        corpus = score_corpus(PAIRS)
        buckets = {key: score.density_bucket for key, score in corpus.utterances.items()}
        assert buckets == {
            "thai-only": DensityBucket.NONE,
            "low": DensityBucket.LOW,
            "medium": DensityBucket.MEDIUM,
            "high": DensityBucket.HIGH,
        }
        assert all(total.utterances == 1 for total in corpus.by_bucket.values())

    def test_lists_every_bucket_even_when_empty(self) -> None:
        corpus = score_corpus([("only", "ไปกินข้าว", "ไปกินข้าว")])
        assert list(corpus.by_bucket) == list(DensityBucket)
        assert corpus.by_bucket[DensityBucket.HIGH] == AggregateScore()

    def test_bucket_totals_add_up_to_the_overall_total(self) -> None:
        corpus = score_corpus(PAIRS)
        assert sum(corpus.by_bucket.values(), AggregateScore()) == corpus.overall

    def test_rejects_duplicate_ids(self) -> None:
        with pytest.raises(ValueError, match="duplicate utterance ID: 'a'"):
            score_corpus([("a", "ก", "ก"), ("a", "ข", "ข")])

    def test_empty_corpus(self) -> None:
        corpus = score_corpus([])
        assert corpus.utterances == {}
        assert corpus.overall == AggregateScore()

    def test_results_are_read_only(self) -> None:
        corpus = score_corpus(PAIRS)
        with pytest.raises(TypeError):
            corpus.utterances["new"] = corpus.utterances["low"]  # type: ignore[index]

    def test_passes_the_normalizer_on(self) -> None:
        corpus = score_corpus([("a", "API", "api")], normalizer=str)
        assert corpus.overall.mer.substitutions == 1


class TestProperties:
    @given(triples)
    def test_overall_is_the_sum_of_utterances(self, pairs: list[tuple[str, str, str]]) -> None:
        corpus = score_corpus(pairs)
        expected = sum(
            (score.mer for score in corpus.utterances.values()),
            EditCounts(),
        )
        assert corpus.overall.mer == expected

    @given(triples)
    def test_order_does_not_change_totals(self, pairs: list[tuple[str, str, str]]) -> None:
        assert score_corpus(pairs).overall == score_corpus(pairs[::-1]).overall

    @given(triples)
    def test_buckets_partition_the_corpus(self, pairs: list[tuple[str, str, str]]) -> None:
        corpus = score_corpus(pairs)
        assert sum(corpus.by_bucket.values(), AggregateScore()) == corpus.overall

    @given(triples)
    def test_corpus_rate_lies_between_utterance_rates(
        self, pairs: list[tuple[str, str, str]]
    ) -> None:
        corpus = score_corpus(pairs)
        rates = [
            rate
            for score in corpus.utterances.values()
            if (rate := score.mer.error_rate) is not None
        ]
        overall = corpus.overall.mer.error_rate
        if corpus.overall.empty_references == 0 and rates:
            assert overall is not None
            assert min(rates) - 1e-12 <= overall <= max(rates) + 1e-12
