"""Tests for reward functions."""

from __future__ import annotations

import pytest

from uni_agent.agents.qwenpaw.reward import (
    CompositeReward,
    ExactMatchReward,
    GSM8KReward,
    RewardFunction,
)


class TestGSM8KReward:
    """Tests for the GSM8K math-answer reward scorer."""

    @pytest.mark.asyncio
    async def test_exact_match(self):
        """Correct answer after #### returns 1.0."""
        reward = GSM8KReward()
        score = await reward.compute(
            "Step 1: ...\nStep 2: ...\n#### 42",
            "42",
        )
        assert score == 1.0

    @pytest.mark.asyncio
    async def test_wrong_answer(self):
        """Wrong answer returns 0.0."""
        reward = GSM8KReward()
        score = await reward.compute(
            "The answer is #### 99",
            "42",
        )
        assert score == 0.0

    @pytest.mark.asyncio
    async def test_no_hash_format(self):
        """Fallback: last number in text is used."""
        reward = GSM8KReward()
        score = await reward.compute(
            "The result is 42.",
            "42",
        )
        assert score == 1.0

    @pytest.mark.asyncio
    async def test_negative_number(self):
        """Negative numbers are handled correctly."""
        reward = GSM8KReward()
        score = await reward.compute(
            "#### -5",
            "-5",
        )
        assert score == 1.0

    @pytest.mark.asyncio
    async def test_decimal_number(self):
        """Decimal numbers are normalized before comparison."""
        reward = GSM8KReward()
        score = await reward.compute(
            "#### 3.14000",
            "3.14",
        )
        assert score == 1.0

    @pytest.mark.asyncio
    async def test_comma_separated_number(self):
        """Comma-separated numbers are normalized."""
        reward = GSM8KReward()
        score = await reward.compute(
            "#### 1,000",
            "1000",
        )
        assert score == 1.0

    @pytest.mark.asyncio
    async def test_no_number_in_text(self):
        """Returns 0.0 when no number can be extracted."""
        reward = GSM8KReward()
        score = await reward.compute(
            "I don't know the answer.",
            "42",
        )
        assert score == 0.0


class TestExactMatchReward:
    """Tests for HotpotQA/2Wiki-style exact-match scoring."""

    @pytest.mark.asyncio
    async def test_accent_insensitive_match(self):
        """Diacritics are stripped before comparison, on either side."""
        reward = ExactMatchReward()
        assert await reward.compute("#### Reykjavík", "Reykjavik") == 1.0
        assert await reward.compute("#### Sao Paulo", "São Paulo") == 1.0

    @pytest.mark.asyncio
    async def test_multiple_diacritics(self):
        """NFKD decomposition handles several accented letters at once."""
        reward = ExactMatchReward()
        assert await reward.compute("#### München", "Munchen") == 1.0

    @pytest.mark.asyncio
    async def test_articles_and_punctuation(self):
        """Articles, case, and punctuation are normalized away."""
        reward = ExactMatchReward()
        assert await reward.compute("#### The Park Ridge, Illinois", "Park Ridge Illinois") == 1.0

    @pytest.mark.asyncio
    async def test_cjk_answer(self):
        """CJK answers are preserved by the ASCII/CJK filter."""
        reward = ExactMatchReward()
        assert await reward.compute("#### 北京大学", "北京大学") == 1.0

    @pytest.mark.asyncio
    async def test_wrong_answer(self):
        """Different answers still score zero."""
        reward = ExactMatchReward()
        assert await reward.compute("#### Kyushu", "Honshu") == 0.0

    @pytest.mark.asyncio
    async def test_missing_hash_format(self):
        """No final ``#### <answer>`` line scores zero."""
        reward = ExactMatchReward()
        assert await reward.compute("Kyushu", "Kyushu") == 0.0


class TestCompositeReward:
    """Tests for weighted composite reward."""

    @pytest.mark.asyncio
    async def test_weighted_average(self):
        """Composite reward computes weighted average."""
        class AlwaysOne:
            async def compute(self, content: str, ground_truth: str, **kwargs):
                return 1.0

        class AlwaysZero:
            async def compute(self, content: str, ground_truth: str, **kwargs):
                return 0.0

        composite = CompositeReward([
            (AlwaysOne(), 0.7),
            (AlwaysZero(), 0.3),
        ])
        score = await composite.compute("any", "any")
        assert score == 0.7