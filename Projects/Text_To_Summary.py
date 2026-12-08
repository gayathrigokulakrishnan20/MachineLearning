"""Extractive text summarization with sentence scoring and optional ROUGE metrics.

This example uses only the Python standard library. It follows the frequency
based approach from the accompanying notebook while avoiding an NLTK data
download, and exposes a reusable ``TextSummarizer`` class.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Sequence


class TextSummarizer:
    """Summarize English text by ranking sentences using word frequencies.

    Args:
        summary_ratio: Fraction of input sentences to include (minimum one).
        max_sentences: Optional hard limit on the summary sentence count.
    """

    STOP_WORDS = frozenset(
        "a an and are as at be been being but by for from had has have he her hers "
        "him his i if in into is it its me my of on or our ours she so than that "
        "the their theirs them they this those to too us was we were what when "
        "where which while who whom why will with you your yours not do does did "
        "can could should would may might must".split()
    )
    WORD_RE = re.compile(r"[A-Za-z]+(?:['â€™][A-Za-z]+)?|\d+(?:\.\d+)?")
    SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'â€œâ€˜(]*[A-Z0-9])")

    def __init__(self, summary_ratio: float = 0.30, max_sentences: Optional[int] = None):
        if not 0 < summary_ratio <= 1:
            raise ValueError("summary_ratio must be greater than 0 and at most 1")
        if max_sentences is not None and max_sentences < 1:
            raise ValueError("max_sentences must be at least 1")
        self.summary_ratio = summary_ratio
        self.max_sentences = max_sentences
        self.word_frequencies: Counter[str] = Counter()
        self.sentence_scores: Dict[str, float] = {}

    @classmethod
    def _tokens(cls, text: str) -> List[str]:
        return [token.lower().replace("â€™", "'") for token in cls.WORD_RE.findall(text)]

    @classmethod
    def split_sentences(cls, text: str) -> List[str]:
        """Split text into non-empty sentences, preserving original punctuation."""
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return []
        return [part.strip() for part in cls.SENTENCE_RE.split(cleaned) if part.strip()]

    def summarize(self, text: str) -> str:
        """Return an extractive summary with the selected sentences in source order."""
        sentences = self.split_sentences(text)
        if not sentences:
            self.word_frequencies = Counter()
            self.sentence_scores = {}
            return ""

        frequencies: Counter[str] = Counter()
        for token in self._tokens(text):
            if token not in self.STOP_WORDS:
                frequencies[token] += 1

        # Normalize by sentence length so long sentences do not win by size alone.
        scores: Dict[str, float] = {}
        for sentence in sentences:
            words = [word for word in self._tokens(sentence) if word not in self.STOP_WORDS]
            scores[sentence] = sum(frequencies[word] for word in words) / max(len(words), 1)

        count = max(1, round(len(sentences) * self.summary_ratio))
        if self.max_sentences is not None:
            count = min(count, self.max_sentences)
        chosen = set(sorted(range(len(sentences)), key=lambda i: (-scores[sentences[i]], i))[:count])

        self.word_frequencies = frequencies
        self.sentence_scores = scores
        return " ".join(sentence for i, sentence in enumerate(sentences) if i in chosen)

    @classmethod
    def evaluate(cls, source_text: str, summary: str,
                 reference_summary: Optional[str] = None) -> Dict[str, float]:
        """Compute intrinsic summary statistics and optional reference ROUGE.

        ROUGE-1/2/L F1 are included only when a human reference summary is given.
        They are lexical overlap measures and should not be read as semantic scores.
        """
        source_words = cls._tokens(source_text)
        summary_words = cls._tokens(summary)
        source_sentences = cls.split_sentences(source_text)
        summary_sentences = cls.split_sentences(summary)
        result = {
            "compression_ratio": len(summary_words) / max(len(source_words), 1),
            "sentence_retention": len(summary_sentences) / max(len(source_sentences), 1),
            "source_word_coverage": len(set(summary_words) & set(source_words)) / max(len(set(source_words)), 1),
            "summary_word_count": float(len(summary_words)),
            "summary_sentence_count": float(len(summary_sentences)),
        }
        if reference_summary is not None:
            ref_words = cls._tokens(reference_summary)
            result["rouge_1_f1"] = cls._rouge_f1(summary_words, ref_words)
            result["rouge_2_f1"] = cls._rouge_f1(cls._ngrams(summary_words, 2), cls._ngrams(ref_words, 2))
            result["rouge_l_f1"] = cls._rouge_f1(summary_words, ref_words, lcs=True)
        return result

    @staticmethod
    def _ngrams(tokens: Sequence[str], n: int) -> List[tuple]:
        return [tuple(tokens[i:i + n]) for i in range(max(0, len(tokens) - n + 1))]

    @staticmethod
    def _rouge_f1(candidate: Sequence, reference: Sequence, lcs: bool = False) -> float:
        if not candidate or not reference:
            return 0.0
        if lcs:
            previous = [0] * (len(reference) + 1)
            for item in candidate:
                current = [0]
                for j, ref_item in enumerate(reference, start=1):
                    current.append(previous[j - 1] + 1 if item == ref_item
                                   else max(previous[j], current[-1]))
                previous = current
            overlap = previous[-1]
        else:
            cand_counts, ref_counts = Counter(candidate), Counter(reference)
            overlap = sum((cand_counts & ref_counts).values())
        precision = overlap / len(candidate)
        recall = overlap / len(reference)
        return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


SAMPLE_TEXT = (
    "In late summer 1945, guests are gathered for the wedding reception of Don Vito "
    "Corleone's daughter Connie and Carlo Rizzi. Vito, the head of the Corleone Mafia "
    "family, is known to friends and associates as Godfather. He and Tom Hagen, the "
    "family lawyer, are hearing requests for favors because tradition says no Sicilian "
    "can refuse a request on his daughter's wedding day. Amerigo Bonasera asks the Don "
    "for a favor after his daughter was brutally beaten by two young men. The Don is "
    "disappointed that Bonasera avoided contact because of the family's criminal "
    "business. He agrees to have his men punish the young men without killing them, "
    "in return for future service if necessary."
)


def main() -> None:
    """Run the notebook's sample and print the summary plus evaluation metrics."""
    summarizer = TextSummarizer(summary_ratio=0.40, max_sentences=4)
    summary = summarizer.summarize(SAMPLE_TEXT)
    metrics = summarizer.evaluate(SAMPLE_TEXT, summary)
    print("Extractive summary:\n")
    print(summary)
    print("\nSummary metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.3f}")


if __name__ == "__main__":
    main()
