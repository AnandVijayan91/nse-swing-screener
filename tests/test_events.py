import unittest
from datetime import date

from src.events import EventSnapshot, NewsItem, assess_event_risk, classify_news_tone


class TestEvents(unittest.TestCase):
    def test_results_within_week_means_wait(self):
        snapshot = assess_event_risk(
            EventSnapshot(symbol="TCS", next_earnings_date="2026-12-20"),
            today=date(2026, 12, 15),
        )
        self.assertEqual(snapshot.days_to_earnings, 5)
        self.assertEqual(snapshot.risk_status, "Wait for results")
        self.assertTrue(snapshot.warnings)

    def test_negative_news_means_be_careful(self):
        snapshot = assess_event_risk(
            EventSnapshot(symbol="ABC", news=[NewsItem(title="Company faces probe and penalty", tone="Negative")]),
            today=date(2026, 12, 15),
        )
        self.assertEqual(snapshot.risk_status, "Be careful")

    def test_news_tone(self):
        self.assertEqual(classify_news_tone("Company wins record order, profit growth strong"), "Positive")
        self.assertEqual(classify_news_tone("Company faces fraud probe and penalty"), "Negative")


if __name__ == "__main__":
    unittest.main()
